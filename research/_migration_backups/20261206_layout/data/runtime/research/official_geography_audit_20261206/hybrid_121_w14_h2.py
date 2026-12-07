import sys, json, hashlib, pickle, copy
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.linear_model import PoissonRegressor
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT))
from src.core.fortaleza_bairros import bairro_key, canonicalize_fortaleza_bairro
from src.core.architectures import VectGATLayer
OUT=ROOT/'data/runtime/research/official_geography_audit_20261206/hybrid_121_w14_h2'
OUT.mkdir(parents=True,exist_ok=True)
SRC=ROOT/'data/runtime/research/all_official_training/occurrences_full_coverage.csv'
BASE=ROOT/'data/processed/experiments/all_official/processed_fortaleza.pkl'
def save(name,obj):
    (OUT/name).write_text(json.dumps(obj,indent=2,default=str),encoding='utf-8')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def build():
    d=pickle.loads(BASE.read_bytes())
    names=[bairro_key(n) for n in d['nodes_gdf'].name]
    assert len(names)==len(set(names))==121
    raw=pd.read_csv(SRC,low_memory=False)
    raw=raw[(raw.tipo.str.lower()=='cvli')&(raw.cidade.str.upper()=='FORTALEZA')].copy()
    raw['day']=pd.to_datetime(raw.data,errors='raise').dt.normalize()
    raw['node']=raw.bairro.map(lambda n:canonicalize_fortaleza_bairro(n,set(names)))
    assert raw.node.notna().all(),raw.loc[raw.node.isna(),'bairro'].value_counts()
    # Use existing audited source representation, one record per victim.
    # Do not remove multiple victims on the same day or event.
    dates=pd.date_range('2022-01-01','2026-11-30',freq='D')
    counts=raw.groupby(['day','node']).size().unstack(fill_value=0).reindex(index=dates,columns=names,fill_value=0).to_numpy(np.float32)
    assert counts.sum()==raw.day.between(dates[0],dates[-1]).sum()
    a=np.asarray(d['adj_geo'],dtype=np.float32)
    assert a.shape==(121,121) and np.isfinite(a).all()
    a=(a>0).astype(np.float32); np.fill_diagonal(a,1)
    # Daily features strictly available at end of each historical day.
    c=pd.DataFrame(counts)
    roll=lambda n: c.rolling(n,min_periods=1).mean().to_numpy(np.float32)*14
    weekday=dates.dayofweek.to_numpy()
    broadcast=lambda v: np.broadcast_to(v[:,None],counts.shape)
    feat=np.stack([counts,roll(7),roll(14),roll(30),roll(90),
                   broadcast(np.sin(2*np.pi*weekday/7)),broadcast(np.cos(2*np.pi*weekday/7)),
                   broadcast(counts.sum(1)/10)],axis=-1).astype(np.float32)
    cuts=np.arange(90,len(dates)-1)
    X=np.stack([feat[t-14:t].transpose(2,1,0) for t in cuts])
    Y=np.stack([counts[t:t+2].T for t in cuts])
    assert X.shape==(len(cuts),8,121,14) and Y.shape==(len(cuts),121,2)
    np.savez_compressed(OUT/'tensor.npz',X=X,Y=Y,adj=a,dates=dates[cuts].strftime('%Y-%m-%d').to_numpy(dtype='U10'),names=np.array(names),counts=counts)
    meta=dict(source_sha256=digest(SRC),base_sha256=digest(BASE),source_rows=len(raw),included_rows=int(counts.sum()),unmapped=0,nodes=121,days=len(dates),start=str(dates[0].date()),end=str(dates[-1].date()),X=list(X.shape),Y=list(Y.shape),adj=list(a.shape),channels=['daily_cvli','rolling7','rolling14','rolling30','rolling90','weekday_sin','weekday_cos','city_daily_cvli'],graph='geographic only; no retrospective conflict snapshot',target='day1, day2 separately; 48h=sum',excluded_partial_december=True)
    save('phase1_tensor.json',meta)
    print('PHASE1_OK',json.dumps(meta),flush=True)
class CompactSTGAT(nn.Module):
    def __init__(self):
        super().__init__()
        self.temporal=nn.Sequential(nn.Conv2d(8,16,(1,3),padding=(0,1)),nn.PReLU(),nn.Conv2d(16,16,(1,14)),nn.PReLU())
        self.gat=VectGATLayer(16,16,num_graphs=1,dropout=.1)
        self.head=nn.Linear(16,2)
        nn.init.constant_(self.head.bias,-4.)
    def encode(self,x,a):
        h=self.temporal(x).squeeze(-1).transpose(1,2)
        return h+self.gat(h,a.unsqueeze(0))
    def forward(self,x,a):
        return self.head(self.encode(x,a))
def nll(mu,y):
    return (mu-y*np.log(np.maximum(mu,1e-8))).mean()
def train():
    torch.manual_seed(2026); np.random.seed(2026); torch.set_num_threads(4)
    z=np.load(OUT/'tensor.npz'); X=z['X']; Y=z['Y']; days=z['dates']; a=torch.from_numpy(z['adj'])
    tr=np.where(days<'2025-10-01')[0][:-1]; va=np.where((days>='2025-10-01')&(days<'2026-01-01'))[0][:-1]
    te=np.where(days>='2026-01-01')[0]
    assert days[tr[-1]]<'2025-09-30' and days[va[-1]]<'2025-12-31'
    xt=torch.from_numpy(X); yt=torch.from_numpy(Y)
    # Poisson GLM uses the same causal data, including recent 14-day counts.
    px=np.concatenate([X[:,:,:, -1].transpose(0,2,1),X[:,0,:,:]],axis=-1)
    def flat(idx): return px[idx].reshape(-1,px.shape[-1])
    pm=[]
    for h in range(2):
        p=PoissonRegressor(alpha=.01,max_iter=100)
        p.fit(flat(tr),Y[tr,:,h].reshape(-1)); pm.append(p)
    pp=np.stack([p.predict(px.reshape(-1,px.shape[-1])).reshape(len(X),121) for p in pm],axis=-1)
    m=CompactSTGAT()
    opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.001)
    best=float('inf'); state=None; history=[]
    for e in range(6):
        m.train()
        for ix in np.array_split(np.random.permutation(tr),max(1,len(tr)//24)):
            opt.zero_grad(); logits=m(xt[ix],a)
            loss=F.poisson_nll_loss(logits,yt[ix],log_input=True)
            loss.backward(); nn.utils.clip_grad_norm_(m.parameters(),2.); opt.step()
        m.eval()
        with torch.no_grad():
            vp=torch.cat([m(xt[ix],a).exp() for ix in np.array_split(va,8)]).numpy()
        v=float(nll(vp,Y[va])); history.append(v)
        if v<best: best=v; state=copy.deepcopy(m.state_dict())
        print('EPOCH',e+1,'val_nll',v,flush=True)
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        h=torch.cat([m.encode(xt[ix],a) for ix in np.array_split(np.arange(len(X)),max(1,len(X)//24))])
        npred=m.head(h).exp().numpy()
    weights=[float(min(np.linspace(.1,.9,17),key=lambda w:nll(w*pp[va,:,j]+(1-w)*npred[va,:,j],Y[va,:,j]))) for j in range(2)]
    torch.save({'model_state_dict':state,'architecture':'CompactSTGAT using existing VectGATLayer','window':14,'horizon':2,'nodes':121,'poisson_weights':weights},OUT/'stgat.pth')
    (OUT/'poisson.pkl').write_bytes(pickle.dumps(pm))
    save('phase2_train.json',dict(train=len(tr),validation=len(va),test=len(te),train_last=days[tr[-1]],validation_last=days[va[-1]],epoch_validation_nll=history,poisson_weights=weights))
    print('PHASE2_OK',weights,flush=True)
    # Online head and mixture update, using only forecasts whose entire
    # 48-hour target was observed before the next issuance.
    head=copy.deepcopy(m.head)
    optim=torch.optim.SGD(head.parameters(),lr=.005)
    w=np.array(weights); ledger={}; results=[]
    for i in te:
        if i-2 in ledger:
            j=i-2; oldp,oldn=ledger[j]; y=Y[j]
            lp=(oldp-y*np.log(np.maximum(oldp,1e-8))).mean(0)
            ln=(oldn-y*np.log(np.maximum(oldn,1e-8))).mean(0)
            logit=np.log(w/(1-w))-.5*(lp-ln)
            w=np.clip(1/(1+np.exp(-logit)),.1,.9)
            optim.zero_grad(); loss=F.poisson_nll_loss(head(h[j]),yt[j],log_input=True)
            loss.backward(); nn.utils.clip_grad_norm_(head.parameters(),1.); optim.step()
        with torch.no_grad(): nnnow=head(h[i]).exp().numpy()
        ledger[i]=(pp[i],nnnow.copy())
        fixed=np.array(weights)*pp[i]+(1-np.array(weights))*npred[i]
        adaptive=w*pp[i]+(1-w)*nnnow
        for label,p in [('poisson',pp[i]),('stgat',npred[i]),('fixed',fixed),('adaptive',adaptive)]:
            for hz in (1,2):
                pred=p[:,:hz].sum(1); actual=Y[i,:,:hz].sum(1)
                results.append(dict(date=days[i],model=label,horizon=hz,nll=float(nll(pred,actual)),mae=float(np.abs(pred-actual).mean()),brier=float(((1-np.exp(-pred))-(actual>0)) .__pow__(2).mean()),events=float(actual.sum()),poisson_w1=float(w[0]),poisson_w2=float(w[1])))
    f=pd.DataFrame(results); f.to_csv(OUT/'phase3_results.csv',index=False)
    summary=f.groupby(['model','horizon'])[['nll','mae','brier']].mean().reset_index()
    save('phase3_summary.json',dict(metrics=summary.to_dict('records'),test_days=len(te),feedback_updates=max(0,len(te)-2),final_weights=w.tolist(),note='Retrospective walk-forward; source completeness not independently certified; online supervised feedback, not policy-gradient RL.'))
    torch.save({'head':head.state_dict(),'weights':w.tolist()},OUT/'adaptive_head.pth')
    print('PHASE3_OK',summary.to_string(index=False),flush=True)
if __name__=='__main__':
    if '--build' in sys.argv: build()
    else: train()
