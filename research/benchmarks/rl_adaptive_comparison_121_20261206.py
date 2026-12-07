import sys,json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK,run,metrics
z=np.load(WORK/'sweep2026_predictions.npz'); t=np.load(WORK/'tensor.npz')
d=z['days']; X=t['X'][t['dates']>='2026-01-01',0]; Y=z['actual']
assert np.array_equal(d,t['dates'][t['dates']>='2026-01-01'])
mean=X.mean((1,2)); disp=X.var((1,2))/np.maximum(mean,1e-8)
recent=X.sum(2); concentration=(recent**2).sum(1)/np.maximum(recent.sum(1)**2,1)
base=np.stack([np.log1p(X.sum((1,2))),np.log1p(disp),(recent>0).mean(1),concentration, X[:,:,-7:].sum((1,2))/np.maximum(X.sum((1,2)),1)],1)
def reward(Q,y):
    order=np.argsort(-Q,axis=2,kind='stable')
    hits=np.take_along_axis(np.broadcast_to(y[:,None,:],Q.shape),order,axis=2)
    cap=(hits[:,:,:10].sum(2)+hits[:,:,:20].sum(2))/(2*np.maximum(y.sum(1)[:,None],1))
    fp=(30-(hits[:,:,:10]>0).sum(2)-(hits[:,:,:20]>0).sum(2))/30
    nll=(Q-y[:,None,:]*np.log(np.maximum(Q,1e-8))).mean(2)
    return cap-.10*fp-.25*nll
def bandit(Q,R,S,h,decay,reg,temp):
    A=np.eye(S.shape[1])*reg; B=np.zeros((S.shape[1],Q.shape[1])); out=[]; weights=[]
    for i,x in enumerate(S):
        if i>=h:
            j=i-h; v=S[j]
            A=decay*A+(1-decay)*reg*np.eye(len(x))+np.outer(v,v)
            B=decay*B+np.outer(v,R[j])
        v=x@np.linalg.solve(A,B)
        pi=np.exp((v-v.max())/temp); pi/=pi.sum()
        out.append(pi@Q[i]); weights.append(pi)
    return np.array(out),np.array(weights)
result={}; weights_rows=[]
for h in (1,2):
    y=Y[:,:,:h].sum(2); p=z['poisson'][:,:,:h].sum(2); n=z['stgat'][:,:,:h].sum(2)
    tune=d<('2026-09-01' if h==1 else '2026-08-31'); hold=d>='2026-09-01'
    a=np.linspace(0,1,21); Qmix=p[:,None,:]*a[None,:,None]+n[:,None,:]*(1-a[None,:,None])
    residual=np.zeros(121); res=[]
    for i in range(len(y)):
        if i>=h: residual=.90*residual+.10*(y[i-h]-n[i-h])
        res.append(residual.copy())
    res=np.array(res)
    # Residual controller has no access to Poisson output. Actions scale signed past errors.
    gains=np.array([0,.25,.5,1,2,4,8,16])
    Qres=n[:,None,:]*np.exp(np.clip(res[:,None,:]*gains[None,:,None],-1.5,1.5))
    S1=np.column_stack([base,np.abs(p-n).mean(1),p.sum(1),n.sum(1)])
    S2=np.column_stack([base,np.abs(res).mean(1),res.mean(1),n.sum(1)])
    def fit(Q,S,actions,label):
        R=reward(Q,y); mu=S[tune].mean(0); sd=np.maximum(S[tune].std(0),1e-6)
        # fixed feature scaling learned on initial tuning interval; no holdout features
        S=np.column_stack([np.ones(len(S)),np.clip((S-mu)/sd,-4,4)])
        trials=[]
        for decay in (.9,.97,1.):
            for reg in (1.,10.):
                for temp in (.03,.1,.3):
                    q,w=bandit(Q,R,S,h,decay,reg,temp)
                    m=metrics(q[tune],y[tune]);trials.append((m['captured10']+m['captured20'],-m['nll'],decay,reg,temp))
        _,_,decay,reg,temp=max(trials)
        q,w=bandit(Q,R,S,h,decay,reg,temp)
        for day,ww in zip(d,w@actions): weights_rows.append(dict(date=day,horizon=h,model=label,action_mean=float(ww)))
        return q,dict(decay=decay,reg=reg,temp=temp,action_mean_hold=float((w@actions)[hold].mean()),trials=len(trials))
    mix,mc=fit(Qmix,S1,a,'rl_contextual_hybrid'); rr,rc=fit(Qres,S2,gains,'rl_stgat')
    cfg=json.loads((WORK/'adaptive_controller_report.json').read_text())[str(h)]
    _,adaptive,_=run(p,n,y,h,**{k:cfg[k] for k in ('decay','eta','prior')})
    models={'poisson':p,'stgat':n,'fixed50':.5*p+.5*n,'adaptive':adaptive,'rl_contextual_hybrid':mix,'rl_stgat':rr}
    result[str(h)]=dict(config_mix=mc,config_residual=rc,tune={k:metrics(v[tune],y[tune]) for k,v in models.items()},holdout={k:metrics(v[hold],y[hold]) for k,v in models.items()})
    threshold=float(np.median(disp[tune]))
    result[str(h)]['dispersion']={'threshold':threshold,'holdout_low':{k:metrics(v[hold&(disp<=threshold)],y[hold&(disp<=threshold)]) for k,v in [('poisson',p),('stgat',n)]},'holdout_high':{k:metrics(v[hold&(disp>threshold)],y[hold&(disp>threshold)]) for k,v in [('poisson',p),('stgat',n)]},'pearson_poisson_mean':float(((y[hold]-p[hold])**2/np.maximum(p[hold],1e-8)).mean()),'marginal_var_mean':float(y[hold].var()/y[hold].mean())}
    print('H',h,'RESULT',json.dumps({k:{'k10':round(v['capture10'],4),'k20':round(v['capture20'],4),'nll':round(v['nll'],5)} for k,v in result[str(h)]['holdout'].items()}),'DISP',json.dumps(result[str(h)]['dispersion']),flush=True)
(WORK/'rl_comparison_2026.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
pd.DataFrame(weights_rows).to_csv(WORK/'rl_comparison_weights.csv',index=False)
print('RL_COMPARE_OK',flush=True)

