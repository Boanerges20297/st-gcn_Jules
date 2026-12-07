import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys,json,pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln,digamma
ROOT=Path.cwd();sys.path.insert(0,str(ROOT))
from src.core.adaptive_hybrid_121 import WORK,metrics,run
z=np.load(WORK/'tensor.npz'); test=np.load(WORK/'sweep2026_predictions.npz')
X=z['X']; Y=z['Y']; dates=z['dates']
tr=np.where(dates<'2025-10-01')[0][:-1]; va=np.where((dates>='2025-10-01')&(dates<'2026-01-01'))[0][:-1]; te=np.where(dates>='2026-01-01')[0]
assert np.array_equal(dates[te],test['days'])
px=np.concatenate([X[:,:,:,-1].transpose(0,2,1),X[:,0,:,:]],axis=-1).astype(np.float64)
A=px[tr].reshape(-1,px.shape[-1]); Av=px[va].reshape(-1,px.shape[-1]); At=px[te].reshape(-1,px.shape[-1])
pm=pickle.loads((WORK/'poisson.pkl').read_bytes())
def nb_logprob(y,mu,alpha):
    r=1/alpha
    return gammaln(y+r)-gammaln(r)-gammaln(y+1)+r*(np.log(r)-np.log(r+mu))+y*(np.log(np.maximum(mu,1e-12))-np.log(r+mu))
def fit_nb(h):
    y=Y[tr,:,h].reshape(-1).astype(np.float64)
    init=np.r_[pm[h].intercept_,pm[h].coef_,np.log(.5)]
    def objective(v):
        b=v[1:-1]; logmu=np.clip(v[0]+A@b,-25,15); mu=np.exp(logmu); alpha=np.exp(v[-1]); r=1/alpha
        loss=-nb_logprob(y,mu,alpha).mean()+.005*(b@b)
        g=(mu-y)/(1+alpha*mu)
        ga=r*(digamma(y+r)-digamma(r)+np.log(r)-np.log(r+mu)+1-(r+y)/(r+mu)).mean()
        return loss,np.r_[g.mean(),A.T@g/len(y)+.01*b,ga]
    res=minimize(objective,init,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(len(init)-1)+[(-6,5)],options={'maxiter':150,'ftol':1e-10})
    if not res.success: print('NB_CONVERGENCE_WARNING',res.message,flush=True)
    v=res.x; alpha=float(np.exp(v[-1]))
    pred=lambda a:np.exp(np.clip(v[0]+a@v[1:-1],-25,15))
    val_y=Y[va,:,h].reshape(-1); val_p=pm[h].predict(Av); val_nb=pred(Av)
    diag=dict(alpha=alpha,converged=bool(res.success),iterations=int(res.nit),validation_nb_nll=float(-nb_logprob(val_y,val_nb,alpha).mean()),validation_poisson_nll=float((val_p-val_y*np.log(np.maximum(val_p,1e-12))+gammaln(val_y+1)).mean()),intercept=float(v[0]),coef=v[1:-1].tolist())
    print('NB_DAY',h+1,json.dumps(diag),flush=True)
    return pred(At).reshape(len(te),121),diag
nb=[]; params=[]
for h in range(2):
    p,c=fit_nb(h); nb.append(p);params.append(c)
NB=np.stack(nb,-1)
np.savez_compressed(WORK/'nb_2026_predictions.npz',nb=NB,days=test['days'])
# reuse exact bandit/reward implementation from previous experiment without running its top-level training
old=ROOT/'research/benchmarks/rl_adaptive_comparison_121_20261206.py'
ns={'__name__':'rl_helpers'}
exec(compile(old.read_text(encoding='utf-8-sig').split('result={}; weights_rows=[]')[0],str(old),'exec'),ns)
bandit=ns['bandit']; reward=ns['reward']; base=ns['base']; disp=ns['disp']; d=test['days']; Y=test['actual']
report={'nb_parameters':params,'horizons':{}}
rows=[]
for h in (1,2):
    y=Y[:,:,:h].sum(2); p=test['poisson'][:,:,:h].sum(2); n=test['stgat'][:,:,:h].sum(2); nb=NB[:,:,:h].sum(2)
    tune=d<('2026-09-01' if h==1 else '2026-08-31'); hold=d>='2026-09-01'
    grid=np.linspace(0,1,21)
    models={'poisson':p,'stgat':n,'negative_binomial':nb,'poisson_stgat_50':.5*p+.5*n,'nb_stgat_50':.5*nb+.5*n}
    configs={}
    def fit(stat,label,with_disp):
        Q=stat[:,None,:]*grid[None,:,None]+n[:,None,:]*(1-grid[None,:,None])
        S=np.column_stack([base if with_disp else np.delete(base,1,axis=1),np.abs(stat-n).mean(1),stat.sum(1),n.sum(1)])
        R=reward(Q,y); mu=S[tune].mean(0); sd=np.maximum(S[tune].std(0),1e-6)
        S=np.column_stack([np.ones(len(S)),np.clip((S-mu)/sd,-4,4)])
        trials=[]
        for decay in (.9,.97,1.):
            for reg in (1.,10.):
                for temp in (.03,.1,.3):
                    q,w=bandit(Q,R,S,h,decay,reg,temp)
                    m=metrics(q[tune],y[tune]); trials.append((m['captured10']+m['captured20'],-m['nll'],decay,reg,temp))
        _,_,decay,reg,temp=max(trials)
        q,w=bandit(Q,R,S,h,decay,reg,temp)
        models[label]=q; configs[label]=dict(decay=decay,reg=reg,temp=temp,mean_weight_hold=float((w@grid)[hold].mean()))
        for date,ww in zip(d,w@grid): rows.append(dict(date=date,horizon=h,model=label,stat_weight=float(ww)))
    for stat,label in [(p,'poisson'),(nb,'nb')]:
        for with_disp in (True,False): fit(stat,'rl_'+label+('_disp' if with_disp else '_no_disp'),with_disp)
    threshold=float(np.median(disp[tune]))
    results={k:metrics(v[hold],y[hold]) for k,v in models.items()}
    report['horizons'][str(h)]=dict(configs=configs,tune={k:metrics(v[tune],y[tune]) for k,v in models.items()},holdout=results,
        low_disp={k:metrics(v[hold&(disp<=threshold)],y[hold&(disp<=threshold)]) for k,v in models.items()},
        high_disp={k:metrics(v[hold&(disp>threshold)],y[hold&(disp>threshold)]) for k,v in models.items()},
        nonoverlap={k:metrics(v[hold&(np.arange(len(d))%h==0)],y[hold&(np.arange(len(d))%h==0)]) for k,v in models.items()},threshold=threshold)
    print('H',h,json.dumps({k:[round(v['capture10'],4),round(v['capture20'],4),round(v['nll'],5)] for k,v in results.items()}),flush=True)
(WORK/'nb_rl_dispersion_2026.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
pd.DataFrame(rows).to_csv(WORK/'nb_rl_dispersion_weights.csv',index=False)
print('NB_ABLATION_OK',flush=True)

