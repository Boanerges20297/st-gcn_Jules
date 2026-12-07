"""Single tensor contract for the validated 121-node historical experiment."""
import numpy as np
import pandas as pd

WINDOW=85
HORIZON=7
NODES=121
CHANNELS=('count','roll7','roll14','roll30','roll90','weekday_sin','weekday_cos','city_total')
START=pd.Timestamp('2022-01-01')

def make_tensor(counts,dates,cuts):
    counts=np.asarray(counts,dtype=np.float32);dates=pd.DatetimeIndex(dates);cuts=np.asarray(cuts,dtype=int)
    if counts.shape!=(len(dates),NODES) or not dates.equals(pd.date_range(dates[0],periods=len(dates),freq='D')):
        raise ValueError('Invalid daily count grid')
    if not np.isfinite(counts).all() or (counts<0).any():raise ValueError('Invalid counts')
    if (cuts<WINDOW).any() or (cuts>len(dates)).any():raise ValueError('Invalid cut')
    X=np.empty((len(cuts),len(CHANNELS),NODES,WINDOW),np.float32)
    for i,t in enumerate(cuts):
        c=counts[t-WINDOW:t]
        X[i,0]=c.T
        cs=np.concatenate([np.zeros((1,NODES)),np.cumsum(c,axis=0)],axis=0)
        u=np.arange(1,WINDOW+1)
        for j,span in enumerate((7,14,30,90),1):
            lo=np.maximum(0,u-span)
            X[i,j]=((cs[u]-cs[lo])/(u-lo)[:,None]*14).T
        wd=dates[t-WINDOW:t].dayofweek.to_numpy()
        X[i,5]=np.sin(2*np.pi*wd/7)[None,:]
        X[i,6]=np.cos(2*np.pi*wd/7)[None,:]
        X[i,7]=c.sum(1)[None,:]/10
    return X

def targets(counts,cuts,allow_pending=False):
    counts=np.asarray(counts,dtype=np.float32);cuts=np.asarray(cuts,dtype=int)
    positions=cuts[:,None]+np.arange(HORIZON)
    mature=positions<len(counts)
    if not allow_pending and not mature.all():raise ValueError('Unobserved training target')
    padded=np.pad(counts,((0,HORIZON),(0,0)))
    Y=padded[positions].transpose(0,2,1)
    return Y,mature

def historical_splits(dates):
    dates=pd.DatetimeIndex(dates)
    cuts=np.arange(90,len(dates)-HORIZON+1)
    day=dates[cuts]
    last=day+pd.Timedelta(days=HORIZON-1)
    tr=np.flatnonzero(last<pd.Timestamp('2025-10-01'))
    va=np.flatnonzero((day>=pd.Timestamp('2025-10-01'))&(last<pd.Timestamp('2026-01-01')))
    te=np.flatnonzero(day>=pd.Timestamp('2026-01-01'))
    return cuts,day,tr,va,te

