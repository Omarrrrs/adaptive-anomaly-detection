from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import IsolationForest
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
ROOT=Path(__file__).resolve().parent
T=480; DRIFT=120; FAULT=280; SEEDS=(11,29,47)
def flight(fid,drift=False,fault=False):
    rng=np.random.default_rng(fid); t=np.arange(T); p=rng.uniform(0,2*np.pi)
    u=np.sin(t/35+p)+.4*np.sin(t/11+p); v=np.cos(t/49+p); w=np.sin(t/19+p)
    x=np.column_stack([u,v,.7*u+.5*w,-.4*u+.8*v,w,.5*v-.7*w])+rng.normal(0,.18,(T,6))+rng.normal(0,.10,6)
    if drift: x+=np.clip((t-DRIFT)/80,0,1)[:,None]*np.array([1.5,.8,1.1,-.6,.7,.9])
    if fault: x+=np.clip((t-FAULT+1)/80,0,1)[:,None]*np.array([2.8,0,2.,0,0,0])
    return x,(t>=FAULT).astype(int) if fault else np.zeros(T,dtype=int)
class NegativeSelection:
    def fit(self,x,seed):
        rng=np.random.default_rng(seed); candidates=rng.uniform(x.min(0)-2,x.max(0)+2,(2500,x.shape[1])); d=cdist(candidates,x).min(1)
        good=np.flatnonzero(d>.9)[:128]; self.centers=candidates[good]; self.radii=np.minimum(d[good]-.65,2.5)
        if not len(good): raise ValueError('No detectors')
        return self
    def score(self,x): return (self.radii[None,:]-cdist(x,self.centers)).max(1)
def adaptive(score,x,threshold,gated):
    offset=np.zeros(x.shape[1]); out=[]
    for i in range(0,len(x),30):
        residual=x[i:i+30]-offset; s=score(residual); out.extend(s)
        eligible=residual[s<=threshold] if gated else residual
        if len(eligible): offset+=.35*eligible.mean(0)
    return np.array(out)
def metrics(y,s,threshold,drift):
    a=s>threshold; healthy=y==0; faulty=~healthy; starts=a & ~np.r_[False,a[:-1]]
    hit=np.flatnonzero(a&faulty); delay=float(hit[0]-FAULT) if len(hit) else np.nan
    end=FAULT if faulty.any() else len(y); recovery=np.nan
    if drift:
        for k in range(DRIFT,end-29):
            if not a[k:k+30].any(): recovery=float(k+29-DRIFT); break
    return dict(ap=average_precision_score(y,s) if faulty.any() else np.nan,false_alarms_hour=(starts&healthy).sum()/(healthy.sum()/3600),recall=float(a[faulty].mean()) if faulty.any() else np.nan,detected=float(bool(len(hit))) if faulty.any() else np.nan,delay_capped_s=(delay if len(hit) else len(y)-FAULT) if faulty.any() else np.nan,recovered=float(np.isfinite(recovery)) if drift else np.nan,recovery_capped_s=(recovery if np.isfinite(recovery) else end-DRIFT) if drift else np.nan)
def run():
    train=np.vstack([flight(i)[0] for i in range(12)]); val=np.vstack([flight(i)[0] for i in range(100,106)])
    scale=StandardScaler().fit(train); train=scale.transform(train); val=scale.transform(val)
    rows=[]; traces=[]; calibration=[]
    for seed in SEEDS:
        forest=IsolationForest(n_estimators=80,max_samples=256,random_state=seed,n_jobs=1).fit(train)
        ae=MLPRegressor(hidden_layer_sizes=(8,3,8),max_iter=250,random_state=seed).fit(train,train)
        ns=NegativeSelection().fit(train,seed)
        scorers={'IF':lambda x:-forest.score_samples(x),'AE':lambda x:np.mean((ae.predict(x)-x)**2,axis=1),'NS':ns.score}
        thresholds={k:float(np.quantile(f(val),.99)) for k,f in scorers.items()}; calibration.append(dict(seed=seed,**thresholds,detectors=len(ns.centers),ae_iterations=ae.n_iter_))
        for fid in range(200,220):
            for scenario,d,f in [('stable',False,False),('drift',True,False),('fault',False,True),('drift_fault',True,True)]:
                x,y=flight(fid,d,f); x=scale.transform(x)
                for model in ['IF','AE','NS','IF_adapt','IF_gated']:
                    base=model if model in scorers else 'IF'; threshold=thresholds[base]
                    start=time.perf_counter(); s=scorers[base](x) if model in scorers else adaptive(scorers['IF'],x,threshold,model=='IF_gated'); elapsed=time.perf_counter()-start
                    rows.append(dict(seed=seed,flight=fid,scenario=scenario,model=model,runtime_ms=elapsed*1000,**metrics(y,s,threshold,d)))
                    if seed==11 and fid==200 and scenario=='drift_fault': traces.extend(dict(t=i,model=model,score=z,threshold=threshold,label=y[i]) for i,z in enumerate(s))
    out=pd.DataFrame(rows); out.to_csv(ROOT/'results/flight_metrics.csv',index=False); pd.DataFrame(traces).to_csv(ROOT/'results/example_trace.csv',index=False); pd.DataFrame(calibration).to_csv(ROOT/'results/calibration.csv',index=False)
    per=out.groupby(['flight','scenario','model'],as_index=False).mean(numeric_only=True); per.to_csv(ROOT/'results/flight_seed_means.csv',index=False)
    summary=per.groupby(['scenario','model']).mean(numeric_only=True).drop(columns=['flight','seed']); summary.to_csv(ROOT/'results/summary.csv')
    contrasts=[('H1','IF','drift','IF','stable','false_alarms_hour'),('H2','IF_adapt','drift','IF','drift','false_alarms_hour'),('H3','IF_adapt','drift_fault','IF','drift_fault','recall'),('H4','IF_gated','drift_fault','IF_adapt','drift_fault','recall')]
    rng=np.random.default_rng(2026); cs=[]
    for h,m1,s1,m0,s0,metric in contrasts:
        a=per[(per.model==m1)&(per.scenario==s1)].set_index('flight')[metric]; b=per[(per.model==m0)&(per.scenario==s0)].set_index('flight')[metric]; d=(a-b).dropna().to_numpy(); boot=rng.choice(d,(2000,len(d)),replace=True).mean(1)
        cs.append(dict(hypothesis=h,contrast=f'{m1}/{s1} minus {m0}/{s0}',metric=metric,n=len(d),mean_difference=d.mean(),ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),paired_dz=d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else np.nan))
    pd.DataFrame(cs).to_csv(ROOT/'results/contrasts.csv',index=False)
    print(summary.round(3).to_string()); print(pd.DataFrame(cs).round(3).to_string(index=False))
if __name__=='__main__': run()
