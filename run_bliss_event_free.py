"""Repeated grouped nested independent-sensor comparisons; event-free eligibility."""
import argparse,json,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from prepare_bliss_event_free import OUT as DATA,PLAN,ROOT,digest
from run_phase_robustness import angle_model,GRID

OUT=DATA/'nested';SEEDS=(214,315,416);ARMS=('emg','imu','imu_emg')
ET_GRID=[dict(min_samples_leaf=leaf,max_features=f) for leaf in [2,8] for f in [.7,1.]]

def load():
    m=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip');z=dict(np.load(DATA/'features.npz'))
    np.testing.assert_array_equal(m.window_id,z.pop('window_id'))
    assert not m.window_id.duplicated().any() and 'AB2930' not in set(m.subject_id)
    assert m.subject_id.nunique()>=15 and np.isfinite(m.knee).all()
    for x in z.values():assert len(x)==len(m) and np.isfinite(x).all()
    return m,z,m.knee.to_numpy()

def model(family,p):
    return angle_model(p) if family=='hgb' else ExtraTreesRegressor(n_estimators=200,n_jobs=1,random_state=42,**p)

def inputs(x,suffix):
    s,i=x['emg'+suffix],x['imu'+suffix]
    return dict(emg=s,imu=i,imu_emg=np.column_stack([i,s]))

def participant_mae(y,p,ids):
    return pd.Series(np.abs(y-p)).groupby(np.asarray(ids)).mean().mean()

def task(spec):
    dest=OUT/f"{spec['family']}_{spec['seed']}_{spec['fold']}";dest.mkdir(exist_ok=True)
    done=dest/'complete.json'
    if done.exists():
        r=json.loads(done.read_text())
        for name,h in r['hashes'].items():assert digest(dest/name)==h
        return r
    start=time.monotonic();m,x,y=load();test=np.flatnonzero(m.subject_id.isin(spec['test_subjects']));train=np.flatnonzero(~m.subject_id.isin(spec['test_subjects']))
    assert not set(m.subject_id.iloc[train])&set(m.subject_id.iloc[test])
    candidates=GRID if spec['family']=='hgb' else ET_GRID
    scores=[];predictions=[];models={};splits=[];timings=[]
    with threadpool_limits(limits=1):
        # Tune at zero lag; freeze settings for 40-ms sensitivity, refit lagged inputs.
        a=inputs(x,'');selected={}
        for arm in ARMS:
            candidate_scores=[]
            for k,p in enumerate(candidates):
                oof=np.full(len(m),np.nan)
                for inner,(u,v) in enumerate(GroupKFold(3).split(train,groups=m.subject_id.iloc[train])):
                    fit,valid=train[u],train[v]
                    assert not set(m.subject_id.iloc[fit])&set(m.subject_id.iloc[valid])
                    if arm==ARMS[0] and k==0:splits.append(dict(inner=inner,fit_subjects=sorted(m.subject_id.iloc[fit].unique().tolist()),valid_subjects=sorted(m.subject_id.iloc[valid].unique().tolist())))
                    fitted=model(spec['family'],p).fit(a[arm][fit],y[fit]);oof[valid]=fitted.predict(a[arm][valid])
                assert np.isfinite(oof[train]).all()
                score=participant_mae(y[train],oof[train],m.subject_id.iloc[train]);candidate_scores.append(score)
                scores.append(dict(arm=arm,candidate=k,mae=score,**p))
            selected[arm]=candidates[int(np.argmin(candidate_scores))]
        for lag,suffix in [(0,''),(40,'_lag40')]:
            a=inputs(x,suffix);r=m.iloc[test].copy();r['repeat']=spec['seed'];r['fold']=spec['fold'];r['family']=spec['family'];r['lag_ms']=lag
            for arm in ARMS:
                begin=time.perf_counter();fitted=model(spec['family'],selected[arm]).fit(a[arm][train],y[train]);fit_seconds=time.perf_counter()-begin
                r[arm]=fitted.predict(a[arm][test]);models[f'{lag}_{arm}']=fitted
                # Warmed single-window inference only, excluding acquisition/features.
                sample=a[arm][test[:1]];fitted.predict(sample);dur=[]
                for _ in range(50):
                    begin=time.perf_counter();fitted.predict(sample);dur.append((time.perf_counter()-begin)*1000)
                timings.append(dict(lag_ms=lag,arm=arm,fit_seconds=fit_seconds,predict_median_ms=float(np.median(dur)),predict_p95_ms=float(np.percentile(dur,95))))
            predictions.append(r)
    pd.concat(predictions).to_csv(dest/'predictions.csv.gz',index=False)
    pd.DataFrame(scores).to_csv(dest/'search.csv',index=False);pd.DataFrame(timings).to_csv(dest/'timing.csv',index=False)
    (dest/'splits.json').write_text(json.dumps(dict(outer=spec,inner=splits,selected=selected),indent=2))
    joblib.dump(models,dest/'models.joblib',compress=3)
    r=dict(**spec,seconds=time.monotonic()-start,fits=42,hashes={n:digest(dest/n) for n in ['predictions.csv.gz','search.csv','timing.csv','splits.json','models.joblib']})
    done.write_text(json.dumps(r,indent=2));return r

def summarize():
    m,_,_=load();p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in OUT.glob('*_*/predictions.csv.gz')],ignore_index=True)
    assert len(p)==len(m)*len(SEEDS)*2*2
    assert not p.duplicated(['family','repeat','lag_ms','window_id']).any()
    for _,g in p.groupby(['family','repeat','lag_ms']):assert set(g.window_id)==set(m.window_id)
    rows=[]
    for (family,seed,lag,subject),g in p.groupby(['family','repeat','lag_ms','subject_id']):
        r=dict(family=family,repeat=seed,lag_ms=lag,subject_id=subject,windows=len(g))
        for arm in ARMS:r[arm]=np.abs(g[arm]-g.knee).mean()
        r['imu_gain']=r['imu']-r['imu_emg'];rows.append(r)
    metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'participant_repeat_metrics.csv',index=False)
    metrics.groupby(['family','repeat','lag_ms'])[list(ARMS)+['imu_gain']].mean().to_csv(OUT/'repeat_summary.csv')
    rows=[]
    for (family,lag),g in metrics.groupby(['family','lag_ms']):
        w=g.groupby('subject_id')[list(ARMS)+['imu_gain']].mean();v=w.imu_gain.to_numpy()
        draws=np.random.default_rng(42).integers(len(v),size=(10000,len(v)));lo,hi=np.percentile(v[draws].mean(axis=1),[2.5,97.5])
        rows.append(dict(family=family,lag_ms=lag,participants=len(v),**w.mean().to_dict(),lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False)
    p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(windows=len(m),participants=int(m.subject_id.nunique()),fits=1260,scope='Conditional participant intervals; repeated refitting sensitivity, not a full training bootstrap'),indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    sig={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),PLAN,DATA/'features.npz',DATA/'windows.csv.gz',DATA/'input_signature.json',ROOT/'run_phase_robustness.py']}
    path=OUT/'input_signature.json'
    if path.exists():assert json.loads(path.read_text())==sig
    else:path.write_text(json.dumps(sig,indent=2))
    m,_,_=load();ids=np.sort(m.subject_id.unique());specs=[]
    for family in ['hgb','extra_trees']:
        for seed in SEEDS:
            for fold,part in enumerate(np.array_split(np.random.default_rng(seed).permutation(ids),5)):
                specs.append(dict(family=family,seed=seed,fold=fold,test_subjects=sorted(part.tolist())))
    (OUT/'outer_folds.json').write_text(json.dumps(specs,indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(task,s) for s in specs]
        for n,f in enumerate(as_completed(jobs),1):
            r=f.result();print(f"Completed {n}/{len(specs)} {r['family']} seed {r['seed']} fold {r['fold']} ({r['seconds']:.0f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
