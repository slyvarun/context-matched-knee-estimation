"""Cross-fitted reference-phase residuals with a context-only stage control."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from run_matched_phase_accuracy import ROOT,DATA,OUT as MATCHED,load_matched,phase_features,digest
from run_external_past_phase import learner
from run_external_controlled_swap import now

OUT=DATA/'reference_residual_20261212'
PLAN=ROOT/'docs/bilateral_journal/RESIDUAL_PLAN_20261212.txt'

def fit_fold(subject):
    start=time.monotonic();folder=OUT/f'fold_{subject}';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        stamp=json.loads((folder/'complete.json').read_text())
        for f,h in stamp['hashes'].items():assert digest(folder/f)==h
        return stamp
    meta,x,y,c=load_matched();train=np.flatnonzero(meta.subject_id.ne(subject));test=np.flatnonzero(meta.subject_id.eq(subject))
    context=phase_features(c,x,meta.phase.to_numpy(),False);aug=phase_features(c,x,meta.phase.to_numpy(),True)
    oof=np.full(len(meta),np.nan);ids=np.full(len(meta),-1);models={};manifest=[]
    with threadpool_limits(limits=2):
        for fold,(a,b) in enumerate(GroupKFold(4).split(train,groups=meta.subject_id.iloc[train])):
            fit,hold=train[a],train[b]
            assert not set(meta.subject_id.iloc[fit])&set(meta.subject_id.iloc[hold])
            assert subject not in set(meta.subject_id.iloc[fit])|set(meta.subject_id.iloc[hold])
            g=learner().fit(context[fit],y[fit]);models[f'crossfit_{fold}']=g
            oof[hold]=g.predict(context[hold]);ids[hold]=fold
            manifest.append(dict(fold=fold,fit_subjects=sorted(meta.subject_id.iloc[fit].unique().tolist()),hold_subjects=sorted(meta.subject_id.iloc[hold].unique().tolist())))
        assert np.isfinite(oof[train]).all()
        g=learner().fit(context[train],y[train]);models['baseline']=g;base=g.predict(context[test])
        prior=pd.read_csv(MATCHED/f'fold_{subject}/predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[test]]
        np.testing.assert_array_equal(base,prior.reference_context)
        result=meta.iloc[test][['window_id','subject_id','trial_key']].copy()
        result['true_knee']=y[test];result['baseline']=base;result['direct_augmented']=prior.reference_augmented.to_numpy()
        for name,z in [('context_residual',context),('sensor_residual',aug)]:
            h=learner().fit(z[train],y[train]-oof[train]);models[name]=h
            correction=h.predict(z[test]);result[name+'_correction']=correction;result[name]=base+correction
    training=meta.iloc[train][['window_id','subject_id']].copy()
    training['crossfit_fold']=ids[train];training['true_knee']=y[train];training['baseline_oof']=oof[train];training['residual_target']=y[train]-oof[train]
    training.to_csv(folder/'training_residuals.csv.gz',index=False);result.to_csv(folder/'predictions.csv.gz',index=False)
    (folder/'partitions.json').write_text(json.dumps(manifest,indent=2));joblib.dump(models,folder/'models.joblib',compress=3)
    stamp=dict(subject=subject,seconds=time.monotonic()-start,models=7,
        hashes={f:digest(folder/f) for f in ['training_residuals.csv.gz','predictions.csv.gz','partitions.json','models.joblib']})
    (folder/'complete.json').write_text(json.dumps(stamp,indent=2));return stamp

def summarize():
    p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(OUT.glob('fold_*/predictions.csv.gz'))],ignore_index=True)
    assert len(p)==16590 and not p.window_id.duplicated().any()
    rows=[]
    for subject,g in p.groupby('subject_id'):
        r=g.true_knee-g.baseline;energy=np.sum(r*r)
        for name in ['baseline','direct_augmented','context_residual','sensor_residual']:
            error=g.true_knee-g[name];correction=g[name]-g.baseline
            corr=np.corrcoef(r,correction)[0,1] if np.std(r)>1e-12 and np.std(correction)>1e-12 else np.nan
            rows.append(dict(subject_id=subject,model=name,mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2)),
                residual_skill=1-np.sum(error**2)/energy if energy>1e-12 else np.nan,residual_correlation=corr))
    m=pd.DataFrame(rows);m.to_csv(OUT/'participant_metrics.csv',index=False)
    m.groupby('model')[['mae','rmse','residual_skill','residual_correlation']].mean().to_csv(OUT/'summary.csv')
    pivot=m.pivot(index='subject_id',columns='model',values='mae');draw=np.random.default_rng(42).integers(49,size=(10000,49));rows=[]
    for a,b in [('context_residual','sensor_residual'),('baseline','sensor_residual'),('direct_augmented','sensor_residual'),('baseline','context_residual')]:
        d=(pivot[a]-pivot[b]).to_numpy();lo,hi=np.percentile(d[draw].mean(axis=1),[2.5,97.5])
        rows.append(dict(baseline=a,model=b,gain=d.mean(),lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False);p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(completed=now(),participants=49,windows=len(p),models=343),indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();OUT.mkdir(exist_ok=True)
    assert json.loads((MATCHED/'verification.json').read_text())['status']=='passed'
    paths=[Path(__file__),PLAN,ROOT/'run_matched_phase_accuracy.py',ROOT/'run_external_past_phase.py',
        DATA/'features.npz',DATA/'windows.csv.gz',MATCHED/'verification.json']+list(MATCHED.glob('fold_*/predictions.csv.gz'))
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths};file=OUT/'input_signature.json'
    if file.exists():assert json.loads(file.read_text())==sig
    else:file.write_text(json.dumps(sig,indent=2))
    meta,_,_,_=load_matched()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(fit_fold,s) for s in sorted(meta.subject_id.unique().tolist())]
        for i,j in enumerate(as_completed(jobs),1):
            r=j.result();print(f"Completed {i}/49 subject {r['subject']} ({r['seconds']:.1f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
