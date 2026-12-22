"""Matched-window, fixed-budget knee evaluation over phase information."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_external_past_phase import ROOT,DATA,learner,load_all,digest
from run_external_controlled_swap import now

OUT=DATA/'matched_phase_20261212'
PAST=DATA/'past_phase_20261212'
PLAN=ROOT/'docs/bilateral_journal/MATCHED_PHASE_PLAN_20261212.txt'
SEEDS=(42,43,44)
LEVELS=(.02,.05,.10)

def jitter_phase(reference,sd,seed):
    return np.mod(reference+sd*np.random.default_rng(seed).normal(size=len(reference)),1)

def phase_features(c,x,phase,sensors):
    z=np.column_stack([c,np.sin(2*np.pi*phase),np.cos(2*np.pi*phase)])
    return np.column_stack([z,x]) if sensors else z

def load_matched():
    meta,x,y,c=load_all();keep=meta.phase_eligible.to_numpy()
    meta=meta.loc[keep].reset_index(drop=True)
    assert len(meta)==16590 and meta.subject_id.nunique()==49
    return meta,x[keep],y[keep,0].astype(np.float64),c[keep]

def phases(meta,subject):
    train=np.flatnonzero(meta.subject_id.ne(subject));test=np.flatnonzero(meta.subject_id.eq(subject))
    folder=PAST/f'fold_{subject}'
    oof=pd.read_csv(folder/'training_phase.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[train]]
    hold=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[test]]
    assert subject not in set(oof.subject_id) and set(hold.subject_id)=={subject}
    estimated=np.empty(len(meta))
    estimated[train]=np.mod(np.arctan2(oof.predicted_sin,oof.predicted_cos)/(2*np.pi),1)
    estimated[test]=hold.estimated_phase
    arms={'reference':meta.phase.to_numpy(),'estimated':estimated}
    for sd in LEVELS:
        for seed in SEEDS:arms[f'jitter{int(sd*100):02d}_seed{seed}']=jitter_phase(meta.phase.to_numpy(),sd,seed)
    return arms,train,test

def fit_fold(subject):
    start=time.monotonic();folder=OUT/f'fold_{subject}';folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        stamp=json.loads((folder/'complete.json').read_text())
        for file,h in stamp['hashes'].items():assert digest(folder/file)==h
        return stamp
    meta,x,y,c=load_matched();arms,train,test=phases(meta,subject)
    spec=next(s for s in json.loads((DATA/'outer_folds.json').read_text()) if s['test_subject']==subject)
    assert set(meta.subject_id.iloc[train])==set(spec['train_subjects'])
    result=meta.iloc[test][['window_id','subject_id','trial_key','condition_id','phase']].copy()
    result['true_knee']=y[test];models={}
    with threadpool_limits(limits=2):
        for name,z in [('condition',c),('sensors',np.column_stack([c,x]))]:
            fitted=learner().fit(z[train],y[train]);models[name]=fitted;result[name]=fitted.predict(z[test])
        for arm,phase in arms.items():
            result[arm+'_phase']=phase[test]
            for sensor in [False,True]:
                name=arm+('_augmented' if sensor else '_context')
                z=phase_features(c,x,phase,sensor)
                fitted=learner().fit(z[train],y[train]);models[name]=fitted;result[name]=fitted.predict(z[test])
    result.to_csv(folder/'predictions.csv.gz',index=False)
    joblib.dump(models,folder/'models.joblib',compress=3)
    stamp=dict(subject=subject,seconds=time.monotonic()-start,models=len(models),
        hashes={f:digest(folder/f) for f in ['predictions.csv.gz','models.joblib']})
    (folder/'complete.json').write_text(json.dumps(stamp,indent=2));return stamp

def summarize():
    p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(OUT.glob('fold_*/predictions.csv.gz'))],ignore_index=True)
    assert len(p)==16590 and not p.window_id.duplicated().any()
    rows=[]
    arm_names=['reference','estimated']+[f'jitter{int(sd*100):02d}_seed{seed}' for sd in LEVELS for seed in SEEDS]
    for subject,g in p.groupby('subject_id'):
        for name in arm_names:
            seed=int(name.split('seed')[1]) if 'seed' in name else -1
            arm=name.split('_seed')[0]
            d=np.mod(g[name+'_phase']-g.phase+.5,1)-.5
            a=np.abs(g[name+'_context']-g.true_knee).mean();b=np.abs(g[name+'_augmented']-g.true_knee).mean()
            rows.append(dict(subject_id=subject,arm=arm,seed=seed,context_mae=a,augmented_mae=b,gain=a-b,
                phase_mae_cycles=np.abs(d).mean(),condition_mae=np.abs(g.condition-g.true_knee).mean(),
                sensors_mae=np.abs(g.sensors-g.true_knee).mean()))
    perseed=pd.DataFrame(rows);perseed.to_csv(OUT/'participant_seed_metrics.csv',index=False)
    metrics=perseed.groupby(['subject_id','arm']).mean(numeric_only=True).drop(columns='seed').reset_index()
    metrics.to_csv(OUT/'participant_metrics.csv',index=False)
    metrics.groupby('arm').mean(numeric_only=True).drop(columns='subject_id').to_csv(OUT/'summary.csv')
    draws=np.random.default_rng(42).integers(49,size=(10000,49));contrasts=[]
    pivot=metrics.pivot(index='subject_id',columns='arm',values='gain')
    values={name:pivot[name] for name in pivot.columns}
    for name in pivot.columns:
        if name!='reference':values[name+'_minus_reference']=pivot[name]-pivot.reference
    weak=metrics[metrics.arm.eq('reference')].set_index('subject_id').sort_index()
    values['weak_sensor_gain']=weak.condition_mae-weak.sensors_mae
    for name,series in values.items():
        a=series.to_numpy();lo,hi=np.percentile(a[draws].mean(axis=1),[2.5,97.5])
        contrasts.append(dict(contrast=name,mean=a.mean(),lower=lo,upper=hi,participants=len(a)))
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(completed=now(),participants=49,windows=len(p),models=1176),indent=2))
    print(pd.DataFrame(contrasts).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    assert json.loads((PAST/'verification.json').read_text())['status']=='passed'
    paths=[Path(__file__),PLAN,ROOT/'run_external_past_phase.py',ROOT/'run_external_controlled_swap.py',
        DATA/'windows.csv.gz',DATA/'features.npz',DATA/'outer_folds.json',PAST/'verification.json']
    for folder in sorted(PAST.glob('fold_*')):
        paths += [folder/'training_phase.csv.gz',folder/'predictions.csv.gz',folder/'phase_partitions.json']
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths};dest=OUT/'input_signature.json'
    if dest.exists():assert json.loads(dest.read_text())==sig
    else:dest.write_text(json.dumps(sig,indent=2))
    meta,_,_,_=load_matched();ids=sorted(meta.subject_id.unique().tolist())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(fit_fold,s) for s in ids]
        for i,j in enumerate(as_completed(jobs),1):
            r=j.result();print(f"Completed {i}/49 subject {r['subject']} ({r['seconds']:.1f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
