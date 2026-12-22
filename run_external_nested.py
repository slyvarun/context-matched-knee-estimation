"""Prespecified external H1: LOPO, four grouped inner folds, 12 HGB candidates.

Run with --workers 4. Each completed outer fold is atomic and resumable; no
performance-based truncation, candidate selection across outer tests, or seed search.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime,timezone
import hashlib
import itertools
import json
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
import scipy
from scipy.stats import t as student_t
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/rebuilt/external_gait'
OUT=DATA/'nested_h1'
GRID=[dict(learning_rate=lr,max_leaf_nodes=leaves,l2_regularization=reg)
      for lr,leaves,reg in itertools.product([.03,.1],[7,15,31],[1,10])]
NAMES=['condition','condition_emg','condition_phase','condition_phase_emg']

def load():
    meta=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip')
    with np.load(DATA/'features.npz') as z:
        assert np.array_equal(z['window_id'],meta.window_id.to_numpy())
        x=z['x']; y=z['y']
    keep=meta.phase_eligible.to_numpy()
    meta=meta.loc[keep].reset_index(drop=True); x=x[keep]; y=y[keep]
    c=np.eye(5)[meta.condition_id.to_numpy()-1]
    phase=np.column_stack([np.sin(2*np.pi*meta.phase),np.cos(2*np.pi*meta.phase)])
    inputs=dict(condition=c,condition_emg=np.column_stack([c,x]),
                condition_phase=np.column_stack([c,phase]),
                condition_phase_emg=np.column_stack([c,phase,x]))
    return meta,inputs,y

def paired_subject_mae(y,pred,groups):
    return float(pd.Series(np.abs(y-pred)).groupby(np.asarray(groups)).mean().mean())

def inner_folds(meta,train):
    return [(train[a],train[b]) for a,b in GroupKFold(4).split(train,groups=meta.subject_id.iloc[train])]

def estimator(params):
    return HistGradientBoostingRegressor(max_iter=200,early_stopping=False,
                                        random_state=42,**params)

def run_fold(spec):
    started=time.monotonic()
    subject=spec['test_subject']; target=OUT/f'fold_{subject}'
    target.mkdir(exist_ok=True)
    stamp=OUT/'run_signature.json'
    signature=hashlib.sha256(stamp.read_bytes()).hexdigest()
    completed=target/'complete.json'
    if completed.exists():
        saved=json.loads(completed.read_text())
        assert saved['signature']==signature
        for name,digest in saved['hashes'].items():
            assert hashlib.sha256((target/name).read_bytes()).hexdigest()==digest
        return {'subject':subject,'status':'verified_existing'}
    meta,inputs,y=load()
    train=np.flatnonzero(meta.subject_id.ne(subject)); test=np.flatnonzero(meta.subject_id.eq(subject))
    assert set(meta.subject_id.iloc[train])==set(spec['train_subjects'])
    inner=inner_folds(meta,train)
    preds=meta.iloc[test][['window_id','subject_id','condition_id','trial_key','frame','phase']].copy()
    preds[['true_knee','true_ankle']]=y[test]
    records=[]; selected={}; fits=0
    with threadpool_limits(limits=2):
        for name in NAMES:
            features=inputs[name]
            scores=[]
            for candidate,params in enumerate(GRID):
                oof=np.full(len(meta),np.nan)
                clock=time.monotonic()
                for fold,(fit,valid) in enumerate(inner):
                    assert not set(meta.subject_id.iloc[fit])&set(meta.subject_id.iloc[valid])
                    assert subject not in set(meta.subject_id.iloc[fit])|set(meta.subject_id.iloc[valid])
                    model=estimator(params).fit(features[fit],y[fit,0]); fits+=1
                    oof[valid]=model.predict(features[valid])
                score=paired_subject_mae(y[train,0],oof[train],meta.subject_id.iloc[train])
                scores.append(score)
                records.append(dict(subject_id=subject,input=name,candidate=candidate,
                                    inner_knee_mae=score,seconds=time.monotonic()-clock,**params))
            best=int(np.argmin(scores)); selected[name]=dict(candidate=best,**GRID[best])
            for j,joint in enumerate(['knee','ankle']):
                model=estimator(GRID[best]).fit(features[train],y[train,j]); fits+=1
                preds[f'{name}_{joint}']=model.predict(features[test])
            print(f'Outer {subject}: finished {name}',flush=True)
    assert np.isfinite(preds.select_dtypes(include=np.number).to_numpy()).all()
    for filename,frame in [('predictions.csv.gz',preds),('search.csv',pd.DataFrame(records))]:
        temp=target/('temp_'+filename); frame.to_csv(temp,index=False); temp.replace(target/filename)
    (target/'selected.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
    saved={'subject':subject,'seconds':time.monotonic()-started,'model_fits':fits,
           'signature':signature,'hashes':{n:hashlib.sha256((target/n).read_bytes()).hexdigest()
                                         for n in ['predictions.csv.gz','search.csv','selected.json']}}
    temporary=target/'complete.tmp'
    temporary.write_text(json.dumps(saved,indent=2),encoding='utf-8'); temporary.replace(completed)
    return saved

def intervals(values,confidence=.95):
    a=np.asarray(values,float); rng=np.random.default_rng(42)
    means=a[rng.integers(0,len(a),size=(10000,len(a)))].mean(1)
    tail=(1-confidence)/2
    lo,hi=np.quantile(means,[tail,1-tail])
    return float(a.mean()),float(lo),float(hi)

def summarize(specs):
    frames=[]
    for s in specs:
        folder=OUT/f"fold_{s['test_subject']}"
        assert (folder/'complete.json').exists()
        frames.append(pd.read_csv(folder/'predictions.csv.gz'))
    p=pd.concat(frames,ignore_index=True)
    meta,_,_=load()
    assert not p.window_id.duplicated().any()
    assert set(p.window_id)==set(meta.window_id)
    metrics=[]
    for subject,g in p.groupby('subject_id'):
        for joint in ['knee','ankle']:
            for name in NAMES:
                err=g[f'true_{joint}']-g[f'{name}_{joint}']
                macro=err.abs().groupby(g.condition_id).mean().mean()
                metrics.append(dict(subject_id=subject,joint=joint,model=name,
                                    mae=err.abs().mean(),rmse=np.sqrt(np.mean(err**2)),
                                    condition_macro_mae=macro,windows=len(g)))
    metrics=pd.DataFrame(metrics)
    contrasts=[]; sensitivities=[]
    for joint in ['knee','ankle']:
        a=metrics.loc[metrics.joint.eq(joint)].pivot(index='subject_id',columns='model',values='mae')
        weak=a.condition-a.condition_emg
        phase=a.condition_phase-a.condition_phase_emg
        for name,v in [('sensor_gain_condition',weak),('sensor_gain_phase',phase),
                       ('H1_attenuation',weak-phase)]:
            mean,lo,hi=intervals(v)
            contrasts.append(dict(joint=joint,contrast=name,mean=mean,lower=lo,upper=hi,
                                  participants=len(v),interpretation='conditional participant bootstrap'))
        n=len(phase); mean=float(phase.mean()); se=float(phase.std(ddof=1)/np.sqrt(n))
        _,bl,bu=intervals(phase,.9)
        for margin in [.5,1,2]:
            lower_p=float(student_t.sf((mean+margin)/se,n-1)) if se>0 else float(mean<=-margin)
            upper_p=float(student_t.cdf((mean-margin)/se,n-1)) if se>0 else float(mean>=margin)
            sensitivities.append(dict(joint=joint,margin_deg=margin,tost_p=max(lower_p,upper_p),
                                      bootstrap90_lower=bl,bootstrap90_upper=bu,
                                      bootstrap_within_margin=bl>-margin and bu<margin,
                                      status='engineering sensitivity only, not clinical equivalence'))
    p.to_csv(OUT/'predictions.csv.gz',index=False)
    metrics.to_csv(OUT/'participant_metrics.csv',index=False)
    metrics.groupby(['joint','model'])[['mae','rmse','condition_macro_mae']].mean().to_csv(OUT/'summary.csv')
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    pd.DataFrame(sensitivities).to_csv(OUT/'equivalence_sensitivity.csv',index=False)
    print(pd.DataFrame(contrasts).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--prepare-only',action='store_true'); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((DATA/'frozen_inputs.json').read_text())
    for name,digest in frozen.items():
        path=DATA/name if (DATA/name).exists() else ROOT/'docs/bilateral_journal'/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest, name
    specs=json.loads((DATA/'outer_folds.json').read_text())
    signature={'inputs':frozen,'grid':GRID,'names':NAMES,'max_iter':200,'inner_folds':4,
               'selection':'equal-participant knee MAE, earliest candidate breaks ties',
               'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'python':platform.python_version(),'numpy':np.__version__,
               'pandas':pd.__version__,'sklearn':sklearn.__version__,'scipy':scipy.__version__}
    sig_path=OUT/'run_signature.json'
    if sig_path.exists(): assert json.loads(sig_path.read_text())==signature,'Run specification changed'
    else: sig_path.write_text(json.dumps(signature,indent=2),encoding='utf-8')
    meta,_,_=load(); inner_manifest=[]
    for s in specs:
        subject=s['test_subject']; train=np.flatnonzero(meta.subject_id.ne(subject))
        for i,(fit,valid) in enumerate(inner_folds(meta,train)):
            inner_manifest.append(dict(outer_subject=subject,inner_fold=i,
                                       train=sorted(meta.subject_id.iloc[fit].unique().tolist()),
                                       validation=sorted(meta.subject_id.iloc[valid].unique().tolist())))
    (OUT/'inner_folds.json').write_text(json.dumps(inner_manifest,indent=2),encoding='utf-8')
    if args.prepare_only:
        print(f'Frozen {len(specs)} outer folds and {len(inner_manifest)} inner splits; no fitting.'); return
    started=time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_fold,s):s for s in specs}
        for k,future in enumerate(as_completed(futures),1):
            result=future.result(); print(f"COMPLETE {k}/{len(specs)} subject={result['subject']}",flush=True)
    summarize(specs)
    (OUT/'run_complete.json').write_text(json.dumps(dict(
        completed_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-started,
        outer_folds=len(specs),workers=args.workers,threads_per_worker=2,
        scientific_scope='External protocol replication on processed recordings'),indent=2),encoding='utf-8')

if __name__=='__main__': main()
