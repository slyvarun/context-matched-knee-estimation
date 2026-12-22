"""Repeated grouped nested tuning with leakage-safe nested phase stacking."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from run_matched_phase_accuracy import ROOT,DATA,load_matched,digest
from run_external_past_phase import learner,unit_phase
from run_external_controlled_swap import now

OUT=DATA/'phase_robustness_20261212';PLAN=ROOT/'docs/bilateral_journal/ROBUSTNESS_PLAN_20261212.txt'
SEEDS=(101,202,303)
GRID=[dict(learning_rate=lr,max_leaf_nodes=leaves) for lr in [.05,.1] for leaves in [7,15]]
NAMES=('reference','reference_sensors','estimated','estimated_sensors')

def angle_model(params):
    return HistGradientBoostingRegressor(max_iter=100,l2_regularization=1,random_state=42,early_stopping=False,**params)

def designs(c,x,ref,estimated):
    return dict(reference=np.column_stack([c,ref]),reference_sensors=np.column_stack([c,ref,x]),
        estimated=np.column_stack([c,estimated]),estimated_sensors=np.column_stack([c,estimated,x]))

def phase_stack(meta,features,reference,train,test,label,models,manifest):
    """No held-out participant is used even in train-side phase feature fits."""
    estimate=np.full((len(meta),2),np.nan)
    for k,(a,b) in enumerate(GroupKFold(3).split(train,groups=meta.subject_id.iloc[train])):
        fit,hold=train[a],train[b]
        assert not set(meta.subject_id.iloc[fit])&set(meta.subject_id.iloc[hold])
        assert not set(meta.subject_id.iloc[fit])&set(meta.subject_id.iloc[test])
        tag=f'{label}_crossfit{k}'
        for j in range(2):
            model=learner().fit(features[fit],reference[fit,j]);models[tag+f'_{j}']=model
            estimate[hold,j]=model.predict(features[hold])
        manifest.append(dict(tag=tag,fit_rows=fit.tolist(),predict_rows=hold.tolist(),excluded_rows=test.tolist()))
    tag=label+'_held'
    for j in range(2):
        model=learner().fit(features[train],reference[train,j]);models[tag+f'_{j}']=model
        estimate[test,j]=model.predict(features[test])
    manifest.append(dict(tag=tag,fit_rows=train.tolist(),predict_rows=test.tolist(),excluded_rows=test.tolist()))
    estimate[train]=unit_phase(estimate[train]);estimate[test]=unit_phase(estimate[test])
    return estimate

def specs(meta):
    subjects=np.sort(meta.subject_id.unique());result=[]
    for seed in SEEDS:
        for fold,ids in enumerate(np.array_split(np.random.default_rng(seed).permutation(subjects),5)):
            result.append(dict(seed=seed,fold=fold,test_subjects=sorted(ids.tolist())))
    return result

def run_fold(spec):
    start=time.monotonic();folder=OUT/f"repeat{spec['seed']}_fold{spec['fold']}";folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        saved=json.loads((folder/'complete.json').read_text())
        for name,h in saved['hashes'].items():assert digest(folder/name)==h
        return saved
    meta,x,y,c=load_matched();test=np.flatnonzero(meta.subject_id.isin(spec['test_subjects']));train=np.flatnonzero(~meta.subject_id.isin(spec['test_subjects']))
    features=np.column_stack([c,x]);reference=np.column_stack([np.sin(2*np.pi*meta.phase),np.cos(2*np.pi*meta.phase)])
    phase_models={};angle_models={};manifest=[];cache={};records=[]
    scores={name:np.full((4,len(meta)),np.nan) for name in NAMES}
    with threadpool_limits(limits=2):
        for inner,(a,b) in enumerate(GroupKFold(3).split(train,groups=meta.subject_id.iloc[train])):
            fit,valid=train[a],train[b];label=f'inner{inner}'
            estimated=phase_stack(meta,features,reference,fit,valid,label,phase_models,manifest)
            cache[label]=estimated
            arrays=designs(c,x,reference,estimated)
            for name in NAMES:
                for candidate,params in enumerate(GRID):
                    model=angle_model(params).fit(arrays[name][fit],y[fit])
                    scores[name][candidate,valid]=model.predict(arrays[name][valid])
        selected={}
        for name in NAMES:
            values=[]
            for k in range(4):
                assert np.isfinite(scores[name][k,train]).all()
                value=pd.Series(np.abs(scores[name][k,train]-y[train])).groupby(meta.subject_id.iloc[train].to_numpy()).mean().mean()
                values.append(value);records.append(dict(input=name,candidate=k,inner_mae=value,**GRID[k]))
            best=int(np.argmin(values));selected[name]=dict(candidate=best,**GRID[best])
        estimated=phase_stack(meta,features,reference,train,test,'outer',phase_models,manifest);cache['outer']=estimated
        arrays=designs(c,x,reference,estimated)
        result=meta.iloc[test][['window_id','subject_id','trial_key','phase']].copy();result['true_knee']=y[test]
        result['estimated_phase']=np.mod(np.arctan2(estimated[test,0],estimated[test,1])/(2*np.pi),1)
        result['repeat']=spec['seed'];result['fold']=spec['fold']
        for name in NAMES:
            params=selected[name].copy();params.pop('candidate')
            model=angle_model(params).fit(arrays[name][train],y[train]);angle_models[name]=model
            result[name]=model.predict(arrays[name][test])
    result.to_csv(folder/'predictions.csv.gz',index=False)
    np.savez_compressed(folder/'phase_cache.npz',**cache,**{name+'_inner_predictions':v for name,v in scores.items()})
    pd.DataFrame(records).to_csv(folder/'search.csv',index=False)
    (folder/'selected.json').write_text(json.dumps(selected,indent=2));(folder/'phase_manifest.json').write_text(json.dumps(manifest))
    joblib.dump(dict(phase=phase_models,angle=angle_models),folder/'models.joblib',compress=3)
    saved=dict(**spec,seconds=time.monotonic()-start,fits=84,hashes={n:digest(folder/n) for n in
        ['predictions.csv.gz','phase_cache.npz','search.csv','selected.json','phase_manifest.json','models.joblib']})
    (folder/'complete.json').write_text(json.dumps(saved,indent=2));return saved

def summarize():
    p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(OUT.glob('repeat*_fold*/predictions.csv.gz'))],ignore_index=True)
    assert len(p)==3*16590 and not p.duplicated(['repeat','window_id']).any()
    rows=[]
    for (repeat,subject),g in p.groupby(['repeat','subject_id']):
        row=dict(repeat=repeat,subject_id=subject)
        for name in NAMES:row[name]=np.abs(g[name]-g.true_knee).mean()
        d=np.mod(g.estimated_phase-g.phase+.5,1)-.5;row['phase_error']=np.abs(d).mean()
        row['reference_gain']=row['reference']-row['reference_sensors'];row['estimated_gain']=row['estimated']-row['estimated_sensors']
        row['contrast']=row['estimated_gain']-row['reference_gain'];rows.append(row)
    m=pd.DataFrame(rows);m.to_csv(OUT/'participant_repeat_metrics.csv',index=False)
    m.groupby('repeat').mean(numeric_only=True).drop(columns='subject_id').to_csv(OUT/'repeat_summary.csv')
    mean=m.groupby('subject_id').mean(numeric_only=True).drop(columns='repeat');mean.to_csv(OUT/'participant_metrics.csv')
    rows=[]
    for label,g in [('repeat_average',mean)]+[(str(seed),m[m.repeat.eq(seed)].set_index('subject_id')) for seed in SEEDS]:
        draws=np.random.default_rng(42).integers(49,size=(10000,49))
        for name in ['reference_gain','estimated_gain','contrast']:
            a=g[name].to_numpy();lo,hi=np.percentile(a[draws].mean(axis=1),[2.5,97.5])
            rows.append(dict(analysis=label,contrast=name,mean=a.mean(),lower=lo,upper=hi))
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False);p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(completed=now(),repeats=3,participants=49,fits=1260),indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args();OUT.mkdir(exist_ok=True)
    paths=[Path(__file__),PLAN,ROOT/'run_external_past_phase.py',ROOT/'run_matched_phase_accuracy.py',DATA/'features.npz',DATA/'windows.csv.gz']
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths};file=OUT/'input_signature.json'
    if file.exists():assert json.loads(file.read_text())==sig
    else:file.write_text(json.dumps(sig,indent=2))
    meta,_,_,_=load_matched();jobspec=specs(meta);(OUT/'outer_folds.json').write_text(json.dumps(jobspec,indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_fold,s) for s in jobspec]
        for i,j in enumerate(as_completed(jobs),1):
            r=j.result();print(f"Completed {i}/15 repeat {r['seed']} fold {r['fold']} ({r['seconds']:.1f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
