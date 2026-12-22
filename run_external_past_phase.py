"""All-window fixed-setting LOPO with participant-cross-fitted EMG phase."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from run_external_controlled_swap import ROOT,DATA,digest,now

OUT=DATA/'past_phase_20261212'
PLAN=ROOT/'docs/bilateral_journal/PAST_PHASE_PLAN_20261212.txt'
NAMES=['condition','sensors','estimated_phase','phase_sensors']

def learner():
    return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,
        learning_rate=.1,l2_regularization=1,early_stopping=False,random_state=42)

def unit_phase(z):
    norms=np.linalg.norm(z,axis=1);result=z/np.maximum(norms[:,None],1e-8)
    result[norms<1e-8]=[0.,1.]
    return result

def angle_inputs(condition,sensors,phase):
    return {'condition':condition,'sensors':np.column_stack([condition,sensors]),
        'estimated_phase':np.column_stack([condition,phase]),
        'phase_sensors':np.column_stack([condition,phase,sensors])}

def load_all():
    meta=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip')
    with np.load(DATA/'features.npz') as z:
        np.testing.assert_array_equal(z['window_id'],meta.window_id)
        x=z['x'];y=z['y']
    assert len(meta)==24718 and meta.subject_id.nunique()==49
    assert np.isfinite(x).all() and np.isfinite(y).all()
    c=np.eye(5)[meta.condition_id.to_numpy()-1]
    return meta,x,y,c

def partitions(meta,train):
    parts=[]
    for fit,hold in GroupKFold(4).split(train,groups=meta.subject_id.iloc[train]):
        fit,hold=train[fit],train[hold]
        labeled=fit[meta.phase_eligible.iloc[fit].to_numpy()]
        assert not set(meta.subject_id.iloc[labeled])&set(meta.subject_id.iloc[hold])
        parts.append((labeled,hold))
    assert sorted(np.concatenate([h for _,h in parts]))==sorted(train)
    return parts

def run_fold(subject):
    start=time.monotonic();dest=OUT/f'fold_{subject}';dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        stamp=json.loads((dest/'complete.json').read_text())
        for name,h in stamp['hashes'].items():assert digest(dest/name)==h
        return stamp
    meta,x,y,c=load_all();train=np.flatnonzero(meta.subject_id.ne(subject));test=np.flatnonzero(meta.subject_id.eq(subject))
    original=next(s for s in json.loads((DATA/'outer_folds.json').read_text()) if s['test_subject']==subject)
    assert set(meta.subject_id.iloc[train])==set(original['train_subjects'])
    features=np.column_stack([c,x]);reference=np.column_stack([np.sin(2*np.pi*meta.phase),np.cos(2*np.pi*meta.phase)])
    inferred=np.full((len(meta),2),np.nan);fold_id=np.full(len(meta),-1);manifest=[];models={}
    with threadpool_limits(limits=2):
        for i,(fit,hold) in enumerate(partitions(meta,train)):
            assert subject not in set(meta.subject_id.iloc[fit])|set(meta.subject_id.iloc[hold])
            for j in range(2):inferred[hold,j]=learner().fit(features[fit],reference[fit,j]).predict(features[hold])
            fold_id[hold]=i
            manifest.append(dict(fold=i,fit_subjects=sorted(meta.subject_id.iloc[fit].unique().tolist()),
                hold_subjects=sorted(meta.subject_id.iloc[hold].unique().tolist()),fit_labeled_windows=len(fit),hold_windows=len(hold)))
        phase_train=train[meta.phase_eligible.iloc[train].to_numpy()]
        for j in range(2):
            model=learner().fit(features[phase_train],reference[phase_train,j]);models[f'phase_{j}']=model
            inferred[test,j]=model.predict(features[test])
        raw_norm=np.linalg.norm(inferred,axis=1);inferred=unit_phase(inferred)
        assert np.isfinite(inferred).all()
        arrays=angle_inputs(c,x,inferred)
        result=meta.iloc[test][['window_id','subject_id','condition_id','trial_key','frame','phase_eligible','phase']].copy()
        result['estimated_phase']=np.mod(np.arctan2(inferred[test,0],inferred[test,1])/(2*np.pi),1)
        result['phase_vector_norm']=raw_norm[test]
        for j,joint in enumerate(['knee','ankle']):
            result[f'true_{joint}']=y[test,j]
            for name,z in arrays.items():
                model=learner().fit(z[train],y[train,j]);models[f'{name}_{joint}']=model
                result[f'{name}_{joint}']=model.predict(z[test])
    phase_oof=meta.iloc[train][['window_id','subject_id','phase_eligible','phase']].copy()
    phase_oof['crossfit_fold']=fold_id[train]
    phase_oof['predicted_sin']=inferred[train,0];phase_oof['predicted_cos']=inferred[train,1]
    phase_oof['raw_norm']=raw_norm[train]
    phase_oof.to_csv(dest/'training_phase.csv.gz',index=False)
    result.to_csv(dest/'predictions.csv.gz',index=False)
    (dest/'phase_partitions.json').write_text(json.dumps(manifest,indent=2))
    joblib.dump(models,dest/'final_models.joblib',compress=3)
    stamp=dict(subject=subject,seconds=time.monotonic()-start,model_fits=18,
        hashes={n:digest(dest/n) for n in ['predictions.csv.gz','training_phase.csv.gz','phase_partitions.json','final_models.joblib']})
    (dest/'complete.json').write_text(json.dumps(stamp,indent=2));return stamp

def summarize():
    p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(OUT.glob('fold_*/predictions.csv.gz'))],ignore_index=True)
    assert len(p)==24718 and not p.window_id.duplicated().any()
    records=[];phase_rows=[]
    for subject,g in p.groupby('subject_id'):
        for scope,h in [('all_windows',g),('phase_eligible',g[g.phase_eligible]),('outside_annotated_cycle',g[~g.phase_eligible])]:
            if h.empty:continue
            for joint in ['knee','ankle']:
                for name in NAMES:
                    e=h[f'{name}_{joint}']-h[f'true_{joint}']
                    records.append(dict(subject_id=subject,scope=scope,joint=joint,model=name,windows=len(h),mae=np.abs(e).mean(),rmse=np.sqrt((e*e).mean())))
        h=g[g.phase_eligible];distance=np.abs(h.phase-h.estimated_phase)
        phase_rows.append(dict(subject_id=subject,windows=len(h),circular_mae_cycles=np.minimum(distance,1-distance).mean()))
    metrics=pd.DataFrame(records);metrics.to_csv(OUT/'participant_metrics.csv',index=False)
    metrics.groupby(['scope','joint','model'])[['mae','rmse']].mean().to_csv(OUT/'summary.csv')
    pd.DataFrame(phase_rows).to_csv(OUT/'phase_errors.csv',index=False)
    rows=[]
    for (scope,joint),g in metrics.groupby(['scope','joint']):
        w=g.pivot(index='subject_id',columns='model',values='mae')
        draw=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
        for a,b in [('estimated_phase','phase_sensors'),('sensors','phase_sensors'),('condition','sensors'),('condition','estimated_phase')]:
            d=(w[a]-w[b]).to_numpy();lo,hi=np.percentile(d[draw].mean(axis=1),[2.5,97.5])
            rows.append(dict(scope=scope,joint=joint,baseline=a,model=b,gain=d.mean(),lower=lo,upper=hi,subjects=len(w)))
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False);p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(completed=now(),subjects=49,windows=len(p),model_fits=882),indent=2))
    print(pd.DataFrame(rows).query("scope=='all_windows'").to_string(index=False),flush=True)
    print('Phase circular MAE cycles:',pd.DataFrame(phase_rows).circular_mae_cycles.mean(),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    paths=[Path(__file__),PLAN,ROOT/'prepare_external_gait.py',ROOT/'run_external_controlled_swap.py',ROOT/'audit_external_past_features.py',
        DATA/'features.npz',DATA/'windows.csv.gz',DATA/'outer_folds.json',OUT/'feature_audit.json']
    assert json.loads((OUT/'feature_audit.json').read_text())['status']=='passed'
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths};dest=OUT/'input_signature.json'
    if dest.exists():assert json.loads(dest.read_text())==sig
    else:dest.write_text(json.dumps(sig,indent=2))
    meta,_,_,_=load_all();ids=sorted(meta.subject_id.unique().tolist())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_fold,s) for s in ids]
        for i,j in enumerate(as_completed(jobs),1):
            r=j.result();print(f"Completed {i}/49 subject {r['subject']} ({r['seconds']:.1f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
