"""Prespecified nested participant evaluation; zero-lag primary and 40-ms sensitivity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,json,time
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from prepare_bliss_validation import ROOT,OUT as BASE,PLAN,digest
from run_phase_robustness import phase_stack,angle_model,GRID

DATA=BASE/'evaluation';OUT=BASE/'nested'
NAMES=('constant','emg','imu','imu_emg','reference','reference_emg','emg_phase','emg_phase_emg','imu_phase','imu_phase_emg')

def load_data():
    m=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip')
    if 'AB2930' in set(m.subject_id) or m.subject_id.nunique()<15:raise ValueError('Evaluation role or cohort size failure')
    if m.window_id.duplicated().any():raise ValueError('Duplicate observation keys')
    x=dict(np.load(DATA/'features.npz'));y=m.knee.to_numpy(float)
    for k,v in x.items():
        if len(v)!=len(m) or not np.isfinite(v).all():raise ValueError('Feature/metadata mismatch')
    if not np.isfinite(y).all():raise ValueError('Invalid target')
    c=np.ones((len(m),1));ref=np.column_stack([np.sin(2*np.pi*m.phase),np.cos(2*np.pi*m.phase)])
    return m,x,y,c,ref

def designs(c,s,i,ref,ep,ip):
    return dict(constant=c,emg=np.column_stack([c,s]),imu=np.column_stack([c,i]),imu_emg=np.column_stack([c,i,s]),
        reference=np.column_stack([c,ref]),reference_emg=np.column_stack([c,ref,s]),emg_phase=np.column_stack([c,ep]),
        emg_phase_emg=np.column_stack([c,ep,s]),imu_phase=np.column_stack([c,ip]),imu_phase_emg=np.column_stack([c,ip,s]))

def nested_phase(m,c,source,ref,fit,hold,label,kind,models,manifest,cache):
    before=len(manifest)
    value=phase_stack(m,np.column_stack([c,source]),ref,fit,hold,label,models,manifest)
    for entry in manifest[before:]:entry.update(cache_key=label,source=kind)
    cache[label]=value
    return value

def run_fold(spec):
    folder=OUT/f"fold{spec['fold']}";folder.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    if (folder/'complete.json').exists():
        saved=json.loads((folder/'complete.json').read_text())
        for n,h in saved['hashes'].items():assert digest(folder/n)==h
        return saved
    m,x,y,c,ref=load_data();test=np.flatnonzero(m.subject_id.isin(spec['test_subjects']));train=np.flatnonzero(~m.subject_id.isin(spec['test_subjects']))
    phase_models={};angle_models={};manifest=[];cache={};records=[]
    scores={n:np.full((4,len(m)),np.nan) for n in NAMES}
    with threadpool_limits(limits=2):
        for inner,(a,b) in enumerate(GroupKFold(3).split(train,groups=m.subject_id.iloc[train])):
            fit,valid=train[a],train[b]
            ep=nested_phase(m,c,x['emg'],ref,fit,valid,f'inner{inner}emg','emg',phase_models,manifest,cache)
            ip=nested_phase(m,c,x['imu'],ref,fit,valid,f'inner{inner}imu','imu',phase_models,manifest,cache)
            arrays=designs(c,x['emg'],x['imu'],ref,ep,ip)
            for name in NAMES:
                for candidate,params in enumerate(GRID):
                    model=angle_model(params).fit(arrays[name][fit],y[fit]);scores[name][candidate,valid]=model.predict(arrays[name][valid])
        selected={}
        for name in NAMES:
            values=[]
            for k,params in enumerate(GRID):
                assert np.isfinite(scores[name][k,train]).all()
                val=pd.Series(np.abs(scores[name][k,train]-y[train])).groupby(m.subject_id.iloc[train].to_numpy()).mean().mean()
                values.append(val);records.append(dict(input=name,candidate=k,inner_mae=val,**params))
            best=int(np.argmin(values));selected[name]=dict(candidate=best,**GRID[best])
        predictions=[]
        for lag,suffix in [(0,''),(40,'_lag40')]:
            ep=nested_phase(m,c,x['emg'+suffix],ref,train,test,f'outer{lag}emg','emg'+suffix,phase_models,manifest,cache)
            ip=nested_phase(m,c,x['imu'+suffix],ref,train,test,f'outer{lag}imu','imu'+suffix,phase_models,manifest,cache)
            arrays=designs(c,x['emg'+suffix],x['imu'+suffix],ref,ep,ip)
            result=m.iloc[test].copy();result['fold']=spec['fold'];result['lag_ms']=lag
            result['estimated_emg_phase']=np.mod(np.arctan2(ep[test,0],ep[test,1])/(2*np.pi),1)
            result['estimated_imu_phase']=np.mod(np.arctan2(ip[test,0],ip[test,1])/(2*np.pi),1)
            for name in NAMES:
                params={k:v for k,v in selected[name].items() if k!='candidate'}
                model=angle_model(params).fit(arrays[name][train],y[train]);angle_models[f'{lag}_{name}']=model
                result[name]=model.predict(arrays[name][test])
            predictions.append(result)
    pd.concat(predictions).to_csv(folder/'predictions.csv.gz',index=False)
    np.savez_compressed(folder/'phase_cache.npz',**cache,**{n+'_inner_predictions':v for n,v in scores.items()})
    pd.DataFrame(records).to_csv(folder/'search.csv',index=False)
    (folder/'selected.json').write_text(json.dumps(selected,indent=2));(folder/'phase_manifest.json').write_text(json.dumps(manifest))
    joblib.dump(dict(phase=phase_models,angle=angle_models),folder/'models.joblib',compress=3)
    stamp=dict(**spec,seconds=time.monotonic()-start,fits=220,hashes={n:digest(folder/n) for n in ['predictions.csv.gz','phase_cache.npz','search.csv','selected.json','phase_manifest.json','models.joblib']})
    (folder/'complete.json').write_text(json.dumps(stamp,indent=2));return stamp

def summarize():
    meta,*_=load_data();p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(OUT.glob('fold*/predictions.csv.gz'))],ignore_index=True)
    assert len(p)==2*len(meta) and not p.duplicated(['lag_ms','window_id']).any()
    rows=[]
    for (lag,person),g in p.groupby(['lag_ms','subject_id']):
        r=dict(lag_ms=lag,subject_id=person,windows=len(g))
        for n in NAMES:r[n]=np.abs(g[n]-g.knee).mean()
        for name in ['emg','imu']:r[name+'_phase_error']=np.abs(np.mod(g['estimated_'+name+'_phase']-g.phase+.5,1)-.5).mean()
        r['reference_gain']=r['reference']-r['reference_emg'];r['emg_phase_gain']=r['emg_phase']-r['emg_phase_emg']
        r['primary_contrast']=r['emg_phase_gain']-r['reference_gain']
        r['imu_phase_gain']=r['imu_phase']-r['imu_phase_emg'];r['full_imu_gain']=r['imu']-r['imu_emg']
        r['imu_compression_contrast']=r['imu_phase_gain']-r['full_imu_gain'];rows.append(r)
    metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'participant_metrics.csv',index=False)
    metrics.groupby('lag_ms').mean(numeric_only=True).to_csv(OUT/'summary.csv')
    rows=[]
    for lag,g in metrics.groupby('lag_ms'):
        for contrast in ['reference_gain','emg_phase_gain','primary_contrast','imu_phase_gain','full_imu_gain','imu_compression_contrast']:
            v=g[contrast].to_numpy();draws=np.random.default_rng(42).integers(len(v),size=(10000,len(v)))
            lo,hi=np.percentile(v[draws].mean(axis=1),[2.5,97.5]);rows.append(dict(lag_ms=lag,contrast=contrast,mean=v.mean(),lower=lo,upper=hi,participants=len(v)))
    pd.DataFrame(rows).to_csv(OUT/'contrasts.csv',index=False);p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(participants=int(meta.subject_id.nunique()),windows=len(meta),folds=5,fits=1100,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2))
    print(pd.DataFrame(rows).to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3);args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),PLAN,ROOT/'prepare_bliss_validation.py',ROOT/'prepare_bliss_pilot.py',ROOT/'run_phase_robustness.py',ROOT/'run_external_past_phase.py',DATA/'features.npz',DATA/'windows.csv.gz',DATA/'input_signature.json']
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths};file=OUT/'input_signature.json'
    if file.exists():assert json.loads(file.read_text())==sig,'Input signature changed'
    else:file.write_text(json.dumps(sig,indent=2))
    m,*_=load_data();ids=np.sort(m.subject_id.unique())
    specs=[dict(fold=k,test_subjects=sorted(part.tolist())) for k,part in enumerate(np.array_split(np.random.default_rng(214).permutation(ids),5))]
    (OUT/'outer_folds.json').write_text(json.dumps(specs,indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_fold,s) for s in specs]
        for j in as_completed(jobs):r=j.result();print(f"Fold {r['fold']} complete ({r['seconds']:.1f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
