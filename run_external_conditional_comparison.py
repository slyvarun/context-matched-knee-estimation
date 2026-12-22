"""Phase-stratified whole-block permutations, explicitly approximate CPI."""
import argparse,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_external_controlled_swap import inputs,digest,now,ROOT,DATA,PRIMARY,circular

OUT=DATA/'conditional_comparison_20261211'
SWAP=DATA/'controlled_swap_20261211'
PLAN=ROOT/'docs/bilateral_journal/CONDITIONAL_COMPARISON_PLAN_20261211.txt'
METHODS={'unconditioned':None,'cpi10':10,'cpi20':20,'cpi40':40}

def permutation(meta,seed,bins):
    rng=np.random.default_rng(seed); donor=np.empty(len(meta),dtype=int)
    keys=meta[['subject_id','condition_id']].copy()
    if bins:keys['phase_bin']=np.floor(np.mod(meta.phase,1)*bins).astype(int)
    counts=np.empty(len(meta),dtype=int)
    for idx in keys.groupby(list(keys.columns),sort=True).indices.values():
        donor[idx]=rng.permutation(idx);counts[idx]=len(idx)
        assert set(donor[idx])==set(idx)
    return donor,counts

def prepare():
    OUT.mkdir(exist_ok=True)
    paths=[Path(__file__),PLAN,ROOT/'run_external_controlled_swap.py',ROOT/'run_external_nested.py',
        DATA/'windows.csv.gz',DATA/'features.npz',DATA/'trial_audit.csv',DATA/'outer_folds.json',
        SWAP/'input_signature.json',SWAP/'predictions.csv.gz',SWAP/'matching.csv.gz']
    paths+=list(PRIMARY.glob('fold_*/selected.json'))+list(PRIMARY.glob('fold_*/predictions.csv.gz'))
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths}
    dest=OUT/'input_signature.json'
    if dest.exists():assert json.loads(dest.read_text())==sig
    else:dest.write_text(json.dumps(sig,indent=2))
    meta,_,_=inputs();maps=pd.read_csv(SWAP/'matching.csv.gz');eligible=np.sort(maps.row.unique())
    m=meta.iloc[eligible].reset_index().rename(columns={'index':'original_row'})
    allmaps=[]
    for seed in [42,43,44]:
        for name,bins in METHODS.items():
            d,n=permutation(m,seed,bins)
            assert np.array_equal(m.subject_id,m.subject_id.to_numpy()[d])
            assert np.array_equal(m.condition_id,m.condition_id.to_numpy()[d])
            rows=m[['window_id','subject_id','trial_key','original_row']].copy()
            rows['seed']=seed;rows['method']=name
            rows['donor_row']=m.original_row.to_numpy()[d]
            rows['donor_window_id']=m.window_id.to_numpy()[d]
            rows['self_match']=np.arange(len(m))==d
            rows['same_trial']=m.trial_key.to_numpy()==m.trial_key.to_numpy()[d]
            rows['candidates']=n;rows['singleton']=n==1
            rows['phase_distance']=circular(m.phase.to_numpy(),m.phase.to_numpy()[d])
            rows['position_distance']=np.abs(m.position.to_numpy()-m.position.to_numpy()[d])
            allmaps.append(rows)
    maps=pd.concat(allmaps,ignore_index=True);maps.to_csv(OUT/'matching.csv.gz',index=False)
    summary=maps.groupby(['method','seed','subject_id'])[['self_match','same_trial','candidates','singleton','phase_distance','position_distance']].mean()
    summary.to_csv(OUT/'matching_participant_summary.csv')
    print(summary.groupby('method').mean().to_string(),flush=True)

def fold(subject):
    dest=OUT/f'fold_{subject}';dest.mkdir(exist_ok=True);start=time.monotonic()
    if (dest/'complete.json').exists():
        c=json.loads((dest/'complete.json').read_text());assert c['sha256']==digest(dest/'predictions.csv.gz');return c
    meta,x,y=inputs();train=np.flatnonzero(meta.subject_id.ne(subject));test=np.flatnonzero(meta.subject_id.eq(subject))
    spec=next(s for s in json.loads((DATA/'outer_folds.json').read_text()) if s['test_subject']==subject)
    assert set(meta.subject_id.iloc[train])==set(spec['train_subjects'])
    features=x['condition_phase_emg'];params=json.loads((PRIMARY/f'fold_{subject}/selected.json').read_text())['condition_phase_emg'].copy();params.pop('candidate')
    prior=pd.read_csv(PRIMARY/f'fold_{subject}/predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[test]]
    maps=pd.read_csv(OUT/'matching.csv.gz',float_precision='round_trip');maps=maps[maps.subject_id.eq(subject)]
    result=maps[['method','seed','window_id','subject_id','original_row','donor_row','donor_window_id']].copy()
    r=maps.original_row.to_numpy();d=maps.donor_row.to_numpy();diff=0.
    with threadpool_limits(limits=2):
        for j,joint in enumerate(['knee','ankle']):
            model=estimator(params).fit(features[train],y[train,j])
            delta=np.max(np.abs(model.predict(features[test])-prior[f'condition_phase_emg_{joint}']))
            assert delta<1e-6;diff=max(diff,float(delta))
            result[f'true_{joint}']=y[r,j];result[f'aligned_{joint}']=model.predict(features[r])
            swapped=features[r].copy();swapped[:,7:]=features[d,7:]
            assert np.array_equal(swapped[:,:7],features[r,:7])
            result[f'permuted_{joint}']=model.predict(swapped)
    result.to_csv(dest/'predictions.csv.gz',index=False)
    c=dict(subject=subject,seconds=time.monotonic()-start,max_aligned_difference=diff,sha256=digest(dest/'predictions.csv.gz'))
    (dest/'complete.json').write_text(json.dumps(c,indent=2));return c

from run_external_nested import estimator

def summarize():
    p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted(OUT.glob('fold_*/predictions.csv.gz'))])
    swap=pd.read_csv(SWAP/'predictions.csv.gz',float_precision='round_trip')
    assert not p.duplicated(['method','seed','window_id']).any()
    metrics=[]
    for (method,seed,subject),g in p.groupby(['method','seed','subject_id']):
        for joint in ['knee','ankle']:
            a=np.abs(g[f'true_{joint}']-g[f'aligned_{joint}']).mean()
            e=np.abs(g[f'true_{joint}']-g[f'permuted_{joint}']).mean()
            metrics.append(dict(method=method,seed=seed,subject_id=subject,joint=joint,mae=e,aligned=a,penalty=e-a))
    for (seed,subject),g in swap.groupby(['seed','subject_id']):
        for joint in ['knee','ankle']:
            a=np.abs(g[f'true_{joint}']-g[f'aligned_{joint}']).mean()
            for method in ['time','phase']:
                e=np.abs(g[f'true_{joint}']-g[f'{method}_{joint}']).mean()
                metrics.append(dict(method=method+'_swap',seed=seed,subject_id=subject,joint=joint,mae=e,aligned=a,penalty=e-a))
    metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/'participant_seed_metrics.csv',index=False)
    mean=metrics.groupby(['method','subject_id','joint'])[['mae','aligned','penalty']].mean().reset_index()
    mean.to_csv(OUT/'participant_metrics.csv',index=False);results=[]
    for joint,g in mean.groupby('joint'):
        pivot=g.pivot(index='subject_id',columns='method',values='penalty');draws=np.random.default_rng(42).integers(len(pivot),size=(10000,len(pivot)))
        contrasts={name:pivot[name] for name in pivot.columns}
        contrasts.update(unconditioned_minus_cpi20=pivot.unconditioned-pivot.cpi20,
            time_minus_phase=pivot.time_swap-pivot.phase_swap,phase_minus_cpi20=pivot.phase_swap-pivot.cpi20)
        for name,series in contrasts.items():
            v=series.to_numpy();lo,hi=np.percentile(v[draws].mean(axis=1),[2.5,97.5])
            results.append(dict(joint=joint,contrast=name,mean=v.mean(),lower=lo,upper=hi))
    results=pd.DataFrame(results);results.to_csv(OUT/'contrasts.csv',index=False)
    p.to_csv(OUT/'predictions.csv.gz',index=False)
    (OUT/'run_complete.json').write_text(json.dumps(dict(completed=now(),subjects=int(p.subject_id.nunique()),rows=len(p)),indent=2))
    print(results.to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    if args.prepare:prepare();return
    for path,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/path)==h
    ids=sorted(pd.read_csv(OUT/'matching_participant_summary.csv').subject_id.unique().tolist())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(fold,int(s)) for s in ids]
        for i,j in enumerate(as_completed(jobs),1):print(f'{i}/{len(ids)} {j.result()}',flush=True)
    summarize()

if __name__=='__main__':main()
