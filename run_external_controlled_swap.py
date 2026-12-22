"""Secondary frozen-model external swap diagnostic; audit before fitting."""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_external_nested import DATA, OUT as PRIMARY, ROOT, load, estimator

OUT = DATA/'controlled_swap_20261211'
PLAN = ROOT/'docs/bilateral_journal/EXTERNAL_SWAP_PLAN_20261211.txt'
SEEDS = (42,43,44)

def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def circular(a,b):
    d=np.abs(a-b)
    return np.minimum(d,1-d)

def matching(meta, seed):
    """Uses metadata only, never targets or model predictions."""
    rng=np.random.default_rng(seed); rows=[]
    for _,g in meta.groupby(['subject_id','condition_id'],sort=True):
        keys=sorted(g.trial_key.unique())
        if len(keys)<2: continue
        order=rng.permutation(keys)
        for key,donor in zip(order,np.roll(order,-1)):
            r=g[g.trial_key.eq(key)]; d=g[g.trial_key.eq(donor)]
            td=np.abs(r.position.to_numpy()[:,None]-d.position.to_numpy())
            pdist=circular(r.phase.to_numpy()[:,None],d.phase.to_numpy())
            ti=td.argmin(axis=1); pi=pdist.argmin(axis=1); ar=np.arange(len(r))
            rows.append(pd.DataFrame(dict(row=r.index,subject_id=r.subject_id,
                condition_id=r.condition_id,trial_key=key,donor_trial=donor,
                seed=seed,time_row=d.index.to_numpy()[ti],phase_row=d.index.to_numpy()[pi],
                time_position_distance=td[ar,ti],phase_position_distance=td[ar,pi],
                time_phase_distance=pdist[ar,ti],phase_phase_distance=pdist[ar,pi])))
    return pd.concat(rows,ignore_index=True).sort_values('row').reset_index(drop=True)

def inputs():
    meta,x,y=load()
    ledger=pd.read_csv(DATA/'trial_audit.csv').set_index('file')
    lengths=meta.trial_key.map(lambda k:ledger.loc[k+'.c3d','point_frames']).to_numpy()
    meta['position']=meta.frame.to_numpy()/(lengths-1)
    assert np.isfinite(meta.position).all() and meta.position.between(0,1).all()
    return meta,x,y

def signature():
    paths=[Path(__file__),PLAN,ROOT/'run_external_nested.py',DATA/'windows.csv.gz',
           DATA/'features.npz',DATA/'trial_audit.csv',DATA/'outer_folds.json',PRIMARY/'run_signature.json']
    for fold in sorted(PRIMARY.glob('fold_*')):
        paths.extend(fold/n for n in ['selected.json','predictions.csv.gz','complete.json'])
    return {p.relative_to(ROOT).as_posix():digest(p) for p in paths}

def audit():
    OUT.mkdir(exist_ok=True)
    sig=signature(); p=OUT/'input_signature.json'
    if p.exists(): assert json.loads(p.read_text())==sig, 'Frozen inputs changed'
    else: p.write_text(json.dumps(sig,indent=2))
    meta,_,_=inputs(); allmaps=[]
    for seed in SEEDS:
        m=matching(meta,seed)
        assert np.array_equal(m.row,matching(meta,seed).row)
        assert not (m.trial_key==m.donor_trial).any()
        for name in ['time_row','phase_row']:
            donor=meta.iloc[m[name]].reset_index(drop=True)
            assert np.array_equal(donor.trial_key,m.donor_trial)
            assert np.array_equal(donor.subject_id,m.subject_id)
            assert np.array_equal(donor.condition_id,m.condition_id)
        m['window_id']=meta.window_id.to_numpy()[m.row]
        m['time_window_id']=meta.window_id.to_numpy()[m.time_row]
        m['phase_window_id']=meta.window_id.to_numpy()[m.phase_row]
        m['identical_window']=m.time_row.eq(m.phase_row)
        m['phase_distance_reduction']=m.time_phase_distance-m.phase_phase_distance
        assert m.phase_distance_reduction.min()>-1e-12
        allmaps.append(m)
    mappings=pd.concat(allmaps,ignore_index=True)
    mappings.to_csv(OUT/'matching.csv.gz',index=False)
    columns=['identical_window','time_position_distance','phase_position_distance',
             'time_phase_distance','phase_phase_distance','phase_distance_reduction']
    summary=mappings.groupby(['seed','subject_id'])[columns].mean()
    summary.to_csv(OUT/'matching_participant_summary.csv')
    correlations=[]
    for key,g in meta.groupby('trial_key'):
        correlations.append(dict(trial_key=key,correlation=g.position.corr(g.phase)))
    pd.DataFrame(correlations).to_csv(OUT/'phase_position_correlations.csv',index=False)
    eligible=set(allmaps[0].row)
    assert all(set(m.row)==eligible for m in allmaps)
    meta.loc[~meta.index.isin(eligible)].to_csv(OUT/'excluded_recipients.csv',index=False)
    result=dict(timestamp=now(),subjects=int(mappings.subject_id.nunique()),
        original_windows=len(meta),eligible_windows=len(eligible),excluded_windows=len(meta)-len(eligible),
        seeds=list(SEEDS),participant_seed_means=summary.mean().to_dict(),
        identical_windows_all=bool(mappings.identical_window.all()),
        interpretation='Source-cropped recordings; phase and position are affine within each trial. Cross-trial matching separation is reported, not assumed.')
    (OUT/'matching_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

def fold(subject):
    start=time.monotonic(); dest=OUT/f'fold_{subject}'; dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        stamp=json.loads((dest/'complete.json').read_text())
        assert stamp['prediction_sha256']==digest(dest/'predictions.csv.gz')
        return stamp
    meta,x,y=inputs(); train=np.flatnonzero(meta.subject_id.ne(subject)); test=np.flatnonzero(meta.subject_id.eq(subject))
    spec=next(s for s in json.loads((DATA/'outer_folds.json').read_text()) if s['test_subject']==subject)
    assert set(meta.subject_id.iloc[train])==set(spec['train_subjects'])
    selected=json.loads((PRIMARY/f'fold_{subject}/selected.json').read_text())['condition_phase_emg'].copy()
    selected.pop('candidate')
    saved=pd.read_csv(PRIMARY/f'fold_{subject}/predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[test]]
    mappings=pd.read_csv(OUT/'matching.csv.gz',float_precision='round_trip')
    mappings=mappings[mappings.subject_id.eq(subject)].copy()
    result=mappings[['seed','row','window_id','subject_id','trial_key','donor_trial','time_window_id','phase_window_id']].copy()
    features=x['condition_phase_emg']; maxdiff=0.
    with threadpool_limits(limits=2):
        for j,joint in enumerate(['knee','ankle']):
            model=estimator(selected).fit(features[train],y[train,j])
            aligned=model.predict(features[test])
            diff=float(np.max(np.abs(aligned-saved[f'condition_phase_emg_{joint}'].to_numpy())))
            assert diff<1e-6,(subject,joint,diff)
            maxdiff=max(maxdiff,diff)
            r=mappings.row.to_numpy(); result[f'true_{joint}']=y[r,j]
            result[f'aligned_{joint}']=model.predict(features[r])
            for strategy in ['time','phase']:
                swapped=features[r].copy()
                swapped[:,7:]=features[mappings[f'{strategy}_row'].to_numpy(),7:]
                assert np.array_equal(swapped[:,:7],features[r,:7])
                result[f'{strategy}_{joint}']=model.predict(swapped)
    result.to_csv(dest/'predictions.csv.gz',index=False)
    stamp=dict(subject=subject,seconds=time.monotonic()-start,max_aligned_difference=maxdiff,
               prediction_sha256=digest(dest/'predictions.csv.gz'))
    (dest/'complete.json').write_text(json.dumps(stamp,indent=2))
    return stamp

def summarize():
    tables=[pd.read_csv(p,float_precision='round_trip') for p in sorted(OUT.glob('fold_*/predictions.csv.gz'))]
    allrows=pd.concat(tables,ignore_index=True)
    assert not allrows.duplicated(['seed','window_id']).any()
    metrics=[]
    for (seed,subject),g in allrows.groupby(['seed','subject_id']):
        for joint in ['knee','ankle']:
            row=dict(seed=seed,subject_id=subject,joint=joint)
            for mode in ['aligned','time','phase']:
                row[mode]=float(np.abs(g[f'{mode}_{joint}']-g[f'true_{joint}']).mean())
            row['time_penalty']=row['time']-row['aligned']
            row['phase_penalty']=row['phase']-row['aligned']
            row['D']=row['time']-row['phase']; metrics.append(row)
    metrics=pd.DataFrame(metrics); metrics.to_csv(OUT/'participant_seed_metrics.csv',index=False)
    mean=metrics.groupby(['subject_id','joint']).mean(numeric_only=True).drop(columns='seed').reset_index()
    mean.to_csv(OUT/'participant_metrics.csv',index=False)
    contrasts=[]
    for label,df in [('seed_average',mean)]+[(str(seed),metrics[metrics.seed.eq(seed)]) for seed in SEEDS]:
        for joint,g in df.groupby('joint'):
            draws=np.random.default_rng(42).integers(len(g),size=(10000,len(g)))
            for name in ['time_penalty','phase_penalty','D']:
                values=g[name].to_numpy(); lo,hi=np.percentile(values[draws].mean(axis=1),[2.5,97.5])
                contrasts.append(dict(analysis=label,joint=joint,contrast=name,mean=values.mean(),lower=lo,upper=hi,participants=len(g)))
    pd.DataFrame(contrasts).to_csv(OUT/'contrasts.csv',index=False)
    allrows.to_csv(OUT/'predictions.csv.gz',index=False)
    done=dict(completed=now(),subjects=int(mean.subject_id.nunique()),rows=len(allrows),
        max_aligned_difference=max(json.loads(p.read_text())['max_aligned_difference'] for p in OUT.glob('fold_*/complete.json')))
    (OUT/'run_complete.json').write_text(json.dumps(done,indent=2))
    print(pd.DataFrame(contrasts).query("analysis == 'seed_average'").to_string(index=False),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--audit',action='store_true');parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    if args.audit: audit();return
    assert json.loads((OUT/'input_signature.json').read_text())==signature()
    assert (OUT/'matching_audit.json').exists(), 'Run and inspect matching audit first'
    subjects=json.loads((OUT/'matching_audit.json').read_text())['subjects']
    ids=sorted(pd.read_csv(OUT/'matching_participant_summary.csv').subject_id.unique().tolist())
    assert len(ids)==subjects
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(fold,s) for s in ids]
        for i,f in enumerate(as_completed(futures),1):
            result=f.result();print(f"Completed {i}/{subjects}: {result}",flush=True)
    summarize()

if __name__=='__main__': main()
