"""Recalculate all new swap contrasts and verify saved keys independently."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data/rebuilt/external_gait'
OUT=DATA/'controlled_swap_20261211'

def main():
    for path,digest in json.loads((OUT/'input_signature.json').read_text()).items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest
    m=pd.read_csv(OUT/'matching.csv.gz',float_precision='round_trip')
    p=pd.read_csv(OUT/'predictions.csv.gz',float_precision='round_trip')
    assert set(p.subject_id)==set(pd.read_csv(DATA/'nested_h1/participant_metrics.csv').subject_id)
    assert len(p)==len(m) and not p.duplicated(['seed','window_id']).any()
    joined=p.merge(m,on=['seed','window_id'],validate='one_to_one',suffixes=('_p','_m'))
    for col in ['subject_id','trial_key','donor_trial','time_window_id','phase_window_id']:
        assert (joined[col+'_p']==joined[col+'_m']).all()
    prior=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in sorted((DATA/'nested_h1').glob('fold_*/predictions.csv.gz'))])
    q=p.merge(prior,on='window_id',validate='many_to_one',suffixes=('_swap','_old'))
    maxdiff=0.; values=[]
    for joint in ['knee','ankle']:
        np.testing.assert_array_equal(q[f'true_{joint}_swap'],q[f'true_{joint}_old'])
        delta=np.abs(q[f'aligned_{joint}']-q[f'condition_phase_emg_{joint}'])
        assert delta.max()<1e-6;maxdiff=max(maxdiff,float(delta.max()))
        errors=p[['seed','subject_id']].copy()
        for name in ['aligned','time','phase']:
            errors[name]=np.abs(p[f'{name}_{joint}']-p[f'true_{joint}'])
        errors=errors.groupby(['seed','subject_id']).mean().reset_index()
        mean=errors.groupby('subject_id')[['aligned','time','phase']].mean().reset_index()
        for label,frame in [('seed_average',mean)]+[(str(s),errors[errors.seed.eq(s)]) for s in [42,43,44]]:
            for name,a,b in [('time_penalty','time','aligned'),('phase_penalty','phase','aligned'),('D','time','phase')]:
                d=(frame[a]-frame[b]).to_numpy()
                rng=np.random.default_rng(42);draws=rng.integers(len(d),size=(10000,len(d)))
                lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
                values.append(dict(analysis=label,joint=joint,contrast=name,mean=d.mean(),lower=lo,upper=hi))
    recomputed=pd.DataFrame(values).set_index(['analysis','joint','contrast']).sort_index()
    saved=pd.read_csv(OUT/'contrasts.csv').set_index(['analysis','joint','contrast']).sort_index()
    np.testing.assert_allclose(recomputed[['mean','lower','upper']],saved[['mean','lower','upper']],atol=1e-12,rtol=0)
    for f in OUT.glob('fold_*/complete.json'):
        c=json.loads(f.read_text());assert hashlib.sha256((f.parent/'predictions.csv.gz').read_bytes()).hexdigest()==c['prediction_sha256']
    result=dict(status='passed',participants=p.subject_id.nunique(),windows_per_seed=p.window_id.nunique(),
        rows=len(p),contrasts_verified=len(saved),max_aligned_difference=maxdiff,
        limitation='Conditional fixed-prediction intervals; source processing and retrospective phase remain.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
