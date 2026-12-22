"""Keyed permutation invariants and independent contrast recalculation."""
import json
import numpy as np
import pandas as pd
from run_external_conditional_comparison import OUT,SWAP,ROOT,DATA,digest

def main():
    for f,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/f)==h
    m=pd.read_csv(OUT/'matching.csv.gz',float_precision='round_trip')
    p=pd.read_csv(OUT/'predictions.csv.gz',float_precision='round_trip')
    keys=['method','seed','window_id'];assert not p.duplicated(keys).any()
    j=p.merge(m,on=keys,validate='one_to_one',suffixes=('_p','_m'));assert len(j)==len(m)==len(p)==16583*3*4
    for c in ['subject_id','original_row','donor_row','donor_window_id']:assert (j[c+'_p']==j[c+'_m']).all()
    meta=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip');meta=meta[meta.phase_eligible].reset_index(drop=True)
    for (method,seed),g in m.groupby(['method','seed']):
        assert sorted(g.original_row)==sorted(g.donor_row)
        r=meta.iloc[g.original_row];d=meta.iloc[g.donor_row]
        np.testing.assert_array_equal(r.subject_id,d.subject_id)
        np.testing.assert_array_equal(r.condition_id,d.condition_id)
        if method!='unconditioned':
            bins=int(method[3:]);np.testing.assert_array_equal(np.floor(np.mod(r.phase,1)*bins),np.floor(np.mod(d.phase,1)*bins))
        np.testing.assert_array_equal(g.self_match,g.original_row.eq(g.donor_row))
        np.testing.assert_array_equal(g.same_trial,r.trial_key.to_numpy()==d.trial_key.to_numpy())
    old=pd.read_csv(SWAP/'predictions.csv.gz',float_precision='round_trip')
    pairs=p.merge(old,on=['seed','window_id'],validate='many_to_one',suffixes=('_new','_old'))
    for joint in ['knee','ankle']:
        for label in ['true','aligned']:np.testing.assert_array_equal(pairs[f'{label}_{joint}_new'],pairs[f'{label}_{joint}_old'])
    rows=[]
    for joint in ['knee','ankle']:
        errors=p[['method','seed','subject_id']].copy()
        errors['penalty']=np.abs(p[f'permuted_{joint}']-p[f'true_{joint}'])-np.abs(p[f'aligned_{joint}']-p[f'true_{joint}'])
        means=errors.groupby(['method','seed','subject_id']).penalty.mean().groupby(['method','subject_id']).mean().unstack('method')
        for strategy in ['time','phase']:
            e=old[['seed','subject_id']].copy()
            e['penalty']=np.abs(old[f'{strategy}_{joint}']-old[f'true_{joint}'])-np.abs(old[f'aligned_{joint}']-old[f'true_{joint}'])
            means[strategy+'_swap']=e.groupby(['seed','subject_id']).penalty.mean().groupby('subject_id').mean()
        means['unconditioned_minus_cpi20']=means.unconditioned-means.cpi20
        means['time_minus_phase']=means.time_swap-means.phase_swap
        means['phase_minus_cpi20']=means.phase_swap-means.cpi20
        draws=np.random.default_rng(42).integers(len(means),size=(10000,len(means)))
        for name in means:
            a=means[name].to_numpy();lo,hi=np.percentile(a[draws].mean(axis=1),[2.5,97.5])
            rows.append(dict(joint=joint,contrast=name,mean=a.mean(),lower=lo,upper=hi))
    check=pd.DataFrame(rows).set_index(['joint','contrast']).sort_index()
    expected=pd.read_csv(OUT/'contrasts.csv').set_index(['joint','contrast']).sort_index()
    np.testing.assert_allclose(check,expected,atol=1e-12,rtol=0)
    for f in OUT.glob('fold_*/complete.json'):assert digest(f.parent/'predictions.csv.gz')==json.loads(f.read_text())['sha256']
    result=dict(status='passed',rows=len(p),participants=int(p.subject_id.nunique()),contrasts=len(check),aligned_difference=0)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
