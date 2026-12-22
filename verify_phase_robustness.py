"""Audit nested exclusions, replay all540 saved models and recalculate results."""
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_phase_robustness import OUT,ROOT,load_matched,designs,unit_phase,digest,NAMES,GRID,SEEDS

def main():
    for p,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/p)==h
    meta,x,y,c=load_matched();features=np.column_stack([c,x]);ref=np.column_stack([np.sin(2*np.pi*meta.phase),np.cos(2*np.pi*meta.phase)])
    checks=0;maxdiff=0.;tables=[]
    with threadpool_limits(limits=2):
        for folder in sorted(OUT.glob('repeat*_fold*')):
            stamp=json.loads((folder/'complete.json').read_text())
            for name,h in stamp['hashes'].items():assert digest(folder/name)==h
            test=np.flatnonzero(meta.subject_id.isin(stamp['test_subjects']));train=np.flatnonzero(~meta.subject_id.isin(stamp['test_subjects']))
            models=joblib.load(folder/'models.joblib');cache=np.load(folder/'phase_cache.npz')
            manifest=json.loads((folder/'phase_manifest.json').read_text())
            assert len(models['phase'])==32 and len(models['angle'])==4
            for entry in manifest:
                fit=np.array(entry['fit_rows']);hold=np.array(entry['predict_rows']);excluded=np.array(entry['excluded_rows'])
                assert not set(meta.subject_id.iloc[fit])&set(meta.subject_id.iloc[hold])
                assert not set(meta.subject_id.iloc[fit])&set(meta.subject_id.iloc[excluded])
                assert not set(meta.subject_id.iloc[fit])&set(stamp['test_subjects'])
                tag=entry['tag'];pred=np.column_stack([models['phase'][tag+f'_{j}'].predict(features[hold]) for j in range(2)])
                expected=cache[tag.split('_')[0]][hold]
                np.testing.assert_allclose(unit_phase(pred),expected,atol=1e-12,rtol=0);checks+=2
            p=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[test]].reset_index()
            np.testing.assert_array_equal(p.true_knee,y[test]);selected=json.loads((folder/'selected.json').read_text())
            search=pd.read_csv(folder/'search.csv');arrays=designs(c,x,ref,cache['outer'])
            for name in NAMES:
                values=[]
                for k in range(4):
                    pred=cache[name+'_inner_predictions'][k,train];assert np.isfinite(pred).all()
                    value=pd.Series(np.abs(pred-y[train])).groupby(meta.subject_id.iloc[train].to_numpy()).mean().mean();values.append(value)
                    saved=search[search.input.eq(name)&search.candidate.eq(k)].inner_mae.item()
                    np.testing.assert_allclose(value,saved,atol=1e-12,rtol=0)
                assert selected[name]['candidate']==int(np.argmin(values))
                for key,value in GRID[selected[name]['candidate']].items():assert selected[name][key]==value
                pred=models['angle'][name].predict(arrays[name][test]);diff=np.max(np.abs(pred-p[name]));assert diff<1e-10
                maxdiff=max(maxdiff,float(diff));checks+=1
            phase=np.mod(np.arctan2(cache['outer'][test,0],cache['outer'][test,1])/(2*np.pi),1)
            np.testing.assert_array_equal(phase,p.estimated_phase);tables.append(p)
    p=pd.concat(tables);assert len(p)==49770 and not p.duplicated(['repeat','window_id']).any()
    rows=[]
    for (repeat,subject),g in p.groupby(['repeat','subject_id']):
        row=dict(repeat=repeat,subject_id=subject)
        for name in NAMES:row[name]=np.abs(g[name]-g.true_knee).mean()
        row['phase_error']=np.abs(np.mod(g.estimated_phase-g.phase+.5,1)-.5).mean()
        row['reference_gain']=row['reference']-row['reference_sensors'];row['estimated_gain']=row['estimated']-row['estimated_sensors'];row['contrast']=row['estimated_gain']-row['reference_gain'];rows.append(row)
    m=pd.DataFrame(rows);keys=['repeat','subject_id']
    saved=pd.read_csv(OUT/'participant_repeat_metrics.csv').set_index(keys).sort_index()
    np.testing.assert_allclose(m.set_index(keys).sort_index(),saved,atol=1e-12,rtol=0)
    mean=m.groupby('subject_id').mean(numeric_only=True).drop(columns='repeat');rows=[]
    for label,g in [('repeat_average',mean)]+[(str(seed),m[m.repeat.eq(seed)].set_index('subject_id')) for seed in SEEDS]:
        draws=np.random.default_rng(42).integers(49,size=(10000,49))
        for name in ['reference_gain','estimated_gain','contrast']:
            a=g[name].to_numpy();lo,hi=np.percentile(a[draws].mean(axis=1),[2.5,97.5]);rows.append(dict(analysis=label,contrast=name,mean=a.mean(),lower=lo,upper=hi))
    saved=pd.read_csv(OUT/'contrasts.csv').set_index(['analysis','contrast']).sort_index()
    np.testing.assert_allclose(pd.DataFrame(rows).set_index(['analysis','contrast']).sort_index(),saved,atol=1e-12,rtol=0)
    result=dict(status='passed',saved_models_replayed=checks,max_angle_difference=maxdiff,nested_phase_exclusions_checked=True,contrasts_verified=12,participants=49,repeats=3)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
