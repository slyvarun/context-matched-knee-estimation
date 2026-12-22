"""Replay every saved phase/final model and independently recompute endpoints."""
import json,joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_bliss_validation import ROOT,OUT,load_data,designs,NAMES,GRID,digest
from run_external_past_phase import unit_phase

def main():
    for p,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/p)==h
    m,x,y,c,ref=load_data();models_checked=0;maximum=0.;all_predictions=[]
    with threadpool_limits(limits=2):
        for folder in sorted(OUT.glob('fold*')):
            stamp=json.loads((folder/'complete.json').read_text())
            for n,h in stamp['hashes'].items():assert digest(folder/n)==h
            test=np.flatnonzero(m.subject_id.isin(stamp['test_subjects']));train=np.flatnonzero(~m.subject_id.isin(stamp['test_subjects']))
            models=joblib.load(folder/'models.joblib');cache=np.load(folder/'phase_cache.npz');manifest=json.loads((folder/'phase_manifest.json').read_text())
            assert len(models['phase'])==80 and len(models['angle'])==20
            for entry in manifest:
                fit=np.array(entry['fit_rows']);hold=np.array(entry['predict_rows']);excluded=np.array(entry['excluded_rows'])
                assert not set(m.subject_id.iloc[fit])&set(m.subject_id.iloc[hold])
                assert not set(m.subject_id.iloc[fit])&set(m.subject_id.iloc[excluded])
                assert not set(m.subject_id.iloc[fit])&set(stamp['test_subjects'])
                design=np.column_stack([c,x[entry['source']]])
                pred=np.column_stack([models['phase'][entry['tag']+f'_{j}'].predict(design[hold]) for j in range(2)])
                np.testing.assert_allclose(unit_phase(pred),cache[entry['cache_key']][hold],atol=1e-12,rtol=0);models_checked+=2
            p=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip');selected=json.loads((folder/'selected.json').read_text());search=pd.read_csv(folder/'search.csv')
            for name in NAMES:
                values=[]
                for k in range(4):
                    values.append(pd.Series(np.abs(cache[name+'_inner_predictions'][k,train]-y[train])).groupby(m.subject_id.iloc[train].to_numpy()).mean().mean())
                    np.testing.assert_allclose(values[-1],search[search.input.eq(name)&search.candidate.eq(k)].inner_mae.item(),atol=1e-12,rtol=0)
                assert selected[name]['candidate']==int(np.argmin(values))
                for key,val in GRID[selected[name]['candidate']].items():assert selected[name][key]==val
            for lag,suffix in [(0,''),(40,'_lag40')]:
                q=p[p.lag_ms.eq(lag)].set_index('window_id').loc[m.window_id.iloc[test]].reset_index()
                np.testing.assert_array_equal(q.knee,y[test]);np.testing.assert_array_equal(q.subject_id,m.subject_id.iloc[test])
                ep,ip=cache[f'outer{lag}emg'],cache[f'outer{lag}imu'];arrays=designs(c,x['emg'+suffix],x['imu'+suffix],ref,ep,ip)
                for name in NAMES:
                    prediction=models['angle'][f'{lag}_{name}'].predict(arrays[name][test]);difference=float(np.max(np.abs(prediction-q[name])))
                    assert difference<1e-10;maximum=max(maximum,difference);models_checked+=1
                for name,phase in [('emg',ep),('imu',ip)]:
                    estimate=np.mod(np.arctan2(phase[test,0],phase[test,1])/(2*np.pi),1)
                    np.testing.assert_array_equal(estimate,q['estimated_'+name+'_phase'])
                all_predictions.append(q)
            for name in ['constant','reference']:
                a=p[p.lag_ms.eq(0)].set_index('window_id')[name];b=p[p.lag_ms.eq(40)].set_index('window_id')[name]
                np.testing.assert_array_equal(a.sort_index(),b.sort_index())
    p=pd.concat(all_predictions);assert len(p)==2*len(m) and not p.duplicated(['lag_ms','window_id']).any()
    rows=[]
    for (lag,person),g in p.groupby(['lag_ms','subject_id']):
        r=dict(lag_ms=lag,subject_id=person,windows=len(g))
        for name in NAMES:r[name]=float(np.mean(np.abs(g.knee-g[name])))
        for name in ['emg','imu']:r[name+'_phase_error']=np.abs(np.mod(g['estimated_'+name+'_phase']-g.phase+.5,1)-.5).mean()
        r['reference_gain']=r['reference']-r['reference_emg'];r['emg_phase_gain']=r['emg_phase']-r['emg_phase_emg'];r['primary_contrast']=r['emg_phase_gain']-r['reference_gain']
        r['imu_phase_gain']=r['imu_phase']-r['imu_phase_emg'];r['full_imu_gain']=r['imu']-r['imu_emg'];r['imu_compression_contrast']=r['imu_phase_gain']-r['full_imu_gain'];rows.append(r)
    metric=pd.DataFrame(rows).set_index(['lag_ms','subject_id']).sort_index()
    saved=pd.read_csv(OUT/'participant_metrics.csv').set_index(['lag_ms','subject_id']).sort_index();np.testing.assert_allclose(metric,saved,atol=1e-12,rtol=0)
    contrasts=pd.read_csv(OUT/'contrasts.csv').set_index(['lag_ms','contrast'])
    for (lag,name),row in contrasts.iterrows():
        a=metric.loc[lag,name].to_numpy();draws=np.random.default_rng(42).integers(len(a),size=(10000,len(a)))
        lower,upper=np.percentile(a[draws].mean(axis=1),[2.5,97.5]);np.testing.assert_allclose([a.mean(),lower,upper],row[['mean','lower','upper']],atol=1e-12,rtol=0)
    result=dict(status='passed',models_replayed=models_checked,max_prediction_difference=maximum,participants=int(m.subject_id.nunique()),windows=len(m),contrasts_verified=len(contrasts),scope='All saved phase and final angle models replayed. Inner candidate scores recomputed from cached predictions; candidate models not independently refitted. Source acquisition synchronization not verified.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
