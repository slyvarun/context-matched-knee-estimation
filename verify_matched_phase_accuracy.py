"""Full checkpoint replay and independent matched-phase aggregation."""
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_matched_phase_accuracy import OUT,ROOT,DATA,PAST,load_matched,phases,phase_features,digest

def main():
    for path,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/path)==h
    meta,x,y,c=load_matched()
    p=pd.read_csv(OUT/'predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id].reset_index()
    assert len(p)==16590 and not p.window_id.duplicated().any()
    np.testing.assert_array_equal(y,p.true_knee)
    replayed=0;maxdiff=0.;metrics=[]
    with threadpool_limits(limits=2):
        for subject in sorted(meta.subject_id.unique()):
            folder=OUT/f'fold_{subject}';stamp=json.loads((folder/'complete.json').read_text())
            for filename,h in stamp['hashes'].items():assert digest(folder/filename)==h
            arms,train,test=phases(meta,subject)
            assert not set(meta.subject_id.iloc[train])&set(meta.subject_id.iloc[test])
            manifest=json.loads((PAST/f'fold_{subject}/phase_partitions.json').read_text())
            for entry in manifest:
                assert not set(entry['fit_subjects'])&set(entry['hold_subjects'])
                assert subject not in entry['fit_subjects']+entry['hold_subjects']
            models=joblib.load(folder/'models.joblib');assert len(models)==24
            arrays={'condition':c[test],'sensors':np.column_stack([c[test],x[test]])}
            for arm,phase in arms.items():
                np.testing.assert_array_equal(phase[test],p.loc[test,arm+'_phase'])
                for sensors in [False,True]:
                    name=arm+('_augmented' if sensors else '_context')
                    arrays[name]=phase_features(c[test],x[test],phase[test],sensors)
                g=p.iloc[test];distance=np.mod(phase[test]-meta.phase.to_numpy()[test]+.5,1)-.5
                a=np.abs(g[arm+'_context']-g.true_knee).mean();b=np.abs(g[arm+'_augmented']-g.true_knee).mean()
                metrics.append(dict(subject_id=subject,arm=arm.split('_seed')[0],seed=int(arm.split('seed')[1]) if 'seed' in arm else -1,
                    context_mae=a,augmented_mae=b,gain=a-b,phase_mae_cycles=np.abs(distance).mean(),
                    condition_mae=np.abs(g.condition-g.true_knee).mean(),sensors_mae=np.abs(g.sensors-g.true_knee).mean()))
            for name,z in arrays.items():
                delta=np.max(np.abs(models[name].predict(z)-p.loc[test,name]));assert delta<1e-10
                maxdiff=max(maxdiff,float(delta));replayed+=1
    metrics=pd.DataFrame(metrics);keys=['subject_id','arm','seed']
    expected=pd.read_csv(OUT/'participant_seed_metrics.csv').set_index(keys).sort_index()
    np.testing.assert_allclose(metrics.set_index(keys).sort_index(),expected,atol=1e-12,rtol=0)
    means=metrics.groupby(['subject_id','arm']).mean(numeric_only=True).drop(columns='seed')
    actual=pd.read_csv(OUT/'participant_metrics.csv').set_index(['subject_id','arm']).sort_index()
    np.testing.assert_allclose(means.sort_index(),actual,atol=1e-12,rtol=0)
    pivot=means.gain.unstack('arm');contrasts={name:pivot[name] for name in pivot}
    for name in pivot:
        if name!='reference':contrasts[name+'_minus_reference']=pivot[name]-pivot.reference
    weak=means.xs('reference',level='arm');contrasts['weak_sensor_gain']=weak.condition_mae-weak.sensors_mae
    draws=np.random.default_rng(42).integers(49,size=(10000,49));rows=[]
    for name,v in contrasts.items():
        a=v.to_numpy();lo,hi=np.percentile(a[draws].mean(axis=1),[2.5,97.5])
        rows.append(dict(contrast=name,mean=a.mean(),lower=lo,upper=hi,participants=len(a)))
    expected=pd.read_csv(OUT/'contrasts.csv').set_index('contrast').sort_index()
    np.testing.assert_allclose(pd.DataFrame(rows).set_index('contrast').sort_index(),expected,atol=1e-12,rtol=0)
    summary=pd.read_csv(OUT/'summary.csv').set_index('arm').sort_index()
    np.testing.assert_allclose(means.groupby('arm').mean().sort_index(),summary,atol=1e-12,rtol=0)
    result=dict(status='passed',participants=49,windows=16590,models_replayed=replayed,
        max_replay_difference=maxdiff,contrasts_verified=len(rows),participant_seed_rows=len(metrics),
        caveat='Conditional fixed-prediction intervals; simulated jitter is not equivalent to learned phase errors.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
