"""Replay all reference-residual checkpoints and recompute held-out endpoints."""
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_reference_residual import OUT,ROOT,MATCHED,load_matched,phase_features,digest

def main():
    for p,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/p)==h
    meta,x,y,c=load_matched();context=phase_features(c,x,meta.phase.to_numpy(),False);aug=phase_features(c,x,meta.phase.to_numpy(),True)
    p=pd.read_csv(OUT/'predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id].reset_index()
    assert len(p)==16590 and not p.window_id.duplicated().any();np.testing.assert_array_equal(y,p.true_knee)
    replayed=0;maxdiff=0.;rows=[]
    with threadpool_limits(limits=2):
        for subject in sorted(meta.subject_id.unique()):
            folder=OUT/f'fold_{subject}';stamp=json.loads((folder/'complete.json').read_text())
            for f,h in stamp['hashes'].items():assert digest(folder/f)==h
            models=joblib.load(folder/'models.joblib');assert len(models)==7
            train=np.flatnonzero(meta.subject_id.ne(subject));test=np.flatnonzero(meta.subject_id.eq(subject))
            manifest=json.loads((folder/'partitions.json').read_text())
            oof=pd.read_csv(folder/'training_residuals.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[train]]
            np.testing.assert_array_equal(oof.true_knee,y[train])
            np.testing.assert_allclose(oof.residual_target,y[train]-oof.baseline_oof,atol=1e-12,rtol=0)
            for entry in manifest:
                assert subject not in entry['fit_subjects']+entry['hold_subjects']
                assert not set(entry['fit_subjects'])&set(entry['hold_subjects'])
                hold=train[np.isin(meta.subject_id.iloc[train],entry['hold_subjects'])]
                expected=oof.loc[meta.window_id.iloc[hold]]
                assert expected.crossfit_fold.eq(entry['fold']).all()
                v=models[f"crossfit_{entry['fold']}"].predict(context[hold])
                np.testing.assert_allclose(v,expected.baseline_oof,atol=1e-12,rtol=0);replayed+=1
            g=models['baseline'].predict(context[test]);np.testing.assert_array_equal(g,p.loc[test,'baseline']);replayed+=1
            prior=pd.read_csv(MATCHED/f'fold_{subject}/predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[test]]
            np.testing.assert_array_equal(g,prior.reference_context)
            np.testing.assert_array_equal(p.loc[test,'direct_augmented'],prior.reference_augmented)
            for name,z in [('context_residual',context),('sensor_residual',aug)]:
                correction=models[name].predict(z[test]);delta=np.max(np.abs(correction-p.loc[test,name+'_correction']))
                assert delta<1e-12;maxdiff=max(maxdiff,float(delta));replayed+=1
                np.testing.assert_allclose(g+correction,p.loc[test,name],atol=1e-12,rtol=0)
            h=p.iloc[test];r=h.true_knee-h.baseline
            for name in ['baseline','direct_augmented','context_residual','sensor_residual']:
                error=h.true_knee-h[name];correction=h[name]-h.baseline
                corr=np.corrcoef(r,correction)[0,1] if np.std(correction)>1e-12 and np.std(r)>1e-12 else np.nan
                rows.append(dict(subject_id=subject,model=name,mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2)),
                    residual_skill=1-np.sum(error**2)/np.sum(r**2),residual_correlation=corr))
    m=pd.DataFrame(rows);keys=['subject_id','model'];saved=pd.read_csv(OUT/'participant_metrics.csv').set_index(keys).sort_index()
    np.testing.assert_allclose(m.set_index(keys).sort_index(),saved,atol=1e-12,rtol=0,equal_nan=True)
    pivot=m.pivot(index='subject_id',columns='model',values='mae');draws=np.random.default_rng(42).integers(49,size=(10000,49));rows=[]
    for a,b in [('context_residual','sensor_residual'),('baseline','sensor_residual'),('direct_augmented','sensor_residual'),('baseline','context_residual')]:
        delta=(pivot[a]-pivot[b]).to_numpy();lo,hi=np.percentile(delta[draws].mean(axis=1),[2.5,97.5])
        rows.append(dict(baseline=a,model=b,gain=delta.mean(),lower=lo,upper=hi))
    saved=pd.read_csv(OUT/'contrasts.csv').set_index(['baseline','model']).sort_index()
    np.testing.assert_allclose(pd.DataFrame(rows).set_index(['baseline','model']).sort_index(),saved,atol=1e-12,rtol=0)
    result=dict(status='passed',models_replayed=replayed,max_correction_difference=maxdiff,participants=49,windows=16590,contrasts=4,
        scope='All cross-fit baseline outputs and final residual predictions verified; statistical residuals are not physiological ground truth.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
