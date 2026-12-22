"""Independent checks of follow-up cohort, prediction keys and paired estimates."""
import json,argparse
import numpy as np
import pandas as pd
import joblib
from prepare_bliss_event_free import ROOT,OUT as DATA,digest

def extraction():
    m=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip');x=dict(np.load(DATA/'features.npz'))
    old=ROOT/'data/rebuilt/bliss_validation_20261214/evaluation'
    o=pd.read_csv(old/'windows.csv.gz',float_precision='round_trip');z=dict(np.load(old/'features.npz'))
    np.testing.assert_array_equal(m.window_id,x['window_id']);assert not m.window_id.duplicated().any()
    assert set(o.window_id)<=set(m.window_id),'Lost old eligible observations'
    loc=pd.Index(m.window_id).get_indexer(o.window_id)
    np.testing.assert_array_equal(m.knee.to_numpy()[loc],o.knee)
    for k,v in z.items():np.testing.assert_allclose(x[k][loc],v,rtol=0,atol=1e-10)
    result=dict(old_windows=len(o),new_windows=len(m),added_windows=len(m)-len(o),old_trials=int(o.trial_key.nunique()),new_trials=int(m.trial_key.nunique()),participants=int(m.subject_id.nunique()),old_features_preserved=True)
    (DATA/'extraction_verification.json').write_text(json.dumps(result,indent=2));print(result,flush=True)

def fitted():
    report={}
    speed=ROOT/'data/rebuilt/external_gait/review_speed_free_20261220'
    if (speed/'run_complete.json').exists():
        original=ROOT/'data/rebuilt/external_gait/phase_robustness_20261212'
        assert json.loads((speed/'outer_folds.json').read_text())==json.loads((original/'outer_folds.json').read_text())
        p=pd.read_csv(speed/'predictions.csv.gz',float_precision='round_trip');rows=[]
        for (seed,subject),g in p.groupby(['repeat','subject_id']):
            e={k:np.abs(g[k]-g.true_knee).mean() for k in ['reference','reference_sensors','estimated','estimated_sensors']}
            rows.append(dict(seed=seed,subject=subject,contrast=e['estimated']-e['estimated_sensors']-e['reference']+e['reference_sensors']))
        v=pd.DataFrame(rows).groupby('subject').contrast.mean().to_numpy();draw=np.random.default_rng(42).integers(49,size=(10000,49));ci=np.percentile(v[draw].mean(axis=1),[2.5,97.5])
        saved=pd.read_csv(speed/'contrasts.csv');r=saved[(saved.analysis=='repeat_average')&(saved.contrast=='contrast')].iloc[0]
        np.testing.assert_allclose([v.mean(),*ci],[r['mean'],r.lower,r.upper],atol=1e-12)
        # One constant plus two phase coordinates; no five-column condition encoding.
        for folder in speed.glob('repeat*_fold*'):
            models=joblib.load(folder/'models.joblib')
            assert all(model.n_features_in_==25 for model in models['phase'].values())
            for arm,model in models['angle'].items():assert model.n_features_in_==(27 if arm.endswith('_sensors') else 3)
        report['speed_condition_removed_from_all_saved_models']=True
        report['speed_free_recomputed']=dict(mean=float(v.mean()),lower=float(ci[0]),upper=float(ci[1]))
        old=pd.read_csv(original/'participant_metrics.csv').set_index('subject_id')
        new=pd.read_csv(speed/'participant_metrics.csv').set_index('subject_id')
        delta=(new.contrast-old.contrast).to_numpy();ci=np.percentile(delta[draw].mean(axis=1),[2.5,97.5])
        report['speed_free_minus_supplied_condition']=dict(mean=float(delta.mean()),lower=float(ci[0]),upper=float(ci[1]))
    out=DATA/'nested'
    if (out/'run_complete.json').exists():
        m=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip');x=dict(np.load(DATA/'features.npz'));rows=[]
        for folder in out.glob('*_*'):
            if not folder.is_dir():continue
            s=json.loads((folder/'splits.json').read_text());test=set(s['outer']['test_subjects'])
            for inner in s['inner']:
                assert not test&set(inner['fit_subjects']) and not test&set(inner['valid_subjects'])
                assert not set(inner['fit_subjects'])&set(inner['valid_subjects'])
            p=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip');models=joblib.load(folder/'models.joblib')
            for lag,g in p.groupby('lag_ms'):
                loc=pd.Index(m.window_id).get_indexer(g.window_id);assert (loc>=0).all()
                np.testing.assert_array_equal(g.knee,m.knee.iloc[loc]);suffix='' if lag==0 else '_lag40'
                arrays=dict(emg=x['emg'+suffix][loc],imu=x['imu'+suffix][loc]);arrays['imu_emg']=np.column_stack([arrays['imu'],arrays['emg']])
                for arm,a in arrays.items():np.testing.assert_allclose(models[f'{lag}_{arm}'].predict(a),g[arm],rtol=0,atol=1e-10)
                for subject,h in g.groupby('subject_id'):
                    rows.append(dict(family=s['outer']['family'],lag_ms=lag,seed=s['outer']['seed'],subject=subject,gain=np.abs(h.imu-h.knee).mean()-np.abs(h.imu_emg-h.knee).mean()))
        saved=pd.read_csv(out/'contrasts.csv');summary=[]
        for (family,lag),g in pd.DataFrame(rows).groupby(['family','lag_ms']):
            v=g.groupby('subject').gain.mean().to_numpy();draw=np.random.default_rng(42).integers(len(v),size=(10000,len(v)));ci=np.percentile(v[draw].mean(axis=1),[2.5,97.5]);r=saved[(saved.family==family)&(saved.lag_ms==lag)].iloc[0]
            np.testing.assert_allclose([v.mean(),*ci],[r.imu_gain,r.lower,r.upper],atol=1e-12)
            summary.append(dict(family=family,lag_ms=int(lag),mean=float(v.mean()),lower=float(ci[0]),upper=float(ci[1])))
        report['bliss_replayed_and_recomputed']=summary
    (ROOT/'docs/tnsre_submission/REVIEWER_EXPERIMENT_VERIFICATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--extraction-only',action='store_true');a=p.parse_args()
    extraction()
    if not a.extraction_only:fitted()
