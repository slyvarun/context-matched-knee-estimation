"""Full final-model replay, participant errors, contrasts and phase-group audit."""
import json
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from run_external_past_phase import OUT,ROOT,load_all,unit_phase,angle_inputs,NAMES,digest,learner,partitions

def main():
    for p,h in json.loads((OUT/'input_signature.json').read_text()).items():assert digest(ROOT/p)==h
    meta,x,y,c=load_all();features=np.column_stack([c,x]);reference=np.column_stack([np.sin(2*np.pi*meta.phase),np.cos(2*np.pi*meta.phase)])
    p=pd.read_csv(OUT/'predictions.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id].reset_index()
    assert not p.window_id.duplicated().any() and len(p)==len(meta)
    target_roundoff=0.
    for j,joint in enumerate(['knee','ankle']):
        # CSV uses float32 round-trip decimals for original float32 targets.
        np.testing.assert_array_equal(p[f'true_{joint}'].to_numpy(dtype=np.float32),y[:,j])
        target_roundoff=max(target_roundoff,float(np.max(np.abs(p[f'true_{joint}'].to_numpy()-y[:,j].astype(float)))))
    maxdiff=0.;replayed=0;training_errors=[];crossfit_replays=0
    with threadpool_limits(limits=2):
        for i,subject in enumerate(sorted(meta.subject_id.unique())):
            dest=OUT/f'fold_{subject}';stamp=json.loads((dest/'complete.json').read_text())
            for file,h in stamp['hashes'].items():assert digest(dest/file)==h
            test=np.flatnonzero(meta.subject_id.eq(subject));train=np.flatnonzero(meta.subject_id.ne(subject))
            saved=joblib.load(dest/'final_models.joblib')
            vectors=np.column_stack([saved[f'phase_{j}'].predict(features[test]) for j in range(2)])
            vectors=unit_phase(vectors);phase=np.mod(np.arctan2(vectors[:,0],vectors[:,1])/(2*np.pi),1)
            np.testing.assert_allclose(phase,p.estimated_phase.iloc[test],atol=1e-12,rtol=0)
            arrays=angle_inputs(c[test],x[test],vectors)
            for joint in ['knee','ankle']:
                for name in NAMES:
                    pred=saved[f'{name}_{joint}'].predict(arrays[name]);diff=np.max(np.abs(pred-p[f'{name}_{joint}'].iloc[test]))
                    assert diff<1e-10;maxdiff=max(maxdiff,float(diff));replayed+=1
            replayed+=2
            oof=pd.read_csv(dest/'training_phase.csv.gz',float_precision='round_trip').set_index('window_id').loc[meta.window_id.iloc[train]].reset_index()
            assert subject not in set(oof.subject_id)
            manifest=json.loads((dest/'phase_partitions.json').read_text())
            for entry in manifest:
                assert not set(entry['fit_subjects'])&set(entry['hold_subjects'])
                assert subject not in entry['fit_subjects']+entry['hold_subjects']
                ids=set(oof.loc[oof.crossfit_fold.eq(entry['fold']),'subject_id'])
                assert ids==set(entry['hold_subjects'])
            mask=oof.phase_eligible
            estimated=np.mod(np.arctan2(oof.predicted_sin,oof.predicted_cos)/(2*np.pi),1)
            distance=np.abs(oof.phase-estimated)
            e=oof.loc[mask,['subject_id']].copy();e['error']=np.minimum(distance[mask],1-distance[mask])
            training_errors.append(dict(outer_subject=subject,crossfit_phase_mae_cycles=e.groupby('subject_id').error.mean().mean()))
            # Refit every cross-fit phase learner in the first outer fold only.
            if i==0:
                indexed=oof.set_index('window_id')
                for fit,hold in partitions(meta,train):
                    raw=np.column_stack([learner().fit(features[fit],reference[fit,j]).predict(features[hold]) for j in range(2)])
                    expected=indexed.loc[meta.window_id.iloc[hold],['predicted_sin','predicted_cos']].to_numpy()
                    np.testing.assert_allclose(unit_phase(raw),expected,atol=1e-12,rtol=0);crossfit_replays+=2
    pd.DataFrame(training_errors).to_csv(OUT/'crossfit_phase_errors.csv',index=False)
    rows=[];individual=[]
    for scope,mask in [('all_windows',np.ones(len(p),dtype=bool)),('phase_eligible',p.phase_eligible.to_numpy()),('outside_annotated_cycle',~p.phase_eligible.to_numpy())]:
        for joint in ['knee','ankle']:
            err=pd.DataFrame({'subject_id':p.loc[mask,'subject_id']})
            for name in NAMES:err[name]=np.abs(p.loc[mask,f'{name}_{joint}']-p.loc[mask,f'true_{joint}'])
            w=err.groupby('subject_id').mean();draws=np.random.default_rng(42).integers(len(w),size=(10000,len(w)))
            for subject,h in p.loc[mask].groupby('subject_id'):
                for name in NAMES:
                    e=h[f'{name}_{joint}'].to_numpy()-h[f'true_{joint}'].to_numpy()
                    individual.append(dict(subject_id=subject,scope=scope,joint=joint,model=name,
                        windows=len(h),mae=np.mean(np.abs(e)),rmse=np.sqrt(np.mean(e**2))))
            for a,b in [('estimated_phase','phase_sensors'),('sensors','phase_sensors'),('condition','sensors'),('condition','estimated_phase')]:
                d=(w[a]-w[b]).to_numpy();lo,hi=np.percentile(d[draws].mean(axis=1),[2.5,97.5])
                rows.append(dict(scope=scope,joint=joint,baseline=a,model=b,gain=d.mean(),lower=lo,upper=hi,subjects=len(w)))
    keys=['scope','joint','baseline','model']
    check=pd.DataFrame(rows).set_index(keys).sort_index();expected=pd.read_csv(OUT/'contrasts.csv').set_index(keys).sort_index()
    np.testing.assert_allclose(check,expected,atol=1e-12,rtol=0)
    metric_keys=['subject_id','scope','joint','model']
    actual_metrics=pd.DataFrame(individual).set_index(metric_keys).sort_index()
    saved_metrics=pd.read_csv(OUT/'participant_metrics.csv').set_index(metric_keys).sort_index()
    np.testing.assert_allclose(actual_metrics,saved_metrics,atol=1e-12,rtol=0)
    mask=p.phase_eligible;d=np.abs(p.loc[mask,'phase']-p.loc[mask,'estimated_phase'])
    errors=pd.DataFrame({'subject_id':p.loc[mask,'subject_id'],'circular_mae_cycles':np.minimum(d,1-d)}).groupby('subject_id').mean()
    saved=pd.read_csv(OUT/'phase_errors.csv').set_index('subject_id')
    np.testing.assert_allclose(errors.circular_mae_cycles,saved.circular_mae_cycles,atol=1e-12,rtol=0)
    result=dict(status='passed',subjects=49,windows=len(p),final_models_replayed=replayed,
        first_outer_crossfit_models_replayed=crossfit_replays,max_angle_replay_difference=maxdiff,
        contrasts_verified=len(check),max_target_csv_roundoff=target_roundoff,phase_mae_cycles=errors.circular_mae_cycles.mean(),
        mean_crossfit_phase_mae_cycles=pd.DataFrame(training_errors).crossfit_phase_mae_cycles.mean())
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
