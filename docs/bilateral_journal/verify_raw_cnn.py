"""Replay saved raw CNNs and independently recompute matched model summaries."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
from run_bliss_raw_cnn import CNN,load,predict,stats,OUT

def main():
    torch.set_num_threads(2)
    m,x,y=load();rows=[];maximum=0;selection=[]
    for folder in sorted(OUT.glob('fold*')):
        if not folder.is_dir():continue
        spec=json.loads((folder/'splits.json').read_text());p=pd.read_csv(folder/'predictions.csv.gz',float_precision='round_trip')
        test=np.flatnonzero(m.subject_id.isin(spec['outer']['test_subjects']));train=np.flatnonzero(~m.subject_id.isin(spec['outer']['test_subjects']))
        assert p.window_id.tolist()==m.iloc[test].window_id.tolist()
        assert not set(m.iloc[train].subject_id)&set(p.subject_id)
        assert np.allclose(p.knee,m.iloc[test].knee,rtol=0,atol=1e-12)
        for arm in ['imu','imu_emg']:
            ck=torch.load(folder/(arm+'_final.pt'),weights_only=True);model=CNN(ck['channels'],ck['width']);model.load_state_dict(ck['state_dict'])
            mean,scale=stats(x,train,ck['channels'])
            assert np.array_equal(mean,np.array(ck['mean'],np.float32)) and np.array_equal(scale,np.array(ck['scale'],np.float32))
            actual=predict(model,x,test,ck['channels'],mean,scale,ck['target_mean'],ck['target_scale'])
            error=float(np.max(np.abs(actual-p[arm])));maximum=max(maximum,error);assert error<1e-5
            chosen=spec['selected'][arm];scores=[]
            for width in [8,16]:
                inner=[json.loads((folder/f'{arm}_w{width}_inner{i}.json').read_text()) for i in range(3)]
                for rec in inner:
                    assert not set(rec['fit_subjects'])&set(rec['valid_subjects'])
                    assert not (set(rec['fit_subjects'])|set(rec['valid_subjects']))&set(p.subject_id)
                score=np.average([r['mae'] for r in inner],weights=[len(r['valid_subjects']) for r in inner])
                scores.append((score,width,int(np.median([r['epochs'] for r in inner]))))
            best=min(scores);assert chosen['width']==best[1] and chosen['epochs']==best[2]
            selection.append(dict(fold=spec['outer']['fold'],arm=arm,width=ck['width'],epochs=ck['epochs'],parameters=ck['parameters']))
        rows.append(p)
    cnn=pd.concat(rows);assert len(cnn)==27208 and cnn.window_id.nunique()==27208
    tree=pd.read_csv(ROOT/'data/rebuilt/bliss_event_free_20261220/nested/predictions.csv.gz',float_precision='round_trip')
    summaries=[];people=[]
    for name,p in [('CNN',cnn)]+[(family.upper(),tree[(tree.family==family)&(tree['repeat']==214)&(tree.lag_ms==0)]) for family in ['hgb','extra_trees']]:
        assert len(p)==27208,(name,len(p),tree.columns.tolist())
        q=[]
        for subject,g in p.groupby('subject_id'):
            row=dict(model=name,subject_id=subject)
            for arm in ['imu','imu_emg']:
                e=g[arm]-g.knee;row[arm+'_mae']=float(abs(e).mean());row[arm+'_rmse']=float(np.sqrt(np.mean(e**2)))
            row['gain']=row['imu_mae']-row['imu_emg_mae'];q.append(row)
        q=pd.DataFrame(q);people.append(q);gain=q.gain.to_numpy();draw=np.random.default_rng(42).integers(len(gain),size=(10000,len(gain)));lo,hi=np.percentile(gain[draw].mean(axis=1),[2.5,97.5])
        summaries.append(dict(model=name,**q.select_dtypes('number').mean().to_dict(),lower=lo,upper=hi))
    pd.DataFrame(summaries).to_csv(OUT/'matched_model_summary.csv',index=False);pd.concat(people).to_csv(OUT/'matched_participant_metrics.csv',index=False)
    pd.DataFrame(selection).to_csv(OUT/'selected_configurations.csv',index=False)
    report=dict(models_replayed=10,windows=27208,participants=17,max_prediction_error=maximum,training_statistics_verified=True,inner_and_outer_disjoint=True,selection_verified=True)
    (OUT/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report));print(pd.DataFrame(summaries).to_string(index=False))

if __name__=='__main__':main()
