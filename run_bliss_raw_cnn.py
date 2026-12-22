"""Small raw-waveform CNN: five outer folds, three inner folds, no test tuning."""
import argparse,copy,json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from prepare_bliss_raw_cnn import ROOT,OUT as DATA,PLAN,digest
OUT=DATA/'nested';WIDTHS=(8,16);ARMS=('imu','imu_emg')

class CNN(nn.Module):
    def __init__(self,channels,width):
        super().__init__()
        self.net=nn.Sequential(nn.Conv1d(channels,width,9,stride=4),nn.ReLU(),nn.Conv1d(width,2*width,7,stride=4),nn.ReLU(),nn.AdaptiveAvgPool1d(4),nn.Flatten(),nn.Linear(8*width,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):return self.net(x).squeeze(-1)

def load():
    m=pd.read_csv(DATA/'windows.csv.gz',float_precision='round_trip');x=np.load(DATA/'raw_windows.npy',mmap_mode='r');y=m.knee.to_numpy(np.float32)
    assert len(m)==27208 and m.subject_id.nunique()==17 and len(x)==len(m) and not m.window_id.duplicated().any()
    return m,x,y

def stats(x,train,channels):
    total=np.zeros(channels,np.float64);sq=total.copy();count=0
    for start in range(0,len(train),256):
        a=np.asarray(x[train[start:start+256],:channels,:],dtype=np.float64)
        total+=a.sum(axis=(0,2));sq+=(a*a).sum(axis=(0,2));count+=a.shape[0]*a.shape[2]
    mean=total/count;scale=np.sqrt(np.maximum(sq/count-mean*mean,1e-12))
    return mean.astype(np.float32),scale.astype(np.float32)

def predict(model,x,indices,channels,mean,scale,ym,ys):
    model.eval();out=[]
    with torch.no_grad():
        for start in range(0,len(indices),256):
            a=np.asarray(x[indices[start:start+256],:channels,:]).copy()
            a=(a-mean[None,:,None])/scale[None,:,None]
            out.append(model(torch.from_numpy(a)).numpy()*ys+ym)
    return np.concatenate(out)

def train_one(x,y,groups,train,valid,channels,width,epochs=None):
    assert not set(groups[train])&set(groups[valid])
    torch.manual_seed(42);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    mean,scale=stats(x,train,channels);ym=float(y[train].mean());ys=max(float(y[train].std()),1e-6)
    model=CNN(channels,width);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=np.inf;best_epoch=0;state=None;history=[];bad=0
    for epoch in range(1,(20 if epochs is None else epochs)+1):
        model.train();order=train[torch.randperm(len(train)).numpy()];loss_sum=0
        for start in range(0,len(order),256):
            ix=order[start:start+256];a=np.asarray(x[ix,:channels,:]).copy();a=(a-mean[None,:,None])/scale[None,:,None]
            target=torch.from_numpy((y[ix]-ym)/ys);optimizer.zero_grad(set_to_none=True)
            loss=((model(torch.from_numpy(a))-target)**2).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();loss_sum+=float(loss.detach())*len(ix)
        row=dict(epoch=epoch,training_mse_standardized=loss_sum/len(train))
        if epochs is None:
            p=predict(model,x,valid,channels,mean,scale,ym,ys)
            value=float(pd.Series(np.abs(p-y[valid])).groupby(groups[valid]).mean().mean());row['validation_participant_mae']=value
            if value<best-.0001:best=value;best_epoch=epoch;state=copy.deepcopy(model.state_dict());bad=0
            else:bad+=1
        history.append(row)
        if epochs is None and bad>=4:break
    if epochs is None:model.load_state_dict(state)
    else:best_epoch=epochs
    checkpoint=dict(state_dict=model.state_dict(),channels=channels,width=width,mean=mean.tolist(),scale=scale.tolist(),target_mean=ym,target_scale=ys,epochs=best_epoch,seed=42,parameters=sum(p.numel() for p in model.parameters()))
    return predict(model,x,valid,channels,mean,scale,ym,ys),checkpoint,history

def fold(spec):
    dest=OUT/f"fold{spec['fold']}";dest.mkdir(exist_ok=True);stamp=dest/'complete.json'
    if stamp.exists():
        done=json.loads(stamp.read_text())
        for name,h in done['hashes'].items():assert digest(dest/name)==h
        return done
    begin=time.monotonic();m,x,y=load();groups=m.subject_id.to_numpy();test=np.flatnonzero(m.subject_id.isin(spec['test_subjects']));train=np.flatnonzero(~m.subject_id.isin(spec['test_subjects']))
    splits=[];records=[];selected={};result=m.iloc[test].copy();result['fold']=spec['fold']
    with threadpool_limits(limits=2):
        for arm in ARMS:
            channels=6 if arm=='imu' else 13;values=[]
            for width in WIDTHS:
                scores=[];epochs=[]
                for inner,(a,b) in enumerate(GroupKFold(3).split(train,groups=groups[train])):
                    fit,valid=train[a],train[b];tag=f'{arm}_w{width}_inner{inner}';cache=dest/(tag+'.pt');log=dest/(tag+'.json')
                    if cache.exists() and log.exists():
                        record=json.loads(log.read_text());checkpoint=torch.load(cache,weights_only=True);score=record['mae']
                        assert record['fit_subjects']==sorted(set(groups[fit])) and record['valid_subjects']==sorted(set(groups[valid]))
                    else:
                        p,checkpoint,history=train_one(x,y,groups,fit,valid,channels,width)
                        score=float(pd.Series(np.abs(p-y[valid])).groupby(groups[valid]).mean().mean())
                        record=dict(mae=score,epochs=checkpoint['epochs'],fit_subjects=sorted(set(groups[fit])),valid_subjects=sorted(set(groups[valid])),history=history)
                        torch.save(checkpoint,cache);log.write_text(json.dumps(record,indent=2))
                    scores.append((score,len(set(groups[valid]))));epochs.append(checkpoint['epochs'])
                    records.append(dict(arm=arm,width=width,inner=inner,mae=score,epochs=checkpoint['epochs']))
                    if arm==ARMS[0] and width==WIDTHS[0]:splits.append(dict(inner=inner,fit_subjects=sorted(set(groups[fit])),valid_subjects=sorted(set(groups[valid]))))
                    print(f"Fold {spec['fold']} {tag} finished",flush=True)
                values.append(dict(width=width,mae=sum(a*b for a,b in scores)/sum(b for a,b in scores),epochs=int(np.median(epochs))))
            best=min(values,key=lambda v:v['mae']);selected[arm]=best
            p,checkpoint,history=train_one(x,y,groups,train,test,channels,best['width'],epochs=best['epochs'])
            result[arm]=p;torch.save(checkpoint,dest/(arm+'_final.pt'));(dest/(arm+'_final_history.json')).write_text(json.dumps(history,indent=2))
    result.to_csv(dest/'predictions.csv.gz',index=False);pd.DataFrame(records).to_csv(dest/'search.csv',index=False)
    (dest/'splits.json').write_text(json.dumps(dict(outer=spec,inner=splits,selected=selected),indent=2))
    files=[p for p in dest.iterdir() if p.is_file() and p.name!='complete.json']
    done=dict(**spec,seconds=time.monotonic()-begin,fits=14,hashes={p.name:digest(p) for p in files});stamp.write_text(json.dumps(done,indent=2));return done

def summarize():
    m,_,_=load();p=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in OUT.glob('fold*/predictions.csv.gz')],ignore_index=True)
    assert len(p)==len(m) and not p.window_id.duplicated().any() and set(p.window_id)==set(m.window_id)
    rows=[]
    for subject,g in p.groupby('subject_id'):
        r=dict(subject_id=subject,windows=len(g))
        for arm in ARMS:
            error=g[arm]-g.knee;r[arm+'_mae']=np.abs(error).mean();r[arm+'_rmse']=np.sqrt((error**2).mean())
        r['gain']=r['imu_mae']-r['imu_emg_mae'];rows.append(r)
    metrics=pd.DataFrame(rows);metrics.to_csv(OUT/'participant_metrics.csv',index=False);p.to_csv(OUT/'predictions.csv.gz',index=False)
    gain=metrics.gain.to_numpy();draw=np.random.default_rng(42).integers(len(gain),size=(10000,len(gain)));lo,hi=np.percentile(gain[draw].mean(axis=1),[2.5,97.5])
    summary=dict(participants=17,windows=len(m),fits=70,**metrics.drop(columns=['subject_id','windows']).mean().to_dict(),lower=float(lo),upper=float(hi))
    (OUT/'run_complete.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=2);args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),PLAN,DATA/'extraction_complete.json',DATA/'input_signature.json',DATA/'windows.csv.gz']
    signature={str(p.relative_to(ROOT)):digest(p) for p in paths};path=OUT/'input_signature.json'
    if path.exists():assert json.loads(path.read_text())==signature
    else:path.write_text(json.dumps(signature,indent=2))
    old=json.loads((ROOT/'data/rebuilt/bliss_event_free_20261220/nested/outer_folds.json').read_text())
    specs=[dict(fold=s['fold'],test_subjects=s['test_subjects']) for s in old if s['family']=='hgb' and s['seed']==214]
    assert len(specs)==5;(OUT/'outer_folds.json').write_text(json.dumps(specs,indent=2))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for j in as_completed([pool.submit(fold,s) for s in specs]):
            r=j.result();print(f"COMPLETE fold {r['fold']} ({r['seconds']:.0f}s)",flush=True)
    summarize()

if __name__=='__main__':main()
