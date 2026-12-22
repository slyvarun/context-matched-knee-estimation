"""Target-valid past histories without event/force eligibility; no fitting."""
import json,re,time
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_bliss_validation import ROOT,RAW,canonical,digest
from prepare_bliss_pilot import features

OUT=ROOT/'data/rebuilt/bliss_event_free_20261220'
PLAN=ROOT/'docs/bilateral_journal/REVIEWER_EXPERIMENT_AMENDMENT_20261220.md'

def target_columns(b):
    lookup={}
    for c in b:
        key=re.sub(r'[\s_]+','',c.lower())
        if key in lookup: raise ValueError('Ambiguous body columns')
        lookup[key]=c
    names=[lookup[k] for k in ['time','leftkneeanglesx']]
    z=b[names].copy();z.columns=['Time','knee'];return z

def extract_frames(a,b,trial,subject):
    a=canonical(a);b=target_columns(b)
    for frame in [a,b]:
        t=frame.Time.to_numpy(float)
        if len(t)<2 or not np.isfinite(t).all() or not np.all(np.diff(t)>0):raise ValueError('Invalid clock')
    if abs(a.Time.iloc[0]-b.Time.iloc[0])>1e-8:raise ValueError('Clock origins differ')
    end=min(a.Time.iloc[-1],b.Time.iloc[-1])
    grid=np.arange(float(b.Time.iloc[0])+.6,float(end),.1)
    idx=np.unique(np.searchsorted(b.Time.to_numpy(),grid,side='left'))
    t=b.Time.to_numpy()[idx];y=b.knee.to_numpy(float)[idx]
    keep=np.isfinite(y)&(t<=a.Time.iloc[-1]);idx,t,y=idx[keep],t[keep],y[keep]
    if not len(t):raise ValueError('No target-valid complete histories')
    emg,imu,info=features(a,t);el,il,_=features(a,t-.04)
    m=pd.DataFrame(dict(window_id=[trial+f':{i:06d}' for i in idx],subject_id=subject,trial_key=trial,endpoint=t,knee=y))
    return m,dict(emg=emg,imu=imu,emg_lag40=el,imu_lag40=il),info

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=ROOT/'data/external_candidate_audit_20261213/bliss_keyed_trial_manifest.json'
    rows=[r for r in json.loads(manifest.read_text())['trials'] if r['role']=='locked_evaluation']
    receipts={}
    for subject in sorted({r['participant'] for r in rows}):
        receipt=json.loads((RAW/(subject+'_download_manifest.json')).read_text())
        if receipt.get('errors'):raise RuntimeError('Download errors: '+subject)
        receipts.update({r['name']:r['sha256'] for r in receipt['results']})
    frames=[];arrays={};ledger=[];start=time.monotonic()
    for n,r in enumerate(rows,1):
        item=dict(trial_key=r['trial_key'],subject_id=r['participant'])
        missing=[k for k in ['analog','body'] if k not in r['files']]
        if missing: item.update(status='excluded_inventory',reason=','.join(missing));ledger.append(item);continue
        paths={k:RAW/r['files'][k]['name'] for k in ['analog','body']}
        hashes={}
        for k,p in paths.items():
            if not p.is_file():raise RuntimeError('Missing download: '+str(p))
            hashes[k]=digest(p)
            if hashes[k]!=receipts.get(r['files'][k]['name']):raise RuntimeError('Source hash mismatch: '+str(p))
        try:
            m,x,info=extract_frames(pd.read_csv(paths['analog']),pd.read_csv(paths['body']),r['trial_key'],r['participant'])
        except (ValueError,KeyError) as e:
            # Only documented data eligibility errors may be excluded.
            if not (isinstance(e,KeyError) and str(e) in ["'time'","'leftkneeanglesx'"]) and not any(str(e).startswith(s) for s in ['Missing required channels:','Nonfinite selected raw','Invalid clock','Clock origins differ','No target-valid','Irregular sampling','Sampling rate too low','Endpoint outside','Empty feature block']):raise
            item.update(status='excluded_signal',reason=str(e),source_hashes=hashes)
        else:
            frames.append(m)
            for k,v in x.items():arrays.setdefault(k,[]).append(v)
            item.update(status='included',windows=len(m),fs=info['fs'],source_hashes=hashes)
        ledger.append(item)
        if n%50==0:print(f'Extracted/check {n}/{len(rows)} ({time.monotonic()-start:.0f}s)',flush=True)
    m=pd.concat(frames,ignore_index=True)
    assert not m.window_id.duplicated().any() and 'AB2930' not in set(m.subject_id)
    m.to_csv(OUT/'windows.csv.gz',index=False)
    np.savez_compressed(OUT/'features.npz',window_id=m.window_id.to_numpy(str),**{k:np.vstack(v) for k,v in arrays.items()})
    (OUT/'trial_ledger.json').write_text(json.dumps(ledger,indent=2))
    (OUT/'input_signature.json').write_text(json.dumps({str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),PLAN,manifest,ROOT/'prepare_bliss_pilot.py',ROOT/'prepare_bliss_validation.py']},indent=2))
    report=dict(participants=int(m.subject_id.nunique()),trials=int(m.trial_key.nunique()),windows=len(m),seconds=time.monotonic()-start)
    (OUT/'extraction_summary.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=='__main__':main()
