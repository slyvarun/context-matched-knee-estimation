"""Extract ordered native raw-export histories on the exact event-free endpoint set."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_bliss_validation import ROOT,RAW,canonical,EMG,IMU,digest
from prepare_bliss_event_free import OUT as EVENT
OUT=ROOT/'data/rebuilt/bliss_raw_cnn_20261222'
PLAN=ROOT/'docs/bilateral_journal/RAW_CNN_AMENDMENT_20261222.md'
SAMPLES=377

def raw_windows(frame,endpoints):
    frame=canonical(frame);t=frame.Time.to_numpy(float)
    dt=np.diff(t)
    if not np.all(dt>0) or np.max(np.abs(dt-dt[0]))>dt[0]*.01:raise ValueError('Invalid analog clock')
    end=np.searchsorted(t,endpoints,side='right');start=end-SAMPLES
    if np.any(start<0):raise ValueError('Incomplete history')
    if np.any(t[start]<np.asarray(endpoints)-.3-1e-8):raise ValueError('Window exceeds 300 ms')
    if np.any(t[end-1]>endpoints):raise ValueError('Future sample')
    z=frame[IMU+EMG].to_numpy(np.float32)
    return np.stack([z[a:b].T for a,b in zip(start,end)]),t[start],t[end-1]

def main():
    OUT.mkdir(parents=True,exist_ok=True);m=pd.read_csv(EVENT/'windows.csv.gz',float_precision='round_trip')
    rows={r['trial_key']:r for r in json.loads((ROOT/'data/external_candidate_audit_20261213/bliss_keyed_trial_manifest.json').read_text())['trials']}
    ledger={r['trial_key']:r for r in json.loads((EVENT/'trial_ledger.json').read_text()) if r['status']=='included'}
    x=np.lib.format.open_memmap(OUT/'raw_windows.npy',mode='w+',dtype=np.float32,shape=(len(m),13,SAMPLES));audit=[];begin=time.monotonic()
    for n,(key,g) in enumerate(m.groupby('trial_key',sort=True),1):
        p=RAW/rows[key]['files']['analog']['name'];h=digest(p)
        if h!=ledger[key]['source_hashes']['analog']:raise ValueError('Changed source: '+str(p))
        a=pd.read_csv(p);z,first,last=raw_windows(a,g.endpoint.to_numpy());x[g.index.to_numpy()]=z
        # Check a real prefix against the corresponding full-record extraction.
        cutoff=float(g.endpoint.iloc[0]);prefix=a.loc[a.Time<=cutoff]
        np.testing.assert_array_equal(z[:1],raw_windows(prefix,[cutoff])[0])
        audit.append(dict(trial_key=key,source_sha256=h,windows=len(g),oldest_age_max=float(np.max(g.endpoint.to_numpy()-first)),last_age_max=float(np.max(g.endpoint.to_numpy()-last))))
        if n%100==0:print(f'Raw windows: {n}/801 trials ({time.monotonic()-begin:.0f}s)',flush=True)
    x.flush();del x
    m.to_csv(OUT/'windows.csv.gz',index=False)
    (OUT/'source_ledger.json').write_text(json.dumps(audit,indent=2))
    signature={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),PLAN,EVENT/'windows.csv.gz',EVENT/'trial_ledger.json',ROOT/'prepare_bliss_validation.py']}
    (OUT/'input_signature.json').write_text(json.dumps(signature,indent=2))
    result=dict(windows=len(m),participants=int(m.subject_id.nunique()),trials=len(audit),shape=[len(m),13,SAMPLES],channels=IMU+EMG,prefix_checks=len(audit),seconds=time.monotonic()-begin,raw_sha256=digest(OUT/'raw_windows.npy'))
    (OUT/'extraction_complete.json').write_text(json.dumps(result,indent=2));print(result,flush=True)

if __name__=='__main__':main()
