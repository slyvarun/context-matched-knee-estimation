"""Development-only BLISS feature audit. No model fitting or target selection."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.signal import butter,sosfilt

ROOT=Path(__file__).resolve().parent
PILOT=ROOT/'data/raw/bliss_pilot'
OUT=ROOT/'data/rebuilt/bliss_pilot'

def features(frame,endpoints):
    endpoints=np.asarray(endpoints,dtype=float)
    if not len(endpoints) or not np.isfinite(endpoints).all():raise ValueError('Finite endpoints required')
    # Do not let future sensor values or samples affect this requested prefix.
    frame=frame.loc[frame.Time<=float(np.max(endpoints))]
    t=frame.Time.to_numpy(dtype=float)
    if len(t)<2 or not np.isfinite(t).all() or not np.all(np.diff(t)>0):
        raise ValueError('Time must be finite and strictly increasing')
    dt=t[1]-t[0];fs=1/dt
    if np.max(np.abs(np.diff(t)-dt))>dt*.01:raise ValueError('Irregular sampling requires an explicit policy')
    if fs<=900:raise ValueError('Sampling rate too low for specified EMG passband')
    emg=[c for c in frame if c.startswith('R_') and '_EMG ' in c]
    imu=[f'R_Tibialis Anterior_{kind} {axis}' for kind in ['ACC','GYRO'] for axis in 'XYZ']
    if not emg or any(c not in frame for c in imu):raise ValueError('Required right-sided signals missing')
    x=frame[emg].to_numpy(float)*1000 # source mV -> microvolts
    u=frame[imu].to_numpy(float)
    if not np.isfinite(x).all() or not np.isfinite(u).all():raise ValueError('Missing sensor values: do not silently interpolate')
    # Zero-state forward filters: availability holds after arbitrary prefix truncation.
    x=sosfilt(butter(4,[20,450],btype='bandpass',fs=fs,output='sos'),x,axis=0)
    u=sosfilt(butter(4,20,btype='lowpass',fs=fs,output='sos'),u,axis=0)
    ex=[];ix=[]
    for endpoint in endpoints:
        if endpoint<t[0]+.5 or endpoint>t[-1]+dt*(1+1e-6):raise ValueError('Endpoint outside startup/recording bounds')
        eb=[];ib=[]
        for start,stop in [(endpoint-.3,endpoint-.2),(endpoint-.2,endpoint-.1),(endpoint-.1,endpoint)]:
            a,b=np.searchsorted(t,[start,stop],side='right')
            if b-a<2:raise ValueError('Empty feature block')
            eb.extend(np.log1p(np.sqrt(np.mean(x[a:b]**2,axis=0))))
            ib.extend(u[a:b].mean(axis=0));ib.extend(u[a:b].std(axis=0))
        ex.append(eb);ix.append(ib)
    return np.asarray(ex),np.asarray(ix),dict(emg_channels=emg,imu_channels=imu,fs=fs)

def audit():
    OUT.mkdir(parents=True,exist_ok=True)
    src=PILOT/'AB2930_Trial_001_Analog_raw.csv';d=pd.read_csv(src)
    grid=np.arange(.5,float(d.Time.iloc[-1]),.1)
    endpoints=d.Time.to_numpy()[np.searchsorted(d.Time.to_numpy(),grid,side='left')]
    emg,imu,meta=features(d,endpoints)
    for endpoint in endpoints:
        prefix=d.loc[d.Time<=endpoint].copy()
        # Audit at an actual acquired sample, avoiding rounded-clock ambiguity.
        sampled=float(prefix.Time.iloc[-1]);base=features(d,[sampled])[:2]
        truncated=features(prefix,[sampled])[:2]
        changed=d.copy();changed.loc[changed.Time>sampled,meta['emg_channels']+meta['imu_channels']]=np.nan
        future=features(changed,[sampled])[:2]
        for a,b,c in zip(base,truncated,future):
            np.testing.assert_allclose(a,b,rtol=0,atol=1e-10)
            np.testing.assert_allclose(a,c,rtol=0,atol=1e-10)
    np.savez_compressed(OUT/'development_features.npz',endpoint=endpoints,emg=emg,imu=imu)
    result=dict(status='passed',participant='AB2930',trial='001',endpoints=len(endpoints),emg_shape=list(emg.shape),imu_shape=list(imu.shape),prefix_checks=len(endpoints),future_mutation_checks=len(endpoints),source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),metadata=meta,
        scope='Our post-export feature computation only; acquisition synchronization and upstream processing remain unverified. No target axis selected and no prediction outcomes computed.')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':audit()
