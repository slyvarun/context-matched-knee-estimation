"""Auditable external C3D extraction. No model fitting or outcome-based selection."""
from pathlib import Path
import hashlib
import json
import re
import zipfile
import ezc3d
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/raw/schreiber_moissenet'
OUT=ROOT/'data/rebuilt/external_gait'
EMG=['R_tibialis_anterior','R_soleus','R_gastrocnemius_medialis',
     'R_vastus_medialis','R_rectus_femoris','R_semitendinosus',
     'R_gluteus_maximus','R_gluteus_medius']
MARKERS=['L_FTC','L_FLE','L_FME','L_FAL','L_TAM','L_FCC','L_FM2']

def angle(a,b):
    den=np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)
    valid=np.isfinite(a).all(-1)&np.isfinite(b).all(-1)&(den>1e-8)
    val=np.full(den.shape,np.nan)
    val[valid]=np.degrees(np.arccos(np.clip((a[valid]*b[valid]).sum(-1)/den[valid],-1,1)))
    return val

def geometric_targets(m):
    knee=(m['L_FLE']+m['L_FME'])/2
    ankle=(m['L_FAL']+m['L_TAM'])/2
    return np.column_stack([angle(knee-m['L_FTC'],ankle-knee),
                            angle(knee-ankle,m['L_FM2']-m['L_FCC'])])

def window_features(emg,stop,rate=1500):
    block=int(round(rate*.1))
    w=emg[stop-3*block:stop]
    if w.shape!=(3*block,8) or not np.isfinite(w).all():
        return np.full(24,np.nan)
    return np.log1p(np.sqrt(np.mean(w.reshape(3,block,8)**2,axis=1))*1e6).reshape(-1)

def right_strikes(c):
    e=c['parameters']['EVENT']
    times=np.asarray(e['TIMES']['value'])
    labels=e['LABELS']['value']; contexts=e['CONTEXTS']['value']
    selected=[60*times[0,j]+times[1,j] for j,(label,side) in enumerate(zip(labels,contexts))
              if side.strip().lower()=='right' and label.strip().lower().startswith('foot strike')]
    selected=np.unique(selected)
    if len(selected)!=2 or selected[1]<=selected[0]:
        raise ValueError('Expected exactly two distinct right foot strikes')
    return selected

def trial_arrays(path):
    c=ezc3d.c3d(str(path))
    point=c['parameters']['POINT']; analog=c['parameters']['ANALOG']
    pr=float(point['RATE']['value'][0]); ar=float(analog['RATE']['value'][0])
    if pr!=100 or ar!=1500: raise ValueError(f'Unexpected rates: {pr}, {ar}')
    if point['UNITS']['value']!=['mm']: raise ValueError('Unexpected marker units')
    if c['header']['points']['first_frame']!=0: raise ValueError('Nonzero frame origin requires explicit clock audit')
    pi=[point['LABELS']['value'].index(s) for s in MARKERS]
    ai=[analog['LABELS']['value'].index(s) for s in EMG]
    if any(analog['UNITS']['value'][j]!='V' for j in ai): raise ValueError('Unexpected EMG units')
    pts=c['data']['points']; emg=c['data']['analogs'][0,ai,:].T
    if len(emg)!=pts.shape[2]*15: raise ValueError('Point/analog lengths disagree')
    markers={name:pts[:3,j,:].T for name,j in zip(MARKERS,pi)}
    y=geometric_targets(markers)
    residual=np.asarray(c['data']['meta_points']['residuals'])[0,pi,:]
    valid=np.isfinite(y).all(1)&(residual>=0).all(0)
    y[~valid]=np.nan
    strike=right_strikes(c)
    if strike[0]<-.011 or strike[-1]>(pts.shape[2]-1)/pr+.011:
        raise ValueError('Source events outside local point clock')
    return emg,y,strike,pr,ar

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    recordings=RAW/'recordings'; recordings.mkdir(exist_ok=True)
    z=zipfile.ZipFile(next(RAW.glob('*.zip')))
    (RAW/'LICENCE').write_bytes(z.read('LICENCE'))
    entries=sorted(n for n in z.namelist() if n.lower().endswith('.c3d'))
    rows=[]; xs=[]; ys=[]; audit=[]
    for i,n in enumerate(entries,1):
        name=Path(n).name
        match=re.fullmatch(r'(\d+)_C([1-5])_(\d+)\.c3d',name,re.I)
        content=z.read(n)
        a={'file':name,'sha256':hashlib.sha256(content).hexdigest(),'windows':0}
        if not match:
            a['status']='static' if name.endswith('_ST.c3d') else 'unrecognized_filename'
            audit.append(a); continue
        subject,condition,rep=match.groups()
        p=recordings/name
        if not p.exists(): p.write_bytes(content)
        else: assert hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256']
        a.update(subject_id=int(subject),condition_id=int(condition),repetition=int(rep))
        try:
            emg,y,strike,pr,ar=trial_arrays(p)
            count_bad=0; phase_count=0; count_warm=0
            for frame in range(30,len(y),10):
                t=frame/pr; stop=frame*15
                x=window_features(emg,stop)
                if not np.isfinite(y[frame]).all() or not np.isfinite(x).all():
                    count_bad+=1; continue
                phase=(t-strike[0])/(strike[1]-strike[0])
                phase_ok=bool(0<=phase<=1)
                phase_count+=phase_ok; count_warm+=t>=1
                rows.append(dict(window_id=f'{Path(name).stem}:{frame}',subject_id=int(subject),
                                 condition_id=int(condition),trial_key=Path(name).stem,
                                 frame=frame,time_s=t,analog_stop=stop,phase=phase,
                                 phase_eligible=phase_ok,past_only_eligible=t>=1,
                                 strike_start=strike[0],strike_end=strike[1]))
                xs.append(x); ys.append(y[frame]); a['windows']+=1
            a.update(status='ok',point_frames=len(y),analog_samples=len(emg),
                     invalid_windows=count_bad,phase_windows=phase_count,
                     warmup_windows=count_warm,first_strike=float(strike[0]),
                     last_strike=float(strike[1]))
        except (ValueError,KeyError,IndexError) as exc:
            a.update(status='excluded_schema',reason=str(exc))
        audit.append(a)
        if i%100==0: print(f'Audited {i}/{len(entries)} C3Ds',flush=True)
    meta=pd.DataFrame(rows); ledger=pd.DataFrame(audit)
    assert not meta.window_id.duplicated().any()
    x=np.asarray(xs,dtype=np.float32); y=np.asarray(ys,dtype=np.float32)
    meta.to_csv(OUT/'windows.csv.gz',index=False)
    ledger.to_csv(OUT/'trial_audit.csv',index=False)
    np.savez_compressed(OUT/'features.npz',x=x,y=y,window_id=meta.window_id.to_numpy(dtype=str))
    subjects=sorted(meta.loc[meta.phase_eligible,'subject_id'].unique().tolist())
    folds=[dict(fold=i,test_subject=int(s),train_subjects=[int(t) for t in subjects if t!=s])
           for i,s in enumerate(subjects)]
    (OUT/'outer_folds.json').write_text(json.dumps(folds,indent=2),encoding='utf-8')
    summary={'c3d_files':len(entries),'status_counts':ledger.status.value_counts().to_dict(),
             'subjects':len(subjects),'windows':len(meta),'phase_windows':int(meta.phase_eligible.sum()),
             'warmup_windows':int(meta.past_only_eligible.sum()),'features':x.shape[1],
             'causality':'Replay of source-processed, event-cropped signals; not acquisition causal.',
             'event_provenance':'Mixed force/marker annotation; not known per event.'}
    (OUT/'audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    frozen={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in
            ['windows.csv.gz','trial_audit.csv','features.npz','outer_folds.json']}
    for n in ['EVALUATION_PROTOCOL.txt','EXTERNAL_PROTOCOL_ADDENDUM_20261208.txt']:
        frozen[n]=hashlib.sha256((ROOT/'docs/bilateral_journal'/n).read_bytes()).hexdigest()
    (OUT/'frozen_inputs.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
