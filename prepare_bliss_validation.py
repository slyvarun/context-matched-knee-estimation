"""Extract the locked-cohort representation without fitting or inspecting scores."""
from pathlib import Path
import re,json,hashlib,argparse
import numpy as np
import pandas as pd
from prepare_bliss_pilot import features

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/raw/bliss';OUT=ROOT/'data/rebuilt/bliss_validation_20261214'
EMG=['R_Soleus_EMG 1','R_Tibialis Anterior_EMG 1','R_rectus femoris_EMG 1','R_Medial Gastrocnemius_EMG 1','R_Semitendinosus_EMG 1','R_Vastus Lateralis_EMG 1','R_Extensor Digitorum Brevis_EMG 1']
IMU=[f'R_Tibialis Anterior_{k} {a}' for k in ['ACC','GYRO'] for a in 'XYZ']
PLAN=ROOT/'docs/bilateral_journal/BLISS_ANALYSIS_PLAN_20261214.txt'

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s):
    key=re.sub(r'[\s_]+','',s.strip().lower())
    # Explicit anatomical naming variant in the later BLISS exports.
    return key.replace('gastrocnemiusmedial','medialgastrocnemius')

def body_columns(frame):
    """Resolve formatting-only variants; never substitute a side or angle axis."""
    names=['Time','Left Knee Angles X','RHS X'];lookup={}
    for col in frame:
        key=re.sub(r'[\s_]+','',col.lower())
        if key in lookup:raise ValueError('Ambiguous body column '+key)
        lookup[key]=col
    selected=[lookup[re.sub(r'[\s_]+','',name.lower())] for name in names]
    result=frame[selected].copy();result.columns=names
    return result
def canonical(frame):
    lookup={}
    for col in frame:
        key=norm(col)
        if key in lookup:raise ValueError('Ambiguous normalized column '+key)
        lookup[key]=col
    names=['Time']+EMG+IMU
    missing=[name for name in names if norm(name) not in lookup]
    if missing:raise ValueError('Missing required channels: '+str(missing))
    result=frame[[lookup[norm(n)] for n in names]].copy();result.columns=names
    if not np.isfinite(result.to_numpy(float)).all():raise ValueError('Nonfinite selected raw signal/time')
    return result

def extract(row):
    paths={k:RAW/v['name'] for k,v in row['files'].items()}
    a=canonical(pd.read_csv(paths['analog']));b=body_columns(pd.read_csv(paths['body']));f=pd.read_csv(paths['force'],usecols=['Time'])
    for frame in [a,b,f]:
        t=frame.Time.to_numpy(float)
        if not np.isfinite(t).all() or not np.all(np.diff(t)>0):raise ValueError('Invalid clock')
    if not np.array_equal(b.Time.to_numpy(),f.Time.to_numpy()):raise ValueError('Body/force clock mismatch')
    if abs(a.Time.iloc[0]-b.Time.iloc[0])>1e-8:raise ValueError('Clock origins differ')
    fs=1/(a.Time.iloc[1]-a.Time.iloc[0])
    grid=np.arange(float(b.Time.iloc[0])+.6,min(float(b.Time.iloc[-1]),float(a.Time.iloc[-1])),.1)
    idx=np.unique(np.searchsorted(b.Time.to_numpy(),grid,side='left'))
    t=b.Time.to_numpy()[idx];y=b['Left Knee Angles X'].to_numpy(float)[idx]
    hs=np.unique(b['RHS X'].dropna().to_numpy(float));hs=hs[np.isfinite(hs)&(hs>=b.Time.iloc[0])&(hs<=b.Time.iloc[-1])]
    if len(hs)<2:raise ValueError('Fewer than two valid right heel strikes')
    h=np.searchsorted(hs,t,side='right')-1
    mask=(h>=0)&(h<len(hs)-1)&np.isfinite(y)
    t,idx,y,h=t[mask],idx[mask],y[mask],h[mask]
    if not len(t):raise ValueError('No common phase/target-valid windows')
    phase=(t-hs[h])/(hs[h+1]-hs[h])
    s,i,_=features(a,t);sl,il,_=features(a,t-.04)
    if s.shape[1]!=21 or i.shape[1]!=36:raise ValueError('Unexpected feature dimensions')
    meta=pd.DataFrame(dict(window_id=[row['trial_key']+f':{v:06d}' for v in idx],subject_id=row['participant'],trial_key=row['trial_key'],endpoint=t,phase=phase,knee=y))
    return meta,s,i,sl,il,dict(fs=float(fs),scheduled_windows=len(grid),retained_windows=len(meta),right_heel_strikes=len(hs),source_hashes={k:digest(v) for k,v in paths.items()})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--development',action='store_true');args=parser.parse_args()
    out=OUT/('development' if args.development else 'evaluation');out.mkdir(parents=True,exist_ok=True)
    path=ROOT/'data/external_candidate_audit_20261213/bliss_keyed_trial_manifest.json'
    rows=json.loads(path.read_text())['trials'];role='development' if args.development else 'locked_evaluation'
    selected=[r for r in rows if r['role']==role]
    # A failed/incomplete download is an acquisition failure, never a scientific exclusion.
    expected_hashes={}
    for participant in sorted({r['participant'] for r in selected}):
        receipt=RAW/(participant+'_download_manifest.json')
        report=json.loads(receipt.read_text())
        if report.get('errors'):raise ValueError('Download errors for '+participant)
        expected_hashes.update({r['name']:r['sha256'] for r in report['results']})
    for row in selected:
        if row['missing']:continue
        for item in row['files'].values():
            name=item['name']
            if name not in expected_hashes or not (RAW/name).is_file():
                raise ValueError('Required download not complete: '+name)
            if digest(RAW/name)!=expected_hashes[name]:
                raise ValueError('Downloaded source hash changed: '+name)
    frames=[];arrays=[[],[],[],[]];ledger=[]
    for row in selected:
        audit=dict(trial_key=row['trial_key'],subject_id=row['participant'])
        if row['missing']:audit.update(status='excluded_inventory',reason=','.join(row['missing']));ledger.append(audit);continue
        try:
            meta,*rest=extract(row);details=rest.pop();frames.append(meta)
            for dest,x in zip(arrays,rest):dest.append(x)
            audit.update(status='included',**details)
        except Exception as exc:audit.update(status='excluded_signal',reason=str(exc))
        ledger.append(audit)
        if len(ledger)%50==0:
            print(f'Checked {len(ledger)}/{len(selected)} trial keys',flush=True)
            (out/'trial_ledger.json').write_text(json.dumps(ledger,indent=2))
    (out/'trial_ledger.json').write_text(json.dumps(ledger,indent=2))
    if not frames:raise ValueError('No eligible recordings')
    meta=pd.concat(frames,ignore_index=True)
    if meta.window_id.duplicated().any():raise ValueError('Duplicate window keys')
    meta.to_csv(out/'windows.csv.gz',index=False)
    np.savez_compressed(out/'features.npz',emg=np.vstack(arrays[0]),imu=np.vstack(arrays[1]),emg_lag40=np.vstack(arrays[2]),imu_lag40=np.vstack(arrays[3]))
    (out/'trial_ledger.json').write_text(json.dumps(ledger,indent=2))
    signature={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__),ROOT/'prepare_bliss_pilot.py',PLAN,path]}
    (out/'input_signature.json').write_text(json.dumps(signature,indent=2))
    summary=dict(role=role,participants=int(meta.subject_id.nunique()),trials=int(meta.trial_key.nunique()),windows=len(meta),included=sum(r['status']=='included' for r in ledger),excluded=[r for r in ledger if r['status']!='included'])
    (out/'extraction_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
    if not args.development and meta.subject_id.nunique()<15:raise SystemExit('Fewer than 15 eligible people: stop before fitting.')

if __name__=='__main__':main()
