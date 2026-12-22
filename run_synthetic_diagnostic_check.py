"""Bounded known-mechanism check, not a biomechanical simulation."""
import json,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from run_external_controlled_swap import matching,digest,ROOT,now
from run_external_conditional_comparison import permutation,PLAN

OUT=ROOT/'data/rebuilt/synthetic_diagnostic_20261211'
SCENARIOS={'phase_only_no_residual':(0,True,False),'phase_only_hidden_residual':(1,True,False),
    'phase_and_residual':(1,True,True),'residual_only':(1,False,True)}

def harmonics(phase):
    return np.column_stack([np.sin(2*np.pi*phase),np.cos(2*np.pi*phase),np.sin(4*np.pi*phase),np.cos(4*np.pi*phase)])

def generate(seed):
    rng=np.random.default_rng(seed);rows=[]
    for subject in range(24):
        for condition in range(2):
            for rep in range(4):
                t=np.arange(48)/48;phase=np.mod(t+rng.uniform(-.2,.2),1)
                coeff=rng.normal(size=4)
                residual=(coeff[0]*np.sin(2*np.pi*phase)+coeff[1]*np.cos(2*np.pi*phase)+
                    coeff[2]*np.sin(6*np.pi*phase)+coeff[3]*np.cos(6*np.pi*phase))/2
                rows.append(pd.DataFrame(dict(subject_id=subject,condition_id=condition,
                    trial_key=f'{subject}_{condition}_{rep}',position=t,phase=phase,R=residual)))
    meta=pd.concat(rows,ignore_index=True);phi=meta.phase.to_numpy()
    g=2*meta.condition_id.to_numpy()+5*np.sin(2*np.pi*phi)+2*np.cos(4*np.pi*phi)
    noise=rng.normal(0,.25,len(meta))
    sx=harmonics(phi)+rng.normal(0,.1,(len(meta),4))
    sr=meta.R.to_numpy()[:,None]+rng.normal(0,.1,(len(meta),1))
    jitter=rng.normal(0,1,len(meta))
    return meta,g,noise,sx,sr,jitter

def model(family):
    if family=='ridge':return make_pipeline(StandardScaler(),Ridge(alpha=1))
    return HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,learning_rate=.1,
        l2_regularization=1,early_stopping=False,random_state=42)

def run(spec):
    seed,scenario,phase_sd=spec;start=time.monotonic()
    dest=OUT/f'{seed}_{scenario}_{phase_sd:.2f}';dest.mkdir(exist_ok=True)
    if (dest/'complete.json').exists():
        c=json.loads((dest/'complete.json').read_text());assert c['sha256']==digest(dest/'participant_metrics.csv');return c
    meta,g,noise,sx,sr,jitter=generate(seed);beta,usephase,useresidual=SCENARIOS[scenario]
    residual=beta*meta.R.to_numpy();y=g+residual+noise
    sensors=np.column_stack(([sx] if usephase else [])+([sr] if useresidual else []))
    measured=meta.copy();measured['phase']=np.mod(meta.phase+phase_sd*jitter,1)
    c=np.eye(2)[meta.condition_id]
    context=np.column_stack([c,harmonics(measured.phase)])
    arrays={'weak':c,'weak_sensor':np.column_stack([c,sensors]),'context':context,'augmented':np.column_stack([context,sensors])}
    maps=matching(measured,42).set_index('row').loc[np.arange(len(meta))]
    donors={'time':maps.time_row.to_numpy(),'phase':maps.phase_row.to_numpy(),
            'unconditioned':permutation(measured,42,None)[0],'cpi20':permutation(measured,42,20)[0]}
    rows=[]
    with threadpool_limits(limits=1):
        for family in ['ridge','hgb']:
            pred={k:np.empty(len(y)) for k in list(arrays)+list(donors)}
            for train,test in GroupKFold(3).split(meta,groups=meta.subject_id):
                assert not set(meta.subject_id.iloc[train])&set(meta.subject_id.iloc[test])
                for name,x in arrays.items():
                    fitted=model(family).fit(x[train],y[train]);pred[name][test]=fitted.predict(x[test])
                    if name=='augmented':
                        for key,idx in donors.items():
                            assert set(meta.subject_id.iloc[idx[test]])<=set(meta.subject_id.iloc[test])
                            altered=np.column_stack([context[test],sensors[idx[test]]])
                            pred[key][test]=fitted.predict(altered)
            for subject,group in meta.groupby('subject_id'):
                idx=group.index.to_numpy();r=dict(seed=seed,scenario=scenario,phase_sd=phase_sd,family=family,subject_id=subject)
                for name,values in pred.items():r[name+'_mae']=float(np.abs(values[idx]-y[idx]).mean())
                r['weak_gain']=r['weak_mae']-r['weak_sensor_mae']
                r['context_gain']=r['context_mae']-r['augmented_mae']
                for name in donors:r[name+'_penalty']=r[name+'_mae']-r['augmented_mae']
                r['D']=r['time_mae']-r['phase_mae']
                r['oracle_context_mae']=float(np.abs(y[idx]-g[idx]).mean())
                r['oracle_full_mae']=float(np.abs(noise[idx]).mean())
                r['gain_over_oracle_context']=r['oracle_context_mae']-r['augmented_mae']
                r['true_residual_energy']=float(np.mean(residual[idx]**2))
                correction=pred['augmented'][idx]-pred['context'][idx]
                r['correction_residual_mse']=float(np.mean((residual[idx]-correction)**2))
                r['residual_mse_gain']=r['true_residual_energy']-r['correction_residual_mse']
                rows.append(r)
    pd.DataFrame(rows).to_csv(dest/'participant_metrics.csv',index=False)
    pd.DataFrame({'subject_id':meta.subject_id,'phase_true':meta.phase,'phase_measured':measured.phase,
        'target':y,'oracle_context':g,'residual':residual,'noise':noise}).to_csv(dest/'ground_truth.csv.gz',index=False)
    record=dict(seed=seed,scenario=scenario,phase_sd=phase_sd,seconds=time.monotonic()-start,
        sha256=digest(dest/'participant_metrics.csv'))
    (dest/'complete.json').write_text(json.dumps(record,indent=2));return record

def main():
    OUT.mkdir(exist_ok=True)
    paths=[Path(__file__),PLAN,ROOT/'run_external_controlled_swap.py',ROOT/'run_external_conditional_comparison.py']
    sig={str(p.relative_to(ROOT)):digest(p) for p in paths};path=OUT/'input_signature.json'
    if path.exists():assert json.loads(path.read_text())==sig
    else:path.write_text(json.dumps(sig,indent=2))
    specs=[(s,k,e) for s in [101,102,103,104,105] for k in SCENARIOS for e in [0,.05]]
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(run,spec) for spec in specs]
        for i,j in enumerate(as_completed(jobs),1):print(f'{i}/40 {j.result()}',flush=True)
    m=pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('*/participant_metrics.csv'))]);assert len(m)==40*48
    m.to_csv(OUT/'participant_metrics.csv',index=False)
    cols=[c for c in m.columns if c not in ['seed','scenario','phase_sd','family','subject_id']]
    means=m.groupby(['seed','scenario','phase_sd','family'])[cols].mean().reset_index()
    means.to_csv(OUT/'simulation_means.csv',index=False)
    means.groupby(['scenario','phase_sd','family'])[cols].agg(['mean','min','max']).to_csv(OUT/'summary.csv')
    (OUT/'run_complete.json').write_text(json.dumps(dict(completed=now(),scenarios=40,model_fits=960,participants_per_scenario=24),indent=2))
    print(means.groupby(['scenario','phase_sd','family'])[['context_gain','D','cpi20_penalty','residual_mse_gain']].mean().to_string(),flush=True)

if __name__=='__main__':main()
