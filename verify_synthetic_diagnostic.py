"""Ground-truth checks, aggregate recalculation and first-seed model replay."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import run_synthetic_diagnostic_check as sim

def main():
    original=sim.OUT
    for p,h in json.loads((original/'input_signature.json').read_text()).items():assert sim.digest(sim.ROOT/p)==h
    files=sorted(original.glob('*/participant_metrics.csv'));assert len(files)==40
    for f in files:
        stamp=json.loads((f.parent/'complete.json').read_text());assert sim.digest(f)==stamp['sha256']
        seed,scenario,sd=stamp['seed'],stamp['scenario'],stamp['phase_sd']
        m,g,noise,sx,sr,jitter=sim.generate(seed)
        truth=pd.read_csv(f.parent/'ground_truth.csv.gz',float_precision='round_trip')
        beta=sim.SCENARIOS[scenario][0]
        np.testing.assert_allclose(truth.target,g+beta*m.R.to_numpy()+noise,atol=1e-12,rtol=0)
        np.testing.assert_allclose(truth.residual,beta*m.R,atol=1e-12,rtol=0)
        np.testing.assert_allclose(truth.phase_measured,np.mod(m.phase+sd*jitter,1),atol=1e-12,rtol=0)
    m=pd.concat([pd.read_csv(f,float_precision='round_trip') for f in files])
    columns=[c for c in m if c not in ['seed','scenario','phase_sd','family','subject_id']]
    recalculated=m.groupby(['seed','scenario','phase_sd','family'])[columns].mean().sort_index()
    saved=pd.read_csv(original/'simulation_means.csv').set_index(['seed','scenario','phase_sd','family']).sort_index()
    np.testing.assert_allclose(recalculated,saved,atol=1e-12,rtol=0)
    sim.OUT=original/'verification_replay';sim.OUT.mkdir(exist_ok=True)
    for scenario in sim.SCENARIOS:
        for sd in [0,.05]:
            sim.run((101,scenario,sd))
            name=f'101_{scenario}_{sd:.2f}/participant_metrics.csv'
            a=pd.read_csv(original/name);b=pd.read_csv(sim.OUT/name)
            pd.testing.assert_frame_equal(a,b,check_exact=True)
    result=dict(status='passed',ground_truth_scenarios=40,aggregate_model_scenarios=80,
        replayed_simulation_scenarios=8,replayed_model_fits=192,
        replay_scope='All mechanism and phase-error combinations for seed 101; other seeds checked for truth and aggregate consistency.')
    (original/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
