"""Condition-free rerun of the existing nested diagnostic, preserving originals."""
import numpy as np
import run_phase_robustness as base
from run_matched_phase_accuracy import load_matched as original_load

def load_speed_free():
    m,x,y,c=original_load()
    return m,x,y,np.ones((len(m),1))

base.load_matched=load_speed_free
base.OUT=base.DATA/'review_speed_free_20261220'
base.PLAN=base.ROOT/'docs/bilateral_journal/REVIEWER_EXPERIMENT_AMENDMENT_20261220.md'

if __name__=='__main__':
    base.OUT.mkdir(parents=True,exist_ok=True)
    signature=base.OUT/'wrapper_sha256.txt'
    value=base.digest(__file__)
    if signature.exists(): assert signature.read_text()==value
    else: signature.write_text(value)
    base.main()
