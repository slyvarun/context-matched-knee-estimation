"""Strict subject/trial join over file inventories. Never infer a missing match."""
import json,re
from pathlib import Path

ROOT=Path(__file__).resolve().parent
KINDS={'analog':'_Analog_raw.csv','force':'_Force_Motion_raw.csv','body':'_Body_Motion_processed.csv'}

def join_inventory(archives):
    trials={}
    for archive in archives:
        for f in archive['files']:
            kind=next((k for k,s in KINDS.items() if f['name'].endswith(s)),None)
            if kind is None:continue
            match=re.fullmatch(r'(AB\d+)_Trial_(\d+)'+re.escape(KINDS[kind]),Path(f['name']).name)
            if not match:raise ValueError('Unrecognized trial filename: '+f['name'])
            participant,trial=match.groups();key=f'{participant}:{int(trial):04d}'
            row=trials.setdefault(key,dict(trial_key=key,participant=participant,files={}))
            if kind in row['files']:raise ValueError(f'Duplicate {kind} for {key}')
            row['files'][kind]=dict(url=archive['url'],**f)
    for row in trials.values():
        row['missing']=sorted(set(KINDS)-set(row['files']))
        row['eligible_inventory']=not row['missing']
        row['role']='development' if row['participant']=='AB2930' else 'locked_evaluation'
    return [trials[k] for k in sorted(trials)]

def main():
    directory=ROOT/'data/external_candidate_audit_20261213'
    source=json.loads((directory/'bliss_zip_inventory.json').read_text())
    rows=join_inventory(source['archives'])
    output=dict(trials=rows,total=len(rows),complete=sum(r['eligible_inventory'] for r in rows),unmatched=[r['trial_key'] for r in rows if not r['eligible_inventory']],note='Inventory eligibility only. Signal validity and acquisition timing remain separate gates.')
    (directory/'bliss_keyed_trial_manifest.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!='trials'}))

if __name__=='__main__':main()
