from pathlib import Path
import re
from urllib.parse import urljoin
import requests
url='https://researchdata.bath.ac.uk/1425/'
r=requests.get(url,timeout=60);r.raise_for_status()
links=sorted(set(urljoin(url,h) for h in re.findall(r'href=["\']([^"\']+)["\']',r.text) if re.search(r'/AB[0-9]+\.zip$',h)))
assert len(links)==21, f"Expected 21 participant archives; found {len(links)}. Inspect the original version 3 release before proceeding."
p=Path(__file__).resolve().parent/'data/external_candidate_audit_20261213';p.mkdir(parents=True,exist_ok=True)
(p/'bliss.txt').write_text('\n'.join(links),encoding='utf-8')
print('Saved 21 original-source archive URLs; no recordings downloaded.')
