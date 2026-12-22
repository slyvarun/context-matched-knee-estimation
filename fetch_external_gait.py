"""Download the pinned public Schreiber/Moissenet files; verify Figshare MD5."""
from pathlib import Path
import hashlib
import json
import time
import requests

ROOT = Path(__file__).resolve().parent / 'data/raw/schreiber_moissenet'

def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    r = requests.get('https://api.figshare.com/v2/articles/7734767/versions/8', timeout=60)
    r.raise_for_status()
    meta = r.json()
    (ROOT/'figshare_version8.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    records=[]
    for f in meta['files']:
        dest=ROOT/f['name']
        expected=f.get('computed_md5') or f.get('supplied_md5')
        if not dest.exists() or dest.stat().st_size != f['size']:
            temp=dest.with_suffix(dest.suffix+'.part')
            # Restart partial downloads: never append without a verified byte range.
            with requests.get(f['download_url'], stream=True, timeout=(30,120)) as response:
                response.raise_for_status()
                count=0; last=time.monotonic()
                with temp.open('wb') as out:
                    for chunk in response.iter_content(1024*1024):
                        out.write(chunk); count+=len(chunk)
                        if time.monotonic()-last>10:
                            print(f"{f['name']}: {count}/{f['size']} bytes",flush=True)
                            last=time.monotonic()
            assert temp.stat().st_size==f['size'], f['name']
            temp.replace(dest)
        content=dest.read_bytes()
        md5=hashlib.md5(content).hexdigest()
        assert expected and md5==expected, (f['name'],md5,expected)
        records.append(dict(name=f['name'],size=len(content),md5=md5,
                            sha256=hashlib.sha256(content).hexdigest()))
        print('Verified',f['name'],flush=True)
    (ROOT/'download_manifest.json').write_text(json.dumps(records,indent=2),encoding='utf-8')

if __name__=='__main__': main()
