"""Resume complete raw/target member downloads; exclude derived feature tables."""
from pathlib import Path
import argparse,json,hashlib,zipfile,zlib,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from audit_bliss_candidate import RemoteZip,OUT

ROOT=Path(__file__).resolve().parent
DEST=ROOT/'data/raw/bliss'
SUFFIXES=('_Analog_raw.csv','_Force_Motion_raw.csv','_Body_Motion_processed.csv')

def fetch(spec):
    url,info=spec;name=info['name'];p=(DEST/name).resolve()
    if not p.is_relative_to(DEST.resolve()):raise ValueError('Unsafe archive path')
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        b=p.read_bytes()
        if len(b)==info['bytes'] and f'{zlib.crc32(b)&0xffffffff:08x}'==info['crc32']:
            return dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),cached=True)
        raise ValueError(f'Existing file failed CRC: {name}')
    for attempt in range(3):
        try:
            with zipfile.ZipFile(RemoteZip(url)) as z:
                with z.open(name) as f:
                    chunks=[]
                    while chunk:=f.read(1024*1024):chunks.append(chunk)
                    b=b''.join(chunks)
            if len(b)!=info['bytes'] or f'{zlib.crc32(b)&0xffffffff:08x}'!=info['crc32']:raise ValueError('CRC mismatch')
            temp=p.with_suffix(p.suffix+'.part');temp.write_bytes(b);temp.replace(p)
            return dict(name=name,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),cached=False)
        except Exception:
            if attempt==2:raise
            time.sleep(1+attempt)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--all',action='store_true');parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    inventory=json.loads((OUT/'bliss_zip_inventory.json').read_text())
    chosen=[a for a in inventory['archives'] if args.all or a['url'].endswith('/AB2930.zip')]
    jobs=[(a['url'],f) for a in chosen for f in a['files'] if f['name'].endswith(SUFFIXES)]
    DEST.mkdir(parents=True,exist_ok=True);scope='all' if args.all else 'development'
    results=[];errors=[];start=time.monotonic()
    print(json.dumps(dict(scope=scope,participants=len(chosen),files=len(jobs),compressed_bytes=sum(i['compressed_bytes'] for _,i in jobs))),flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(fetch,j):j for j in jobs}
        for i,f in enumerate(as_completed(futures),1):
            try:results.append(f.result())
            except Exception as e:errors.append(dict(name=futures[f][1]['name'],error=str(e)))
            status=dict(scope=scope,completed=len(results),failed=len(errors),total=len(jobs),elapsed_seconds=round(time.monotonic()-start,1))
            (DEST/(scope+'_progress.json')).write_text(json.dumps(status,indent=2))
            if i%10==0 or i==len(jobs):print(json.dumps(status),flush=True)
    (DEST/(scope+'_manifest.json')).write_text(json.dumps(dict(results=sorted(results,key=lambda r:r['name']),errors=errors),indent=2))
    if errors:raise SystemExit('Some downloads failed; inspect manifest and rerun to resume.')

if __name__=='__main__':main()
