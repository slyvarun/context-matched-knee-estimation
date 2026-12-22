"""Download full required recordings using a bounded per-archive range cache."""
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor,as_completed
import io,json,zipfile,zlib,hashlib,time,requests
from audit_bliss_candidate import OUT
from fetch_bliss_recordings import DEST,SUFFIXES

class CachedRemote(io.RawIOBase):
    block=4*1024*1024
    def __init__(self,url,size):
        self.url=url;self.size=size;self.pos=0;self.cache=OrderedDict();self.transferred=0;self.session=requests.Session()
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('Negative seek')
        return self.pos
    def getblock(self,index):
        if index in self.cache:
            self.cache.move_to_end(index);return self.cache[index]
        start=index*self.block;end=min(start+self.block,self.size)-1
        for attempt in range(4):
            try:
                with self.session.get(self.url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=60) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':raise ValueError('Range or archive size mismatch')
                    b=r.raw.read(end-start+2)
                    if len(b)!=end-start+1:raise ValueError('Incomplete range')
                break
            except Exception:
                if attempt==3:raise
                time.sleep(attempt+1)
        self.transferred+=len(b);self.cache[index]=b
        while len(self.cache)>4:self.cache.popitem(last=False)
        return b
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b''
        result=[]
        while n:
            index,offset=divmod(self.pos,self.block);b=self.getblock(index)
            take=min(n,len(b)-offset);result.append(b[offset:offset+take]);self.pos+=take;n-=take
        return b''.join(result)

def archive_job(a):
    participant=Path(a['url']).stem
    records=[];failures=[];start=time.monotonic()
    desired={f['name']:f for f in a['files'] if f['name'].endswith(SUFFIXES)}
    remote=CachedRemote(a['url'],a['archive_bytes'])
    with zipfile.ZipFile(remote) as z:
        for item in sorted((i for i in z.infolist() if i.filename in desired),key=lambda i:i.header_offset):
            spec=desired[item.filename];p=(DEST/item.filename).resolve()
            if not p.is_relative_to(DEST.resolve()):raise ValueError('Unsafe member path')
            try:
                if item.file_size!=spec['bytes'] or f'{item.CRC:08x}'!=spec['crc32']:raise ValueError('Archive changed since pinned inventory')
                if p.exists():b=p.read_bytes();cached=True
                else:
                    b=z.read(item);cached=False
                if len(b)!=spec['bytes'] or f'{zlib.crc32(b)&0xffffffff:08x}'!=spec['crc32']:raise ValueError('CRC mismatch')
                if not cached:
                    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.part');tmp.write_bytes(b);tmp.replace(p)
                records.append(dict(name=item.filename,bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),cached=cached))
            except Exception as e:failures.append(dict(name=item.filename,error=str(e)))
            status=dict(participant=participant,completed=len(records),failed=len(failures),total=len(desired),network_bytes=remote.transferred,seconds=round(time.monotonic()-start,1))
            (DEST/(participant+'_download_progress.json')).write_text(json.dumps(status,indent=2))
        report=dict(participant=participant,results=records,errors=failures,network_bytes=remote.transferred)
        (DEST/(participant+'_download_manifest.json')).write_text(json.dumps(report,indent=2))
    remote.session.close()
    return status

def main():
    DEST.mkdir(parents=True,exist_ok=True)
    inventory=json.loads((OUT/'bliss_zip_inventory.json').read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(archive_job,a):a for a in inventory['archives']}
        outcomes=[]
        for job in as_completed(jobs):
            try:r=job.result()
            except Exception as e:r=dict(participant=Path(jobs[job]['url']).stem,error=str(e))
            outcomes.append(r);print(json.dumps(r),flush=True)
            (DEST/'cohort_download_status.json').write_text(json.dumps(outcomes,indent=2))
    if any(r.get('error') or r.get('failed') for r in outcomes):raise SystemExit('Download errors recorded; rerun resumes verified files.')
    print('All participant recording downloads complete.',flush=True)

if __name__=='__main__':main()
