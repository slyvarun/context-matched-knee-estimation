"""Read public ZIP inventories using bounded HTTP ranges; never fit a model."""
from pathlib import Path
import io,json,re,hashlib,time,zipfile
from concurrent.futures import ThreadPoolExecutor
import requests

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data/external_candidate_audit_20261213'

class RemoteZip(io.RawIOBase):
    def __init__(self,url):
        self.url=url;self.pos=0;self.bytes_read=0
        r=requests.get(url,headers={'Range':'bytes=0-0'},stream=True,timeout=30)
        try:
            if r.status_code!=206:raise ValueError(f'Range unsupported: {r.status_code}')
            self.size=int(r.headers['Content-Range'].split('/')[-1])
        finally:r.close()
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if self.pos<0:raise ValueError('Negative seek')
        return self.pos
    def read(self,n=-1):
        if n<0:n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n<=0:return b''
        if n>8*1024*1024:raise ValueError('Read exceeds 8 MiB audit limit')
        start=self.pos;end=start+n-1
        r=requests.get(self.url,headers={'Range':f'bytes={start}-{end}'},timeout=45,stream=True)
        try:
            r.raise_for_status()
            if r.status_code!=206 or not r.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                raise ValueError('Server did not honor requested range')
            data=r.raw.read(n+1)
            if len(data)!=n:raise ValueError('Range length mismatch')
        finally:r.close()
        self.pos+=n;self.bytes_read+=n;return data

def inventory(url):
    remote=RemoteZip(url)
    with zipfile.ZipFile(remote) as z:
        files=[dict(name=i.filename,bytes=i.file_size,compressed_bytes=i.compress_size,crc32=f'{i.CRC:08x}') for i in z.infolist()]
    return dict(url=url,archive_bytes=remote.size,audit_bytes_read=remote.bytes_read,files=files)

def main():
    OUT.mkdir(exist_ok=True)
    html=(OUT/'bliss.txt').read_text(encoding='utf-8')
    urls=sorted(set(re.findall(r'https://researchdata\.bath\.ac\.uk/1425/\d+/AB\d+\.zip',html)))
    assert len(urls)==21,len(urls)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(inventory,urls))
    dest=OUT/'bliss_zip_inventory.json'
    dest.write_text(json.dumps({'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'source':'https://researchdata.bath.ac.uk/1425/','archives':results},indent=2))
    print(json.dumps({'archives':len(results),'archive_bytes':sum(r['archive_bytes'] for r in results),'metadata_bytes_read':sum(r['audit_bytes_read'] for r in results),'files':sum(len(r['files']) for r in results),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}))
    for r in results[:1]:print(json.dumps(r['files'][:15]))

if __name__=='__main__':main()
