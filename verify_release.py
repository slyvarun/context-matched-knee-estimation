from pathlib import Path
import hashlib,json
r=Path(__file__).resolve().parent
m=json.loads((r/'RELEASE_MANIFEST.json').read_text())
for name,record in m.items():
 p=r/name
 assert p.is_file(),name
 assert p.stat().st_size==record['bytes'],name
 assert hashlib.sha256(p.read_bytes()).hexdigest()==record['sha256'],name
print(f"Verified {len(m)} included files")
