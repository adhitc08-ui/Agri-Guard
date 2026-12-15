from pathlib import Path
import json,hashlib,shutil,zipfile
web=Path("build/web")
dest=Path("../huggingface-static")
assert (web/"main.dart.js").is_file()
dest.mkdir(exist_ok=True)
files={}
for p in web.rglob("*"):
 if not p.is_file() or p.suffix in [".map",".stamp"] or p.name in ["flutter_service_worker.js","flutter.js",".last_build_id"]:continue
 name=p.relative_to(web).as_posix()
 if "skwasm" in name:continue
 b=p.read_bytes()
 if name=="index.html":b=b.replace(b'A new Flutter project.',b'Offline crop and pest scanning with AgriGuard.').replace(b'base href="/"',b'base href="./"')
 if name=='flutter_bootstrap.js':b=b.rsplit(b'_flutter.loader.load({',1)[0]+b'_flutter.loader.load({});'
 files[name]=b
for name in ['README.md','NOTICE.txt']:
 files[name]=(dest/name).read_bytes()
version=hashlib.sha256(b''.join(k.encode()+hashlib.sha256(v).digest() for k,v in sorted(files.items()))).hexdigest()[:16]
assets=['./'+k for k in files if k not in ['README.md','NOTICE.txt']]
files['agri-sw.js']=("const cacheName='agri-"+version+"', urls="+json.dumps(assets)+";"+"""
self.addEventListener('install',e=>e.waitUntil((async()=>{
 const cache=await caches.open(cacheName);
 for(let i=0;i<urls.length;i+=4)await cache.addAll(urls.slice(i,i+4).map(u=>new Request(u,{cache:'reload'})));
})()));
self.addEventListener('activate',e=>e.waitUntil((async()=>{
 for(const k of await caches.keys())if(k.startsWith('agri-')&&k!==cacheName)await caches.delete(k);
 await clients.claim()
})()));
self.addEventListener('fetch',e=>{
 const url=new URL(e.request.url);
 if(e.request.method!=='GET'||url.origin!==location.origin)return;
 e.respondWith((async()=>{
 const c=await caches.open(cacheName);
 const r=await c.match(e.request.mode==='navigate'?'./index.html':e.request,{ignoreSearch:true,ignoreVary:true});
 return r||fetch(e.request)
 })())
});
""").encode()
with zipfile.ZipFile('../AgriGuard-static-deployment.zip','w',8) as z:
 for k,v in files.items():
  p=dest/k;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(v);z.writestr(k,v)
print(len(files),version,max(map(len,files.values())))
