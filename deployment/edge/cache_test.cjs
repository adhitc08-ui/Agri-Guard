let revision="one";
const {chromium,webkit}=require('playwright');
const http=require('http'),fs=require('fs'),path=require('path');
const base=path.resolve('../huggingface-static');
const server=http.createServer((req,res)=>{
 if(req.url.includes('agri-sw.js')){res.setHeader('Content-Type','application/javascript');res.end(fs.readFileSync(base+'/agri-sw.js','utf8').replace('agri-','agri-'+revision));return}
 if(req.url.includes('disease.onnx')&&revision==='bad'){res.writeHead(503);res.end();return}
 const file=path.resolve(base,decodeURIComponent(req.url.split('?')[0].replace(/^\/app\//,''))||'index.html');
 if(!file.startsWith(base+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404);res.end();return}
 res.setHeader('Content-Type',({'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.wasm':'application/wasm','.json':'application/json','.png':'image/png'})[path.extname(file)]||'application/octet-stream');
 fs.createReadStream(file).pipe(res)
});
server.listen(8185,'127.0.0.1',async()=>{
const browser=await chromium.launch({channel:'chrome'});
try{
 const ctx=await browser.newContext();const p=await ctx.newPage();
 await p.goto('http://127.0.0.1:8185/app/');await p.waitForFunction(()=>!!navigator.serviceWorker.controller);
 for(const rev of ['bad','two']){
 revision=rev;
 await p.evaluate(async()=>{const r=await navigator.serviceWorker.ready;await r.update()});
 await p.waitForTimeout(3500);
 console.log(rev,await p.evaluate(async()=>[!!(await navigator.serviceWorker.ready).waiting,await caches.keys()]));
 }
 await p.close();const q=await ctx.newPage();await q.goto('http://127.0.0.1:8185/app/');await q.waitForTimeout(2000);
 console.log('active',await q.evaluate(()=>caches.keys()))
}finally{await browser.close();server.close()}
});
