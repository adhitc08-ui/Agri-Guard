const {chromium,webkit}=require('playwright');
const http=require('http'),fs=require('fs'),path=require('path');
const base=path.resolve('../huggingface-static');
const server=http.createServer((req,res)=>{
 const file=path.resolve(base,decodeURIComponent(req.url.split('?')[0].replace(/^\/app\//,''))||'index.html');
 if(!file.startsWith(base+path.sep)||!fs.existsSync(file)||!fs.statSync(file).isFile()){res.writeHead(404);res.end();return}
 res.setHeader('Content-Type',({'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.wasm':'application/wasm','.json':'application/json','.png':'image/png'})[path.extname(file)]||'application/octet-stream');
 fs.createReadStream(file).pipe(res)
});
server.listen(8185,'127.0.0.1',async()=>{
for(const engine of [chromium,webkit]){
 let browser;
 try{
 browser=await engine.launch(engine===chromium?{channel:'chrome'}:{});
 const ctx=await browser.newContext({viewport:{width:390,height:844}});
 const page=await ctx.newPage();
 page.on('pageerror',e=>console.log(String(e).slice(0,140)));
 page.on('response',r=>{if(r.status()>399)console.log(r.status(),r.url().slice(-70))});
 await page.goto('http://127.0.0.1:8185/app/');
 await page.waitForSelector('flutter-view',{state:'attached',timeout:60000});
 await page.waitForFunction(()=>navigator.serviceWorker.controller!=null,null,{timeout:60000});
 const run=()=>page.evaluate(async()=>{
 const rows=[];
 for(const mode of ['pest','disease']){
 const x=new Float32Array(150528);
 let t=performance.now();const y=await edgePredict(mode,x);const cold=performance.now()-t;
 t=performance.now();await edgePredict(mode,x);
 rows.push([mode,y.length,cold,performance.now()-t,Math.max(...y)]);
 }return rows});
 console.log(engine.name(),await run());
 await ctx.setOffline(true);await page.reload({waitUntil:'domcontentloaded'});
 await page.waitForSelector('flutter-view',{state:'attached'});
 console.log('offline',await run());
 await page.waitForTimeout(2500);
 const click=async(x,y)=>{await page.mouse.click(x,y);await page.waitForTimeout(800)};
 await click(143,797);
 await page.waitForTimeout(1500);
 const samples=JSON.parse(fs.readFileSync('../../backend/tests/results.json','utf8'));
 for(const kind of ['disease-20','pest-2']){
 if(kind=='pest-2'){await click(21,28);await click(162,596);await click(160,100);await click(166,148);await page.screenshot({path:'../'+engine.name()+'mode.png'})}
 const chooser=page.waitForEvent('filechooser',{timeout:16000});
 await click(150,550);
 await (await chooser).setFiles(samples.find(r=>r.test_id==='sample-'+kind).image_path);
 await page.waitForTimeout(1300);
 await page.screenshot({path:'../'+engine.name()+kind+'pre.png'});
 await click(177,552);await page.waitForTimeout(4200);
 await page.screenshot({path:'../'+engine.name()+kind+'.png'});
 console.log(engine.name(),await page.evaluate(()=>Object.keys(localStorage).map(k=>[k,localStorage[k].slice(0,190)])));
 }
 await page.reload();await page.waitForTimeout(3500);await click(240,800);
 await page.screenshot({path:'../'+engine.name()+'reports.png'});
 }catch(e){console.log(engine.name(),String(e).slice(0,350));process.exitCode=1}
 finally{if(browser)await browser.close()}
}
server.close();
});

