const sessions={}, notice=document.getElementById('notice');
function state(s){notice.textContent=s}
const ready=()=>state(navigator.serviceWorker?.controller?'Offline files ready':'Reload online to finish offline setup');
if('serviceWorker' in navigator){
 navigator.serviceWorker.register('./agri-sw.js').then(reg=>{
   reg.installing?.addEventListener('statechange',e=>{if(e.target.state==='redundant')state('Cache failed. Check storage and reload online')});
   navigator.serviceWorker.ready.then(ready);
 }).catch(()=>state('Offline storage unavailable'));
 navigator.serviceWorker.addEventListener('controllerchange',ready);
}else state('Offline storage unavailable');
async function loadModel(mode){
 ort.env.wasm.numThreads=1;
 ort.env.wasm.wasmPaths=new URL('./',document.baseURI).href;
 const r=await fetch('./assets/models/'+mode+'.onnx');
 if(!r.ok)throw Error('Model unavailable');
 const reader=r.body.getReader(),chunks=[];let size=0;
 while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);size+=value.length;state(mode+' '+(size/1048576).toFixed(1)+' MB')}
 state('Initializing '+mode);
 return ort.InferenceSession.create(await new Blob(chunks).arrayBuffer(),{executionProviders:['wasm']});
}
window.edgePredict=async(mode,x)=>{
 try{const s=await(sessions[mode]??=loadModel(mode));const out=await s.run({image:new ort.Tensor('float32',x,[1,3,224,224])});return out.logits.data}
 catch(e){delete sessions[mode];throw e}finally{ready()}
};
