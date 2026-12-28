const cdn='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/'
importScripts(cdn+'ort.wasm.min.js')
ort.env.wasm.numThreads=1
ort.env.wasm.wasmPaths=cdn
const base='https://huggingface.co/Asw02/nemotron-3.5-asr-german-sermons/resolve/5b726a84a2b408f28c60fd744f134b676945ebd0/int8/'
const net={}, blank=13087
let filter,pieces,buf,last,frames,n,ctx,beam
const f32=(dims,data)=>new ort.Tensor('float32',data||new Float32Array(dims.reduce((a,b)=>a*b)),dims)
const i64=x=>new ort.Tensor('int64',BigInt64Array.of(BigInt(x)),[1])
const i32=(x,dims)=>new ort.Tensor('int32',Int32Array.of(x),dims)
async function load(){
 filter=await (await fetch('frontend.json')).json()
 pieces=await (await fetch('pieces.json')).json()
 for(const name of ['encoder','decoder','joiner']){
  const url=base+name+'.int8.onnx'
  postMessage({status:'Lade '+name+' …'})
  const cache=await caches.open('predigt-v7').catch(()=>null)
  const hit=cache&&await cache.match(url)
  const response=hit||await fetch(url,{credentials:'omit'})
  if(!response.ok)throw Error('Modell-Download '+response.status)
  if(cache&&!hit)cache.put(url,response.clone()).catch(()=>{})
  const data=new Uint8Array(await response.arrayBuffer())
  postMessage({status:'Initialisiere '+name+' …'})
  net[name]=await ort.InferenceSession.create(data,{executionProviders:['wasm'],enableCpuMemArena:false})
 }
 postMessage({ready:true})
}
const cos=Array.from({length:256},(_,i)=>Math.cos(-i*Math.PI/256))
const sin=Array.from({length:256},(_,i)=>Math.sin(-i*Math.PI/256))
const rev=Array.from({length:512},(_,i)=>parseInt(i.toString(2).padStart(9,'0').split('').reverse().join(''),2))
function features(){
 const re=new Float64Array(512),im=new Float64Array(512),a=new Float32Array(128*65)
 for(let t=0;t<65;t++){
  for(let i=0;i<512;i++)re[rev[i]]=Math.fround(buf[t*160+i]*filter.window[i])
  im.fill(0)
  for(let h=1;h<512;h*=2)for(let start=0;start<512;start+=2*h)for(let j=0;j<h;j++){
   const k=j*256/h,u=start+j,v=u+h,x=re[v]*cos[k]-im[v]*sin[k],y=re[v]*sin[k]+im[v]*cos[k]
   re[v]=re[u]-x;im[v]=im[u]-y;re[u]+=x;im[u]+=y
  }
  for(let i=0;i<=256;i++)re[i]=Math.fround(re[i]**2+im[i]**2)
  for(let m=0;m<128;m++){
   let p=0
   for(const [i,w] of filter.mel[m])p+=re[i]*w
   a[m*65+t]=Math.log(p+2**-24)
  }
 }
 return f32([1,128,65],a)
}
async function predict(token,h,c){
 return net.decoder.run({targets:i32(token,[1,1]),target_length:i32(1,[1]),'states.1':h,'onnx::Slice_3':c})
}
async function reset(){
 buf=new Float32Array(256);last=0;n=0;frames=0
 ctx={cache_last_channel:f32([1,24,56,1024]),cache_last_time:f32([1,24,1024,8]),cache_last_channel_len:i64(0)}
 beam=[{ids:[],score:0,state:await predict(blank,f32([2,1,640]),f32([2,1,640]))}]
}
function trim(items){
 items.sort((a,b)=>b.score-a.score)
 return items.slice(0,3).filter(x=>x.score>=items[0].score-4)
}
async function decode(frame){
 let active=beam,done=new Map(),best=-Infinity
 for(let depth=0;depth<=10&&active.length;depth++){
  const more=[]
  for(const path of active){
   if(!path.state)path.state=await predict(path.ids.at(-1),path.parent.states,path.parent['162'])
   const result=await net.joiner.run({encoder_outputs:frame,decoder_outputs:path.state.outputs})
   const a=result.outputs.data
   a[blank]-=.35
   let max=-Infinity,sum=0
   for(let i=0;i<a.length;i++)max=Math.max(max,a[i])
   for(let i=0;i<a.length;i++)sum+=Math.exp(a[i]-max)
   const z=path.score-Math.log(sum),v=z+a[blank]-max,key=path.ids.join(',')
   const old=done.get(key)?.score??-Infinity
   const score=Math.max(v,old)+Math.log1p(Math.exp(-Math.abs(v-old)))
   done.set(key,{ids:path.ids,state:path.state,score});best=Math.max(best,score)
   if(depth===10||z<best-4)continue
   const candidates=[]
   for(let i=0;i<blank;i++)if(z+a[i]-max>=Math.max(z,best)-4)candidates.push(i)
   candidates.sort((i,j)=>a[j]-a[i])
   for(const i of candidates.slice(0,3))more.push({ids:[...path.ids,i],score:z+a[i]-max,parent:path.state})
  }
  active=trim(more.filter(p=>p.score>=best-4))
 }
 beam=trim([...done.values()])
}
async function feed(x,final){
 n+=x.length
 const b=new Float32Array(buf.length+x.length+(final?10816:0))
 b.set(buf)
 for(let i=0;i<x.length+(final?1:0);i++){
  const v=x[i]||0;b[buf.length+i]=v-Math.fround(Math.fround(.97)*last);last=v
 }
 buf=b
 const limit=Math.max(1,Math.floor((Math.floor(n/160)+57)/56))
 while(buf.length>=10752&&(!final||frames<limit)){
  const r=await net.encoder.run({...ctx,audio_signal:features(),length:i64(65),prompt_index:i64(9)})
  ctx={cache_last_channel:r.cache_last_channel_next,cache_last_time:r.cache_last_time_next,cache_last_channel_len:r.cache_last_channel_next_len}
  for(let j=0;j<7;j++){
   const x=new Float32Array(1024)
   for(let i=0;i<1024;i++)x[i]=r.outputs.data[i*7+j]
   await decode(f32([1,1024,1],x))
  }
  frames++;buf=buf.slice(8960)
 }
 const text=beam[0].ids.map(i=>pieces[i]).join('').replace(/▁/g,' ').replace(/<[a-z]{2,3}[-_][A-Za-z]+>/g,'').trim()
 postMessage({text,seconds:n/16000,final})
 if(final){beam=null;buf=null;ctx=null}
}
let queue=Promise.resolve()
onmessage=({data})=>{
 queue=queue.then(async()=>{
  if(data==='load')return load()
  if(data==='start'){await reset();postMessage({started:true});return}
  return feed(data==='end'?new Float32Array():data,data==='end')
 }).catch(e=>{console.error(e);postMessage({error:String(e)})})
}
