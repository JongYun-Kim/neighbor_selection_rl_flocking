// Functional tests with native gzip decoding; mocked canvas is not a browser render.
const fs=require('fs'),vm=require('vm'),assert=require('assert'),path=require('path'),crypto=require('crypto');
const manifest=process.argv[2],data=JSON.parse(fs.readFileSync(manifest,'utf8')),directory=path.dirname(manifest);
const explanationManifest=JSON.parse(fs.readFileSync(path.join(directory,'explanation_manifest.json'),'utf8'));
const proof=JSON.parse(fs.readFileSync(path.join(directory,'DENSE_DISPLAY_VERIFICATION.json'),'utf8'));
class Element{
 constructor(id){this.id=id;this.value='';this.listeners={};this.options=[];this.textContent='';this._html='';this.disabled=false;this.hidden=false;this.attributes={};}
 add(o){this.options.push(o);if(this.options.length===1)this.value=String(o.value)}
 addEventListener(k,fn){this.listeners[k]=fn}
 setAttribute(k,v){this.attributes[k]=v}
 get innerHTML(){return this._html}
 set innerHTML(v){this._html=v;if(v===''){this.options=[];this.value=''}}
 getBoundingClientRect(){return {width:550,height:this.id==='diagnostic'?115:550,left:0,top:0}}
 getContext(){return new Proxy({},{get:()=>()=>{},set:()=>true})}
 scrollIntoView(){this.scrolled=true}
 focus(){this.focused=true}
}
const els={};for(const key of ['method','objective','case','agent','time','scene','local','play','coverage','meta','summary','raw','horizon','onset','stamp','zoom','neighbors','status','agents','diagnostic','speed','start','player','empty','selected-setting','section-anchor','prev','next','time-input','rule-title','rule-summary','rule-facts','rule-legend','rule-note','probe','probe-detail','evidence-head','evidence','rule-event','event-note'])els[key]=new Element(key);
els.speed.value='1';els.zoom.value='all';els.objective.value='tc_seconds';let scheduled=[];
const links=Object.values(data.views).map(v=>{const link=new Element('link');link.dataset={replayPolicy:v.policy,replayObjective:v.objective};return link});
const context={
 document:{getElementById(id){
  if(id==='trajectory-data')return {textContent:JSON.stringify(data)};
  if(id==='trajectory-explanation-data')return {textContent:JSON.stringify(explanationManifest)};
  if(id.startsWith('trajectory-explanation-')){const item=explanationManifest.cases[id.slice('trajectory-explanation-'.length)];return {textContent:fs.readFileSync(path.join(directory,item.path)).toString('base64')}}
  if(id.startsWith('trajectory-series-')){const item=data.cases.find(c=>c.id===id.slice('trajectory-series-'.length));return {textContent:fs.readFileSync(path.join(directory,item.series_path)).toString('base64')}}
  return els[id.replace('tr-','')];
 },querySelectorAll:()=>links},
 Option:class{constructor(t,v){this.text=t;this.value=v}},ResizeObserver:class{observe(){}},window:{devicePixelRatio:1},
 performance:{now:()=>0},requestAnimationFrame:cb=>scheduled.push(cb),DecompressionStream,Blob,Response,atob,
};
vm.createContext(context);
vm.runInContext(fs.readFileSync(path.join(__dirname,'trajectory_codec.js'),'utf8'),context);
vm.runInContext(fs.readFileSync(path.join(__dirname,'trajectory_selection_geometry.js'),'utf8'),context);
vm.runInContext(fs.readFileSync(path.join(__dirname,'trajectory_selection_explanation.js'),'utf8'),context);
const load=context.loadTrajectorySeries;
function checkNeighbors(item,frame,ego){
 const ids=Array.from({length:20},(_,i)=>i).filter(i=>item.neighbors[frame][ego]&(1<<i));
 if(frame!==6000){assert(els.neighbors.textContent.includes(`선택 ${ids.length}명:`));assert(els.neighbors.textContent.includes(ids.length?ids.join(', '):'없음'));}
 else assert(els.neighbors.textContent.includes('다음 제어의 이웃 선택 없음'));
}
(async()=>{
 assert.equal(crypto.createHash('sha256').update(fs.readFileSync(manifest)).digest('hex'),proof.manifest_sha256);
 for(const item of data.cases){
  const series=await load(item.id);assert.equal(series.steps.length,6001);assert(series.steps.every((step,i)=>step===i));
  for(const key of Object.keys(proof.decoded_array_sha256[item.id])){
   let values=Array.from(series[key].flat(2));
   if(key==='band')values=values.map(v=>v===null?-1:v);
   const Type=key==='neighbors'?Uint32Array:['components','conditions'].includes(key)?Uint8Array:Float64Array;
   const hash=crypto.createHash('sha256').update(Buffer.from(new Type(values).buffer)).digest('hex');
   assert.equal(hash,proof.decoded_array_sha256[item.id][key],item.id+' '+key);
  }
 }
 console.log(`PASS: JavaScript gzip/codec arrays match every raw-data audit hash for ${data.cases.length} episodes / ${data.cases.length*6001} native frames.`);
 vm.runInContext(fs.readFileSync(process.argv[3],'utf8'),context);
 let populated=0,empty=0,examples=0;
 for(const view of Object.values(data.views)){
  els.method.value=view.policy;els.objective.value=view.objective;await els.objective.listeners.change();
  if(view.no_candidate){empty++;assert(els.player.hidden);assert(!els.empty.hidden);assert(els.case.disabled);assert.equal(els.case.options.length,0);assert.equal(els.meta.innerHTML,'');assert(els.empty.textContent.includes('선정되지'));continue;}
  populated++;assert(!els.player.hidden);assert(els.empty.hidden);assert(!els.case.disabled);assert.equal(els.case.options.length,view.refs.length);assert(els['selected-setting'].innerHTML.includes(view.arm));
  assert(els['selected-setting'].innerHTML.includes(`최종 성공 ${view.n_success}/500`));
  for(const ref of view.refs){
   const metadata=data.cases.find(c=>c.id===ref.id),item={...metadata,...await load(metadata.id)};assert.equal(item.arm,view.arm);
   els.case.value=item.id;await els.case.listeners.change();assert(els.meta.innerHTML.includes(ref.label));assert(els.meta.innerHTML.includes(view.arm));
   assert(els['rule-title'].textContent.length>0);assert(els['rule-summary'].textContent.length>0);assert.equal(els.probe.options.length,19);
   if(item.id==='dense_motion_salience_eedceba16b_s1903'){assert(!els['rule-event'].disabled);els['rule-event'].listeners.click();assert.equal(Number(els.time.value),69);assert.equal(Number(els.agent.value),7);assert(els['rule-title'].textContent.includes('한 이웃에 집중'));}
   if(item.id==='dense_motion_salience_eedceba16b_s1684'){assert(els['rule-event'].disabled);assert(els['event-note'].textContent.includes('0회'));}
   const egoBefore=els.agent.value;els.probe.value=egoBefore==='3'?'4':'3';els.probe.listeners.change();assert.equal(els.agent.value,egoBefore);assert(els['probe-detail'].innerHTML.includes('비교 후보 '+els.probe.value));
   els.horizon.value='full';els.horizon.listeners.change();assert.equal(Number(els.time.max),6000);assert.equal(Number(els['time-input'].max),600);
   for(const frame of [0,1,7,123,6000])for(const ego of [0,19]){
    els.time.value=String(frame);els.time.listeners.input();els.agent.value=String(ego);els.agent.listeners.change();checkNeighbors(item,frame,ego);
    assert(els.stamp.textContent.startsWith((frame/10).toFixed(1)+'초'));
   }
   els.start.listeners.click();assert.equal(Number(els.time.value),0);assert(els.prev.disabled);els.prev.listeners.click();assert.equal(Number(els.time.value),0);
   els.next.listeners.click();assert.equal(Number(els.time.value),1);assert(els.stamp.textContent.startsWith('0.1초'));checkNeighbors(item,1,19);
   els['time-input'].value='12.3';els['time-input'].listeners.keydown({key:'Enter',preventDefault(){}});assert.equal(Number(els.time.value),123);
   els.prev.listeners.click();assert.equal(Number(els.time.value),122);els.next.listeners.click();assert.equal(Number(els.time.value),123);
   els['time-input'].value='12.34';els['time-input'].listeners.change();assert.equal(Number(els.time.value),123);assert.equal(els['time-input'].value,'12.3');
   els['time-input'].value='999';els['time-input'].listeners.change();assert.equal(Number(els.time.value),6000);assert(els.next.disabled);els.next.listeners.click();assert.equal(Number(els.time.value),6000);
   els['time-input'].value='';els['time-input'].listeners.change();assert.equal(Number(els.time.value),6000);
   els['time-input'].value='-1';els['time-input'].listeners.change();assert.equal(Number(els.time.value),0);
   els.speed.value='0.25';els.play.listeners.click();assert.equal(els.play.textContent,'일시정지');scheduled.shift()(400);assert.equal(Number(els.time.value),1);els.play.listeners.click();scheduled=[];
   if(item.success){els.onset.listeners.click();assert(Math.abs(Number(els.time.value)/10-item.tc)<1e-7);els.horizon.value='onset';els.horizon.listeners.change();assert.equal(Number(els.time.max),Math.min(6000,Math.round((item.detect+20)*10)));}
   examples++;
  }
 }
 for(const link of links){await link.listeners.click();assert.equal(els.method.value,link.dataset.replayPolicy);assert.equal(els.objective.value,link.dataset.replayObjective);assert(els['section-anchor'].scrolled);let prevented=false;await link.listeners.keydown({key:'Enter',preventDefault(){prevented=true}});assert(prevented);}
 // Simulate slow loads completing out of order or after an empty view was chosen.
 const pending=[];context.loadTrajectorySeries=id=>new Promise((resolve,reject)=>pending.push({id,resolve,reject}));
 const normal=Object.values(data.views).filter(v=>!v.no_candidate),none=Object.values(data.views).find(v=>v.no_candidate);
 const change=v=>{els.method.value=v.policy;els.objective.value=v.objective;return els.objective.listeners.change()};
 const first=change(normal[0]);assert(els.player.hidden);assert(els.empty.textContent.includes('불러오는'));
 const second=change(normal[10]);assert(pending.length===2);
 pending[1].resolve(await load(pending[1].id));await second;const secondMeta=els.meta.innerHTML;
 pending[0].resolve(await load(pending[0].id));await first;assert.equal(els.meta.innerHTML,secondMeta);
 const third=change(normal[20]);await change(none);pending[2].resolve(await load(pending[2].id));await third;assert(els.player.hidden);assert(els.empty.textContent.includes('선정되지'));
 const bad=change(normal[30]);pending[3].reject(new Error('검증용 읽기 오류'));await bad;assert(els.player.hidden);assert(els.empty.textContent.includes('검증용 읽기 오류'));
 context.loadTrajectorySeries=load;await change(normal[30]);assert(!els.player.hidden);
 console.log(`PASS: ${populated} populated / ${empty} empty cells; ${examples} case references; 0.1 s controls, time entry/clamping, 0.25× playback, exact onset, ${links.length} chart links, loading races and errors. Mock DOM/canvas only.`);
})().catch(error=>{console.error(error);process.exitCode=1});
