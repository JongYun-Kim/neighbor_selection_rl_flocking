// Functional DOM/canvas harness. This does not claim visual rendering coverage.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
class Element{constructor(id){this.id=id;this.value='';this.listeners={};this.options=[];this.textContent='';this._html='';this.width=550;this.height=550;this.disabled=false;}add(o){this.options.push(o);if(this.options.length===1)this.value=String(o.value)}addEventListener(k,fn){this.listeners[k]=fn}get innerHTML(){return this._html}set innerHTML(v){this._html=v;if(v===''){this.options=[];this.value=''}}getBoundingClientRect(){return {width:550,height:this.id==='diagnostic'?115:550,left:0,top:0}}getContext(){return new Proxy({},{get:()=>()=>{},set:()=>true})}}
const els={};for(const key of ['method','case','agent','time','scene','local','play','coverage','meta','summary','raw','horizon','onset','stamp','zoom','neighbors','status','agents','diagnostic','speed','start'])els[key]=new Element(key);
els.speed.value='20';els.zoom.value='all';let scheduled=[];
const context={document:{getElementById:id=>id==='trajectory-data'?{textContent:JSON.stringify(data)}:els[id.replace('tr-','')]},Option:class{constructor(t,v){this.text=t;this.value=v}},ResizeObserver:class{observe(){}},window:{devicePixelRatio:1},performance:{now:()=>0},requestAnimationFrame:cb=>scheduled.push(cb)};
vm.createContext(context);vm.runInContext(fs.readFileSync(process.argv[3],'utf8'),context);
let count=0;for(const [policy,coverage] of Object.entries(data.coverage)){
 els.method.value=policy;els.method.listeners.change();assert.equal(els.case.options.length,coverage.n_cases);
 for(const item of data.cases.filter(c=>c.policy===policy)){
  els.case.value=item.id;els.case.listeners.change();assert(els.meta.innerHTML.includes(item.arm));assert.equal(els.onset.disabled,!item.success);
  els.horizon.value='full';els.horizon.listeners.change();assert.equal(Number(els.time.max),item.steps.length-1);
  for(const frame of [0,Math.min(100,item.steps.length-1),item.steps.length-1])for(const ego of [0,19]){
   els.time.value=String(frame);els.time.listeners.input();els.agent.value=String(ego);els.agent.listeners.change();
   const ids=Array.from({length:20},(_,i)=>i).filter(i=>item.neighbors[frame][ego]&(1<<i));
   if(item.steps[frame]!==6000){assert(els.neighbors.textContent.includes(`선택 ${ids.length}명:`));assert(els.neighbors.textContent.includes(ids.length?ids.join(', '):'없음'));}
   else assert(els.neighbors.textContent.includes('다음 제어의 이웃 선택 없음'));
   assert(els.status.innerHTML.includes(item.phi[frame].toFixed(4)));
  }
  els.start.listeners.click();assert.equal(Number(els.time.value),0);
  els.play.listeners.click();assert.equal(els.play.textContent,'일시정지');scheduled.shift()(1000);assert(Number(els.time.value)>0);els.play.listeners.click();assert.equal(els.play.textContent,'재생');scheduled=[];
  if(item.success){els.onset.listeners.click();assert(Math.abs(item.steps[Number(els.time.value)]/10-item.tc)<1e-7)}
  count++;
 }
}
console.log(`PASS: ${count} cases, ${Object.keys(data.coverage).length} methods; case switching, timeline endpoints, agent 0/19 edge mappings, condition values, playback, onset jump. DOM/canvas mock only.`);
