// Functional UI tests; mocked canvas is not a rendered-browser visual test.
const fs=require('fs'),vm=require('vm'),assert=require('assert');
const data=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
class Element{constructor(id){this.id=id;this.value='';this.listeners={};this.options=[];this.textContent='';this._html='';this.disabled=false;this.hidden=false;}add(o){this.options.push(o);if(this.options.length===1)this.value=String(o.value)}addEventListener(k,fn){this.listeners[k]=fn}get innerHTML(){return this._html}set innerHTML(v){this._html=v;if(v===''){this.options=[];this.value=''}}getBoundingClientRect(){return {width:550,height:this.id==='diagnostic'?115:550,left:0,top:0}}getContext(){return new Proxy({},{get:()=>()=>{},set:()=>true})}scrollIntoView(){this.scrolled=true}focus(){this.focused=true}}
const els={};for(const key of ['method','objective','case','agent','time','scene','local','play','coverage','meta','summary','raw','horizon','onset','stamp','zoom','neighbors','status','agents','diagnostic','speed','start','player','empty','selected-setting','section-anchor'])els[key]=new Element(key);
els.speed.value='20';els.zoom.value='all';els.objective.value='tc_seconds';let scheduled=[];
const links=Object.values(data.views).map(v=>{const link=new Element('link');link.dataset={replayPolicy:v.policy,replayObjective:v.objective};return link});
const context={document:{getElementById:id=>id==='trajectory-data'?{textContent:JSON.stringify(data)}:els[id.replace('tr-','')],querySelectorAll:()=>links},Option:class{constructor(t,v){this.text=t;this.value=v}},ResizeObserver:class{observe(){}},window:{devicePixelRatio:1},performance:{now:()=>0},requestAnimationFrame:cb=>scheduled.push(cb)};
vm.createContext(context);vm.runInContext(fs.readFileSync(process.argv[3],'utf8'),context);
let populated=0,empty=0,examples=0;
for(const view of Object.values(data.views)){
 els.method.value=view.policy;els.objective.value=view.objective;els.objective.listeners.change();
 if(view.no_candidate){empty++;assert(els.player.hidden);assert(!els.empty.hidden);assert(els.case.disabled);assert.equal(els.case.options.length,0);assert.equal(els.meta.innerHTML,'');assert(els.empty.textContent.includes('선정되지'));continue;}
 populated++;assert(!els.player.hidden);assert(els.empty.hidden);assert(!els.case.disabled);assert.equal(els.case.options.length,view.refs.length);assert(els['selected-setting'].innerHTML.includes(view.arm));
 assert(els['selected-setting'].innerHTML.includes(`최종 성공 ${view.n_success}/500`));
 for(const ref of view.refs){
  const item=data.cases.find(c=>c.id===ref.id);assert.equal(item.arm,view.arm);
  els.case.value=item.id;els.case.listeners.change();assert(els.meta.innerHTML.includes(ref.label));assert(els.meta.innerHTML.includes(view.arm));
  els.horizon.value='full';els.horizon.listeners.change();assert.equal(Number(els.time.max),item.steps.length-1);
  for(const frame of [0,100,item.steps.length-1])for(const ego of [0,19]){
   els.time.value=String(frame);els.time.listeners.input();els.agent.value=String(ego);els.agent.listeners.change();
   const ids=Array.from({length:20},(_,i)=>i).filter(i=>item.neighbors[frame][ego]&(1<<i));
   if(item.steps[frame]!==6000){assert(els.neighbors.textContent.includes(`선택 ${ids.length}명:`));assert(els.neighbors.textContent.includes(ids.length?ids.join(', '):'없음'));}
   else assert(els.neighbors.textContent.includes('다음 제어의 이웃 선택 없음'));
  }
  els.start.listeners.click();assert.equal(Number(els.time.value),0);els.play.listeners.click();assert.equal(els.play.textContent,'일시정지');scheduled.shift()(1000);assert(Number(els.time.value)>0);els.play.listeners.click();scheduled=[];
  if(item.success){els.onset.listeners.click();assert(Math.abs(item.steps[Number(els.time.value)]/10-item.tc)<1e-7)}
  examples++;
 }
}
for(const link of links){link.listeners.click();assert.equal(els.method.value,link.dataset.replayPolicy);assert.equal(els.objective.value,link.dataset.replayObjective);assert(els['section-anchor'].scrolled);let prevented=false;link.listeners.keydown({key:'Enter',preventDefault(){prevented=true}});assert(prevented);}
console.log(`PASS: ${populated} populated / ${empty} empty cells; ${examples} case references; correct objective/arm changes, no stale empty-state canvas, edge masks, playback and ${links.length} keyboard/click chart links. Mock DOM/canvas only.`);
