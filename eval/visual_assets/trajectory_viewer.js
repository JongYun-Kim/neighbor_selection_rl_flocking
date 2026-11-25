(()=>{'use strict';
const data=JSON.parse(document.getElementById('trajectory-data').textContent), $=id=>document.getElementById('tr-'+id);
const objective=$('objective');
const method=$('method'),caseSelect=$('case'),agent=$('agent'),slider=$('time'),scene=$('scene'),local=$('local');
let current,view,index=0,ego=0,playing=false,last=0,clock=0,maxIndex=0,worldBox,hitPoints=[],loadVersion=0,playbackVersion=0,probe=null,probeEgo=null;
const interpreter=globalThis.TrajectorySelectionExplanation;
const seriesCache=new Map();
const fmt=(v,d=2)=>v==null?'—':Number(v).toFixed(d);
const esc=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
for(const k of ['fc','random','distance','nearest','farthest','highest_degree','voronoi','mfnn','mti','active_search','motion_salience','gazing_preference','visual_attention'])method.add(new Option(data.coverage[k].name,k));
for(let i=0;i<20;i++)agent.add(new Option('개체 '+i,i));
function stop(){playing=false;playbackVersion++;$('play').textContent='재생';}
function changeMethod(){index=0;return changeView();}
function changeView(){
 stop();loadVersion++;view=data.views[method.value+':'+objective.value];caseSelect.innerHTML='';
 $('player').hidden=view.no_candidate;$('empty').hidden=!view.no_candidate;caseSelect.disabled=view.no_candidate;
 $('selected-setting').innerHTML=view.no_candidate?'<b>미선정</b> · '+esc(view.title):`<b>${esc(view.parameter_label)}</b> · 검증 ${view.validation_success}/100 · 최종 성공 ${view.n_success}/${view.n_runs}<br><span>비교 그래프: ${esc(view.title)} ${view.objective==='success'?fmt(view.final_success_rate*100,1)+'%':fmt(view.final_median)+(view.objective==='tc_seconds'?'초':'')} · ${esc(view.arm)}</span>`;
 if(view.no_candidate){current=null;$('empty').textContent=view.reason;$('coverage').textContent='해당 지표의 파라미터와 에피소드가 없습니다.';$('meta').innerHTML='';$('summary').innerHTML='';return;}
 for(const ref of view.refs){const c=data.cases.find(c=>c.id===ref.id);caseSelect.add(new Option(ref.label+' · seed '+c.seed,c.id));}
 $('coverage').textContent=`선정된 설정 1개 · 최종 ${view.n_runs}에피소드 중 성공 ${view.n_success}, 실패 ${view.n_runs-view.n_success}. `+(view.n_success?'':'성공 사례 없음. ')+(view.n_runs>view.n_success?'관측 실패 유형 '+Object.entries(view.failure_types).map(([k,n])=>`${k} ${n}회`).join(' / '):'관측 실패 사례 없음.');return changeCase();
}
function prepareRuleEvent(){
 const motion=current.policy==='motion_salience',mti=current.policy==='mti',e=current.explanation;
 $('rule-event').hidden=$('event-note').hidden=!(motion||mti);current.ruleEvent=null;
 if(!motion&&!mti)return;
 let count=0;const before=e[motion?'motion_focus_before':'mti_mode_before'],after=e[motion?'motion_focus_after':'mti_mode_after'];
 for(let t=0;t<6000;t++)for(let id=0;id<20;id++){const k=t*20+id,changed=motion?before[k]===0&&after[k]===1:before[k]!==after[k];if(changed){count++;if(!current.ruleEvent)current.ruleEvent={frame:t,ego:id};}}
 $('rule-event').textContent=motion?'첫 집중 진입 보기':'첫 모드 전환 보기';$('rule-event').disabled=!current.ruleEvent;
 $('event-note').textContent=motion?`이 에피소드 전체 20개체의 집중 진입: ${count}회. `+(count?'버튼을 누르면 처음 집중한 개체와 시점으로 이동합니다.':'이 에피소드에서는 집중에 들어가지 않고 최근접 선택을 유지했습니다.'):`이 에피소드 전체 20개체의 TOP↔MET 전환: ${count}회. 버튼은 첫 전환을 판정한 개체와 시점으로 이동합니다.`;
}
async function changeCase(){
 stop();const version=++loadVersion,item=data.cases.find(c=>c.id===caseSelect.value);current=null;
 if(!item)return;
 $('player').hidden=true;$('empty').hidden=false;$('empty').textContent='0.1초 간격 궤적을 불러오는 중…';$('player').setAttribute('aria-busy','true');
 try{
  let pending=seriesCache.get(item.id);
  if(pending)seriesCache.delete(item.id);else pending=Promise.all([loadTrajectorySeries(item.id),loadTrajectoryExplanation(item.id)]).then(([series,explanation])=>({...series,explanation}));
  seriesCache.set(item.id,pending);
  while(seriesCache.size>2)seriesCache.delete(seriesCache.keys().next().value);
  const series=await pending;
  if(version!==loadVersion)return;
  current={...item,...series};probe=null;probeEgo=null;$('empty').hidden=true;$('player').hidden=false;$('player').setAttribute('aria-busy','false');
  $('meta').innerHTML=`<b>${esc(view.refs.find(r=>r.id===current.id).label)}</b><span>seed ${current.seed} · ${esc(current.arm)}</span><span>${esc(Object.entries(current.parameters).map(([k,v])=>k+'='+ (typeof v==='number'?Number(v.toPrecision(5)):v)).join(' · '))}</span>`;$('summary').innerHTML=`<span><b>${current.success?'성공':'실패'}</b>${esc(current.failure_type||'세 수렴 조건 동시 충족')}</span><span><b>${fmt(current.tc)}초</b>수렴 구간 시작 · 검출 ${fmt(current.detect)}초</span><span><b>${fmt(current.E1)}</b>수렴까지 회전 비용 E1</span><span><b>${fmt(current.E2)}</b>수렴까지 제어 에너지 E2</span>`;
  $('raw').href=current.raw_path;$('horizon').value=current.success?'onset':'full';$('onset').disabled=!current.success;
  prepareRuleEvent();
  index=current.success?Math.round(current.tc*10):1000;setHorizon();
 }catch(error){
  seriesCache.delete(item.id);if(version!==loadVersion)return;
  $('empty').textContent='궤적을 표시할 수 없습니다: '+error.message;$('player').setAttribute('aria-busy','false');
 }
}
function bounds(points){let x0=Infinity,y0=Infinity,x1=-Infinity,y1=-Infinity;for(const p of points){x0=Math.min(x0,p[0]);x1=Math.max(x1,p[0]);y0=Math.min(y0,p[1]);y1=Math.max(y1,p[1]);}let size=Math.max(x1-x0,y1-y0,20)*1.18;return [(x0+x1)/2,(y0+y1)/2,size];}
function setHorizon(){stop();if(!current)return;let end=$('horizon').value==='onset'&&current.success?Math.min(600,current.detect+20):600;maxIndex=Math.min(6000,Math.round(end*10));slider.max=maxIndex;$('time-input').max=(maxIndex/10).toFixed(1);index=Math.min(index,maxIndex);worldBox=bounds(current.positions.slice(0,maxIndex+1).flat());slider.value=index;draw();}
function setup(canvas,box){let rect=canvas.getBoundingClientRect(),w=rect.width,h=rect.height,dpr=window.devicePixelRatio||1;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);let c=canvas.getContext('2d');c.setTransform(dpr,0,0,dpr,0,0);c.clearRect(0,0,w,h);c.fillStyle='#fafbf8';c.fillRect(0,0,w,h);let scale=(Math.min(w,h)-64)/box[2];return {c,w,h,scale,xy:p=>[w/2+(p[0]-box[0])*scale,h/2-(p[1]-box[1])*scale]};}
function axes(v,box){let {c,w,h,xy}=v;c.strokeStyle='#e1e7e2';c.lineWidth=1;c.fillStyle='#53646a';c.font='11px system-ui';for(let k=-2;k<=2;k++){let val=k*box[2]/5;let a=xy([box[0]+val,box[1]]),b=xy([box[0],box[1]+val]);c.beginPath();c.moveTo(a[0],20);c.lineTo(a[0],h-24);c.moveTo(32,b[1]);c.lineTo(w-12,b[1]);c.stroke();c.fillText(Math.round(box[0]+val),a[0]-10,h-8);c.fillText(Math.round(box[1]+val),4,b[1]-3);}c.fillText('x / y (m) · 동일 축척',w-145,15);}
function line(v,a,b,color,width=1){v.c.beginPath();v.c.moveTo(...v.xy(a));v.c.lineTo(...v.xy(b));v.c.strokeStyle=color;v.c.lineWidth=width;v.c.stroke();}
function arrow(v,p,heading,color,selected=false){let [x,y]=v.xy(p),c=v.c;c.save();c.translate(x,y);c.rotate(-heading);c.beginPath();c.moveTo(8,0);c.lineTo(-5,-4.5);c.lineTo(-3,0);c.lineTo(-5,4.5);c.closePath();c.fillStyle=color;c.fill();c.strokeStyle='#fff';c.lineWidth=1;c.stroke();c.restore();if(selected){c.beginPath();c.arc(x,y,11,0,2*Math.PI);c.strokeStyle=color;c.lineWidth=2;c.stroke();}}
function labels(v,points,ids,reserved=[]){let boxes=reserved.map(b=>[b.x+b.width/2,b.y+b.height/2,b.width,b.height]),targets=[];for(const id of ids){let [x,y]=v.xy(points[id]);let candidates=[];for(let r of [18,32,48,65,84,104])for(let a=0;a<12;a++){let angle=a*Math.PI/6,xx=x+r*Math.cos(angle),yy=y+r*Math.sin(angle);candidates.push([Math.max(46,Math.min(v.w-30,xx)),Math.max(38,Math.min(v.h-38,yy))]);}let chosen=candidates.find(([x,y])=>!boxes.some(b=>Math.abs(x-b[0])<(24+b[2])/2+4&&Math.abs(y-b[1])<(18+b[3])/2+3))||candidates.at(-1);boxes.push([...chosen,24,18]);targets.push({id,xy:chosen});let [lx,ly]=chosen,c=v.c;c.beginPath();c.moveTo(x,y);c.lineTo(lx,ly);c.strokeStyle=id===ego?'#8d4218':'#6c797c';c.lineWidth=1;c.stroke();c.fillStyle='#fff';c.fillRect(lx-12,ly-9,24,18);c.strokeStyle=id===ego?'#a74612':'#b0beba';c.strokeRect(lx-12,ly-9,24,18);c.fillStyle='#243d46';c.font='bold 12px system-ui';c.textAlign='center';c.textBaseline='middle';c.fillText(id,lx,ly);c.textAlign='left';c.textBaseline='alphabetic';}return targets;}
function draw(){if(!current)return;index=Number(slider.value);ego=Number(agent.value);if(probeEgo!==ego){probe=null;probeEgo=ego;}const explanation=interpreter.analyze(current,index,ego,probe);let points=explanation.points,heading=explanation.headings,ids=Array.from({length:20},(_,i)=>i),selected=explanation.selected;let end=current.steps[index]===6000;
$('stamp').textContent=`${fmt(current.steps[index]/10,1)}초 / ${fmt(current.steps[maxIndex]/10,1)}초`;
slider.setAttribute('aria-valuetext',fmt(current.steps[index]/10,1)+'초');
if(document.activeElement!==$('time-input'))$('time-input').value=fmt(current.steps[index]/10,1);
$('prev').disabled=index===0;$('next').disabled=index===maxIndex;
const view=setup(scene,worldBox);axes(view,worldBox);for(const id of ids){const c=view.c;c.beginPath();for(let t=0;t<=index;t++){let p=view.xy(current.positions[t][id]);t?c.lineTo(...p):c.moveTo(...p);}c.strokeStyle=id===ego?'#a74612':'#9cadb259';c.lineWidth=id===ego?2:1;c.stroke();}
for(const j of selected)line(view,points[ego],points[j],'#087e6c99',1.4);
for(const id of ids)arrow(view,points[id],heading[id],id===ego?'#a74612':selected.includes(id)?'#087e6c':'#607781',id===ego);
labels(view,points,[ego]);
let box=bounds(points);if($('zoom').value==='ego'){const subset=[points[ego],...selected.map(j=>points[j])];box=bounds(subset);box[2]=Math.max(140,box[2]);}
const lv=setup(local,box);axes(lv,box);
const overlays=interpreter.overlay(lv,box,explanation);
for(const j of selected)line(lv,points[ego],points[j],'#087e6c',2);
let visible=ids.filter(j=>{const [x,y]=lv.xy(points[j]);return x>40&&x<lv.w-24&&y>33&&y<lv.h-35;});
for(const id of visible)arrow(lv,points[id],heading[id],id===ego?'#a74612':selected.includes(id)?'#087e6c':'#7b8b95',id===ego||selected.includes(id));
const labelTargets=labels(lv,points,[ego,...visible.filter(i=>i!==ego&&selected.includes(i)),...visible.filter(i=>i!==ego&&!selected.includes(i))].filter((v,i,a)=>a.indexOf(v)===i),overlays.labelBoxes);hitPoints=[...visible.map(id=>({id,xy:lv.xy(points[id])})),...labelTargets];
$('rule-title').textContent=explanation.title;$('rule-summary').textContent=explanation.summary;$('rule-legend').textContent=explanation.legend;$('rule-note').textContent=explanation.note;
$('rule-facts').innerHTML=explanation.facts.map(x=>`<div><small>${esc(x.label)}</small><b>${esc(x.value)}</b></div>`).join('');
$('probe').innerHTML='';for(const row of explanation.rows)$('probe').add(new Option(`개체 ${row.id}${row.selected?' · 실제 선택':''}`,row.id));$('probe').value=explanation.probe.id;$('probe').disabled=end;
$('probe-detail').innerHTML=interpreter.detail(explanation);const evidenceTable=interpreter.table(explanation);$('evidence-head').innerHTML=evidenceTable.head;$('evidence').innerHTML=evidenceTable.rows;
$('neighbors').textContent=end?'600초 종료 상태 · 다음 제어의 이웃 선택 없음':`개체 ${ego} → 선택 ${selected.length}명: ${selected.length?selected.join(', '):'없음'} (자기 자신 제외)`;
$('status').innerHTML=[['정렬 50상태',`φ=${fmt(current.phi[index],4)} > 0.98`],['연결 100상태',`현재 연결 성분 ${current.components[index]}`],['공간 안정 100상태',`상대 변동폭 ${fmt(current.band[index],4)} < 0.05`]].map(([name,value],j)=>`<div class="${current.conditions[index][j]?'pass':'fail'}"><b>${current.conditions[index][j]?'충족':'미충족'} · ${name}</b><span>${value}</span></div>`).join('');
$('agents').innerHTML=ids.filter(j=>j!==ego).map(j=>`<tr class="${selected.includes(j)?'selected':''}"><td><button type="button" data-agent="${j}" aria-label="개체 ${j} 선택">${j}</button></td><td>${selected.includes(j)?'선택':'—'}</td><td>${fmt(Math.hypot(points[j][0]-points[ego][0],points[j][1]-points[ego][1]),1)}m</td></tr>`).join('');drawTimeline();}
function drawTimeline(){const canvas=$('diagnostic'),v=setup(canvas,[0,0,1]),{c,w,h}=v;let left=105,right=w-12,top=20,row=24;c.font='12px system-ui';for(let j=0;j<3;j++){c.fillStyle='#263e47';c.fillText(['정렬 5초','연결 10초','공간 안정 10초'][j],5,top+j*row+13);for(let t=0;t<=maxIndex;){let next=t+1;while(next<=maxIndex&&current.conditions[next][j]===current.conditions[t][j])next++;let x=left+(right-left)*t/maxIndex,nx=left+(right-left)*Math.min(next,maxIndex)/maxIndex;c.fillStyle=current.conditions[t][j]?'#167e69':'#ead8d1';c.fillRect(x,top+j*row,Math.max(1,nx-x),16);t=next;}}let x=left+(right-left)*current.steps[index]/current.steps[maxIndex];c.strokeStyle='#172d39';c.lineWidth=2;c.beginPath();c.moveTo(x,12);c.lineTo(x,top+row*3);c.stroke();c.fillStyle='#384c52';c.fillText('0초',left,h-7);c.fillText(fmt(current.steps[maxIndex]/10,1)+'초',right-52,h-7);}
function seek(frame){stop();if(!current)return;slider.value=Math.max(0,Math.min(maxIndex,Math.round(frame)));$('time-input').value=(Number(slider.value)/10).toFixed(1);draw();}
function enterTime(){const value=$('time-input').value.trim();seek(value!==''&&Number.isFinite(Number(value))?Number(value)*10:index);}
method.addEventListener('change',changeMethod);objective.addEventListener('change',()=>{index=0;return changeView()});caseSelect.addEventListener('change',()=>{index=0;return changeCase()});agent.addEventListener('change',draw);slider.addEventListener('input',()=>{stop();draw()});$('horizon').addEventListener('change',setHorizon);$('zoom').addEventListener('change',draw);
$('prev').addEventListener('click',()=>seek(index-1));$('next').addEventListener('click',()=>seek(index+1));
$('probe').addEventListener('focus',stop);$('probe').addEventListener('change',()=>{stop();probe=Number($('probe').value);draw()});
$('evidence').addEventListener('click',event=>{const button=event.target.closest('[data-probe]');if(button){stop();probe=Number(button.dataset.probe);draw();const replacement=$('evidence').querySelector?.(`[data-probe="${probe}"]`);if(replacement)replacement.focus({preventScroll:true});}});
$('time-input').addEventListener('focus',stop);$('time-input').addEventListener('change',enterTime);$('time-input').addEventListener('keydown',event=>{if(event.key==='Enter'){event.preventDefault();enterTime();}});
$('agents').addEventListener('click',e=>{let b=e.target.closest('[data-agent]');if(b){agent.value=b.dataset.agent;draw()}});
local.addEventListener('click',e=>{let r=local.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let closest=hitPoints.map(p=>({...p,d:Math.hypot(p.xy[0]-x,p.xy[1]-y)})).sort((a,b)=>a.d-b.d)[0];if(closest&&closest.d<24){agent.value=closest.id;draw()}});
$('play').addEventListener('click',()=>{if(!current)return;if(playing)return stop();if(index>=maxIndex){index=0;slider.value=0;draw();}playing=true;clock=current.steps[index]/10;last=performance.now();$('play').textContent='일시정지';const version=++playbackVersion;requestAnimationFrame(now=>tick(now,version))});
function tick(now,version){if(!playing||version!==playbackVersion)return;clock+=(now-last)/1000*Number($('speed').value);last=now;const before=index;while(index<maxIndex&&current.steps[index+1]/10<=clock+1e-9)index++;slider.value=index;if(index!==before)draw();if(index>=maxIndex)stop();else requestAnimationFrame(next=>tick(next,version));}
$('start').addEventListener('click',()=>seek(0));$('onset').addEventListener('click',()=>{if(current&&current.success)seek(Math.round(current.tc*10));});
$('rule-event').addEventListener('click',()=>{if(!current?.ruleEvent)return;stop();const event=current.ruleEvent;agent.value=String(event.ego);probe=null;if(event.frame>maxIndex){$('horizon').value='full';setHorizon();}seek(event.frame);});
for(const link of document.querySelectorAll('[data-replay-policy]')){
 const open=()=>{method.value=link.dataset.replayPolicy;objective.value=link.dataset.replayObjective;const loaded=changeMethod();$('section-anchor').scrollIntoView({block:'start',behavior:'auto'});objective.focus({preventScroll:true});return loaded;};
 link.addEventListener('click',open);link.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();return open();}});
}
new ResizeObserver(()=>draw()).observe(scene);changeMethod();
})();
