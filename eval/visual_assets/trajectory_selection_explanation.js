/* Per-frame interpretation of the implemented selectors. Actual choices always
 * come from recorded actions; probabilities describe the draw, not its winner.
 */
(()=>{'use strict';
const G=globalThis.TrajectorySelectionGeometry,PI=Math.PI,TAU=2*PI;
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const f=(x,n=3)=>Number.isFinite(x)?(x!==0&&Math.abs(x)<10**-n?Number(x).toExponential(2):Number(x).toFixed(n)):'—';
const deg=x=>x*180/PI,clip=x=>Math.max(-1,Math.min(1,x)),wrap=x=>Math.atan2(Math.sin(x),Math.cos(x));
function geometry(c,t){
 const e=c.explanation;
 return e&&e.positions?{points:Array.from({length:20},(_,j)=>[e.positions[t*40+j*2],e.positions[t*40+j*2+1]]),headings:Array.from(e.headings.subarray(t*20,t*20+20))}:{points:c.positions[t],headings:c.headings[t]};
}
function field(c,name,t,i,part=0,width=1){const a=c.explanation&&c.explanation[name];return a?a[(t*20+i)*width+part]:null;}
function direction(points,i,j){const x=points[j][0]-points[i][0],y=points[j][1]-points[i][1],d=Math.hypot(x,y);return {x,y,d,u:[x/Math.max(d,1e-12),y/Math.max(d,1e-12)],angle:Math.atan2(y,x)};}
function normalize(rows,key,alpha=1,threshold=0){
 const maximum=Math.max(...rows.map(r=>r[key])),weights=rows.map(r=>maximum>0?(r[key]/maximum)**alpha:0),total=weights.reduce((a,b)=>a+b,0);
 rows.forEach((r,i)=>r.probability=total>threshold?weights[i]/total:1/rows.length);return total<=threshold;
}
function analyze(c,t,ego,requestedProbe=null){
 const p=c.parameters,{points,headings}=geometry(c,t),mask=c.neighbors[t][ego],selected=[];
 const rows=points.map((point,id)=>({id,selected:!!(mask&(1<<id)),...direction(points,ego,id)})).filter(r=>r.id!==ego);
 rows.forEach(r=>{r.distance=r.d;if(r.selected)selected.push(r.id);});
 const nearest=rows.slice().sort((a,b)=>a.d-b.d||a.id-b.id),farthest=rows.slice().sort((a,b)=>b.d-a.d||a.id-b.id);
 nearest.forEach((r,i)=>r.rank=i+1);farthest.forEach((r,i)=>r.farRank=i+1);
 for(const r of rows){
  const nr=field(c,'nearest_rank',t,ego,r.id,20),fr=field(c,'farthest_rank',t,ego,r.id,20);
  if(nr!==null&&nr!==255)r.rank=nr;if(fr!==null&&fr!==255)r.farRank=fr;
 }
 const a={policy:c.policy,params:p,t,ego,points,headings,rows,selected,title:'',summary:'',facts:[],columns:[],legend:'보라: 선택 기준 · 초록: 기록된 선택',note:'실제 선택은 원시 제어 기록입니다. 표의 거리·각도는 표시 자릿수에서 반올림합니다.',terminal:t===6000};
 const fact=(label,value)=>a.facts.push({label,value}),column=(key,title)=>a.columns.push({key,title});
 if(a.terminal){a.title='600초 종료 상태';a.summary='다음 제어가 없으므로 이 시점에는 선택 판정·확률·전환 모드를 만들지 않습니다.';a.probe=rows.find(r=>r.id===requestedProbe)||rows[0];return a;}
 switch(c.policy){
 case 'fc':
  a.title='FC · 외부 19명 모두 선택';a.summary='거리나 방향으로 걸러내지 않고 사용 가능한 모든 이웃을 선택합니다.';
  rows.forEach(r=>r.criterion='유효 이웃');column('criterion','선택 기준');fact('사용 가능한 이웃','19명');fact('현재 선택',selected.length+'명');break;
 case 'random':
  a.title='Random · 각 이웃을 독립적으로 추첨';a.summary=`각 후보의 선택 확률은 ${f(p.selection_probability*100,1)}%입니다. 한 명만 뽑는 추첨이 아니므로 선택 인원이 매번 달라질 수 있습니다.`;
  rows.forEach(r=>r.probability=p.selection_probability);column('probability','개별 선택 확률');fact('기대 선택 인원',f(19*p.selection_probability,2)+'명');fact('이번 추첨',selected.length+'명');a.probabilityIndependent=true;break;
 case 'distance':
  a.title=`Metric Distance · R=${p.radius_m}m`;a.summary='반경 안에 있거나 경계에 있는 모든 이웃을 선택합니다. 보라 원이 실제 거리 기준입니다.';
  rows.forEach(r=>r.criterion=r.selected?'R 이내 · 선택':'R 밖');column('criterion','반경 판정');fact('판정','거리 ≤ '+p.radius_m+'m');fact('현재 선택',selected.length+'명');break;
 case 'nearest':case 'farthest':case 'highest_degree':{
  const far=c.policy==='farthest',count=p.k||p.beta;
  a.title=c.policy==='highest_degree'?`Highest Degree · β=${count}`:`${far?'k-Farthest':'k-NN'} · k=${count}`;
  a.summary=c.policy==='highest_degree'?'사용 가능한 입력 연결 차수가 모두 19로 같습니다. 동률은 가까운 거리, 개체 ID 순으로 풀기 때문에 이 조건에서는 최근접 선택과 같습니다.':`${far?'먼':'가까운'} 거리 순으로 ${count}명을 선택합니다. 같은 거리의 동률은 개체 ID 순입니다.`;
  if(c.policy==='highest_degree'){rows.forEach(r=>r.degree=19);column('degree','입력 연결 차수');}
  rows.forEach(r=>r.order=far?r.farRank:r.rank);column('order','선택 순위');fact('선택 기준',`${far?'먼':'가까운'} 순위 ≤ ${count}`);fact('현재 선택',selected.length+'명');
  a.cutoff=rows.find(r=>r.order===Math.min(count,19))?.d;a.note+=' 순위는 반올림 전 원시 거리로 검증했습니다.';break;
 }
 case 'voronoi':
  a.title='Voronoi · 셀 경계를 공유하는 이웃';a.summary='주황 테두리가 기준 개체의 셀입니다. 이 셀과 선분 경계를 공유하는 개체를 선택하며, 공유 경계는 초록으로 강조합니다.';
  rows.forEach(r=>r.criterion=r.selected?'공유 경계 · 선택':'공유 경계 없음');column('criterion','셀 관계');fact('공유 이웃',selected.length+'명');a.legend='보라: 셀 경계 · 주황: 기준 셀 · 초록 굵은 선: 선택 이웃과 공유 경계';a.note+=' 셀은 화면 범위에서 잘라 표시합니다. 공유 경계가 화면 밖이어도 이웃일 수 있습니다.';break;
 case 'mfnn':{
  const sectors=p.k-1,sectorRows=G.sectorMembership(points,ego,headings[ego],sectors);
  rows.forEach(r=>{const sr=sectorRows.find(x=>x.id===r.id);r.sector=sr.sector;r.sectorText='S'+(sr.sector+1);r.sectorRank=sr.rank;});
  a.sectorRows=sectorRows;a.title=`MFNN · 구역 ${sectors}개, 구역당 가장 가까운 1명`;a.summary='내 진행 방향을 기준으로 360°를 나눕니다. 이웃이 있는 각 구역에서 가장 가까운 한 명만 선택합니다. 구역 안에서 거리 경쟁이 일어납니다.';
  column('sectorText','방향 구역');column('sectorRank','구역 내 거리순위');fact('구역 폭',f(360/sectors,3)+'°');fact('이웃이 있는 구역',new Set(rows.map(r=>r.sector)).size+'개');a.legend='보라: 구역 경계·S번호 · 연한 초록: 선택 이웃이 있는 구역';break;
 }
 case 'mti':{
  const mode=field(c,'mti_mode_before',t,ego),after=field(c,'mti_mode_after',t,ego),value=field(c,'mti_switch_value_rad',t,ego);
  a.mode=mode;a.nextMode=after;a.switchValue=value;a.pair=[field(c,'mti_sampled_pair',t,ego,0,2),field(c,'mti_sampled_pair',t,ego,1,2)].filter(x=>x>=0);
  a.title=`MTI · 지금 ${mode===0?'TOP / 가까운 '+p.k+'명':'MET / 반경 '+p.radius_m+'m'}`;
  a.summary=mode===0?`현재는 거리 순으로 ${p.k}명을 선택합니다. 선택한 이웃들의 평균 진행 방향과 내 방향의 차이가 ${p.threshold_a}rad 이하면 다음 0.1초부터 MET로 바뀝니다.`:`현재는 R=${p.radius_m}m 안의 이웃을 선택합니다. 그중 실제로 추첨한 두 이웃의 방향 차이가 ${p.threshold_b}rad보다 크면 다음 0.1초부터 TOP으로 바뀝니다.`;
  if(p.k===19&&mode===0)a.summary+=' 이 시점의 TOP은 19명 전부를 선택합니다.';
  column('rank','가까운 순위');rows.forEach(r=>{r.radiusTest=r.d<=p.radius_m?'R 이내':'R 밖';r.pairText=a.pair.includes(r.id)?'전환 검사에 추첨됨':'—';});column('radiusTest','거리 조건');if(mode===1)column('pairText','실제 검사 쌍');
  fact('현재 → 다음',(mode===0?'TOP':'MET')+' → '+(after===0?'TOP':'MET'));fact(mode===0?'평균 방향 차이':'추첨 쌍 방향 차이',Number.isFinite(value)?f(value,4)+'rad / '+f(deg(value),2)+'°':'후보 2명 미만 · 검사 없음');
  fact('전환 문턱',mode===0?'≤ '+p.threshold_a+'rad':'> '+p.threshold_b+'rad');
  if(a.pair.length)fact('실제 추첨 쌍',a.pair.join(' ↔ '));
  a.legend='보라 원: MET 반경 R · 점선 원: 현재 TOP에서 사용하지 않는 다음 모드 기준';a.note+=' 현재 연결선은 전환 전 모드로 계산했습니다. 전환 결과는 다음 시점에 적용합니다.';break;
 }
 case 'active_search':{
  const random=t===0||p.time_window===1||!p.alignment_enabled||!p.search_enabled;
  a.randomBranch=random;
  if(random){
   a.title=t===0&&p.time_window>=2?'첫 관측 · 이력 준비 전 균등 추첨':'이력 비교를 사용하지 않는 균등 추첨';
   a.summary=p.time_window===1?'이력 길이가 1이면 이전 관측이 남지 않습니다. 방향 변화 점수를 쓰지 않고 외부 후보 19명 중 1명을 동일 확률로 뽑습니다.':'이전 관측이 아직 없어 이번 단계는 후보 19명 중 한 명을 동일 확률로 뽑습니다.';
   rows.forEach(r=>r.probability=1/19);column('probability','선택 확률');fact('후보별 확률','1/19 = 5.263%');
  }else{
   const past=geometry(c,t-1);
   rows.forEach(r=>{const prev=direction(past.points,ego,r.id),h=headings[ego],ph=past.headings[ego],body=Math.atan2(-r.x*Math.sin(h)+r.y*Math.cos(h),r.x*Math.cos(h)+r.y*Math.sin(h)),old=Math.atan2(-prev.x*Math.sin(ph)+prev.y*Math.cos(ph),prev.x*Math.cos(ph)+prev.y*Math.sin(ph));r.bearing=body;r.pastBearing=old;r.change=Math.abs(wrap(body-old));r.score=r.change*Math.abs(body);r.deltaText=f(deg(r.change),3)+'°';r.bearingText=f(deg(Math.abs(body)),2)+'°';});
   a.title='Active Search · 직전 0.1초 관측과 비교';a.summary='내 몸 기준으로 본 이웃의 방위각 변화량에 현재 정면으로부터의 각도를 곱합니다. 이 점수가 가장 큰 이웃 한 명을 선택합니다. 이웃 자신의 진행 방향 변화량을 재는 규칙은 아닙니다.';
   column('deltaText','방위각 변화 |Δθ|');column('bearingText','정면에서 |θ|');column('score','점수 |Δθ|·|θ|');fact('실제 비교 시차','0.1초');fact('선택 규칙','점수 최대 1명');
  }
  a.note+=' 기존 구현은 이력 2 이상에서 모두 직전 관측만 비교합니다. 이력 1은 무작위 대조로 분리하고 고정 규칙의 대표 성능에서 제외합니다.';a.legend='보라 점선: 직전 몸 기준 방위를 현재 몸 방향에 맞춰 표시 · 보라 실선: 현재 방위';break;
 }
 case 'motion_salience':{
  const lag=Math.round(p.time_interval*10),warm=t<lag,past=warm?null:geometry(c,t-lag);
  rows.forEach(r=>{r.candidate=r.rank<=p.k_neighbors;r.pastDirection=past?direction(past.points,ego,r.id):null;const dot=r.pastDirection?r.u[0]*r.pastDirection.u[0]+r.u[1]*r.pastDirection.u[1]:1;r.turn=warm||r.d<=1e-12||r.pastDirection.d<=1e-12?0:Math.acos(clip(dot));r.score=r.turn/p.time_interval*p.scaling_factor;r.candidateText=r.candidate?'최근접 후보':'후보 밖';});
  a.warm=warm;a.wasFocus=field(c,'motion_focus_before',t,ego)===1;a.focus=field(c,'motion_focus_after',t,ego)===1;a.target=field(c,'motion_target_after',t,ego);a.previousTarget=field(c,'motion_target_before',t,ego);a.maximum=p.scaling_factor*PI/p.time_interval;a.best=rows.filter(r=>r.candidate).sort((x,y)=>y.score-x.score||x.rank-y.rank)[0];
  const exactCandidate=field(c,'motion_candidate_target',t,ego),exactMaximum=field(c,'motion_max_salience',t,ego);
  if(Number.isInteger(exactCandidate)&&exactCandidate>=0&&Number.isFinite(exactMaximum)){const exactRow=rows.find(r=>r.id===exactCandidate);if(exactRow){exactRow.score=exactMaximum;exactRow.turn=exactMaximum*p.time_interval/p.scaling_factor;a.best=exactRow;}}
  const velocityTarget=a.wasFocus?a.previousTarget:a.target;a.velocityDifference=velocityTarget>=0?15*Math.hypot(Math.cos(headings[ego])-Math.cos(headings[velocityTarget]),Math.sin(headings[ego])-Math.sin(headings[velocityTarget])):null;
  const exactVelocity=field(c,'motion_velocity_difference',t,ego);if(Number.isFinite(exactVelocity))a.velocityDifference=exactVelocity;
  a.title=`MST · ${a.focus?'한 이웃에 집중':'최근접 '+p.k_neighbors+'명 선택'}`;
  a.summary=`최근접 ${p.k_neighbors}명 안에서 ${p.time_interval}초 전과 현재의 시선 방향 변화를 측정합니다. S=${p.scaling_factor}×각도 변화/${p.time_interval}초가 C=${p.motion_salience_threshold}를 넘으면 한 명에 집중합니다.`;
  if(a.wasFocus)a.summary=a.focus?`이전 단계부터 개체 ${a.target}에 집중하고 있습니다. 현재의 점수 순위와 무관하게 이 대상을 유지하며, 두 속도 벡터의 차이가 ${p.velocity_diff_threshold}m/s보다 작아질 때 집중을 풉니다.`:`이전 집중 대상 ${a.previousTarget}과의 속도 벡터 차이가 ${p.velocity_diff_threshold}m/s 미만이라 집중을 해제하고 최근접 ${p.k_neighbors}명으로 돌아왔습니다. 같은 단계에서 새 집중 대상을 다시 고르지는 않습니다.`;
  else if(a.focus)a.summary+=` 이번 단계에서 문턱을 넘은 개체 ${a.target}에 새로 집중합니다.`;
  if(p.motion_salience_threshold>=a.maximum)a.summary+=` 이 설정에서는 가능한 최대 S=${f(a.maximum,2)} < C=${p.motion_salience_threshold}이므로 집중으로 전환되지 않습니다.`;
  if(warm)a.summary+=' 현재는 과거 이력을 모으는 구간으로 점수를 0으로 둡니다.';
  column('rank','가까운 순위');column('candidateText',a.wasFocus?'최근접 후보 · 참고':'점수 검사 대상');column('score',a.wasFocus?'참고 점수 S':'움직임 점수 S');
  if(a.wasFocus){fact('집중 전 → 현재',a.focus?'집중 유지':'집중 → 최근접');fact('속도 벡터 차이',f(a.velocityDifference,5)+'m/s');fact('집중 해제 문턱','< '+p.velocity_diff_threshold+'m/s');}
  else{fact('후보 내 최대 S',f(a.best.score,4));fact('진입 문턱','S > '+p.motion_salience_threshold);fact('이론상 최대 S',f(a.maximum,4));}
  a.legend='보라 사각형: 최근접 후보 · 점선 화살표: 과거 시선 방향을 현재 기준점에 평행 이동';a.note+=' 시선 방향은 나→이웃의 위치 방향입니다. 두 시점 모두 같은 세계 좌표축을 사용합니다.';break;
 }
 case 'gazing_preference':{
  const gaze=headings[ego]+p.theta_g;
  rows.forEach(r=>{const normalized=r.d/125,ux=r.x/125/Math.max(normalized,1e-8),uy=r.y/125/Math.max(normalized,1e-8);r.angleError=Math.acos(clip(ux*Math.cos(gaze)+uy*Math.sin(gaze)));r.score=(PI-r.angleError)**p.lambda_coef;r.angleText=f(deg(r.angleError),2)+'°';});
  const total=rows.reduce((s,r)=>s+r.score,0);rows.forEach(r=>r.probability=total>1e-8?r.score/total:1/19);
  a.gaze=gaze;a.title='Gazing Preference · 방향별 가중 추첨';a.summary=`진행 방향에서 ${f(deg(p.theta_g),1)}° 회전한 시선을 선호합니다. 후보와의 각도 차이 ψ가 작을수록 가중치 (π−ψ)^${p.lambda_coef}가 큽니다. 가중치를 확률로 바꿔 한 명을 추첨합니다.`;
  column('angleText','선호 시선과 각도 ψ');column('score','가중치');column('probability','선택 확률');fact('선호 시선',f(deg(p.theta_g),1)+'°');fact('집중 계수 λ',p.lambda_coef);a.legend='주황 화살표: 진행 방향 · 보라 화살표: 선호 시선 · 보라 곡선: 방향 가중치 모양';a.note+=' 보라 곡선은 시야 제한이 아닙니다. 곡선의 반경은 확률 가중치를 위한 도식이며 실제 거리 범위와 무관합니다. 가장 높은 확률의 후보가 반드시 선택되지는 않습니다.';break;
 }
 case 'visual_attention':{
  const past=t>0?geometry(c,t-1):null;
  rows.forEach(r=>{
   const prev=past?direction(past.points,ego,r.id):null;
   r.visualAngle=2*Math.atan2(p.robot_radius_m,Math.max(r.d,1e-12));r.previousAngle=prev?2*Math.atan2(p.robot_radius_m,Math.max(prev.d,1e-12)):null;
   r.chi=Math.max(0,Math.min(1,(1+r.u[0]*Math.cos(headings[r.id])+r.u[1]*Math.sin(headings[r.id]))/2));
   r.previousChi=prev?Math.max(0,Math.min(1,(1+prev.u[0]*Math.cos(past.headings[r.id])+prev.u[1]*Math.sin(past.headings[r.id]))/2)):null;
   r.decline=prev?Math.max(0,(r.previousAngle-r.visualAngle)/Math.max(r.previousAngle,1e-12)/.1):0;r.score=r.decline*(r.previousChi||0)*r.chi;
   r.angleText=f(deg(r.visualAngle),3)+'°';r.chiText=f(r.chi,3);r.declineText=f(r.decline,4)+'/s';
  });
  a.uniform=normalize(rows,'score',p.selection_preference);a.title='Visual Attention · 크기 감소 × 이동 방향';
  a.summary='이웃의 시각적 각크기가 직전 0.1초보다 줄어드는 비율에, 과거·현재 이동 방향 계수 χ를 곱합니다. 점수의 α제곱을 확률로 바꾸어 한 명을 추첨합니다.';
  if(a.uniform)a.summary+=t===0?' 첫 관측에는 비교할 과거가 없어 19명을 균등 추첨합니다.':' 현재 모든 점수가 0이라 19명을 균등 추첨합니다.';
  column('angleText','현재 각크기');column('declineText','크기 감소율');column('chiText','방향 계수 χ');column('score','주목도 점수');column('probability','선택 확률');fact('몸체 반경',p.robot_radius_m+'m');fact('확률 지수 α',p.selection_preference);fact('현재 분기',a.uniform?'점수 0 · 균등 추첨':'점수 기반 추첨');
  a.legend='보라 테두리 크기: 후보별 선택 확률 · 점선: 나→비교 후보 방향 · 화살표: 후보의 진행 방향';a.note+=' χ=(1+cos(나→이웃 방향과 이웃 진행 방향의 각도))/2. 각크기가 커지는 경우 감소율은 0입니다. 원전 전체 제어기가 아닌 로컬 탐색형 점수입니다.';break;
 }
 }
 const best=rows.slice().sort((x,y)=>(y.probability??y.score??0)-(x.probability??x.score??0)||x.rank-y.rank)[0];
 a.probe=rows.find(r=>r.id===requestedProbe)||(a.policy==='motion_salience'?(a.focus?rows.find(r=>r.id===a.target):a.best):rows.find(r=>r.selected)||best);
 return a;
}
function overlay(v,box,a){
 if(a.terminal)return {labelBoxes:[]};
 const labels=[],add=result=>{if(result?.labelBoxes)labels.push(...result.labelBoxes);},p=a.params,origin=a.points[a.ego],head=a.headings[a.ego],c=v.c;
 const plot=G.plotRect(v);c.save();c.beginPath();c.rect(plot.left,plot.top,plot.right-plot.left,plot.bottom-plot.top);c.clip();
 switch(a.policy){
 case 'voronoi':add(G.drawVoronoi(v,{points:a.points,box,ego:a.ego,selected:a.selected}));break;
 case 'mfnn':add(G.drawSectors(v,{points:a.points,ego:a.ego,heading:head,sectors:p.k-1,selected:a.selected,rows:a.sectorRows,maxLabels:10}));add(G.drawDirection(v,{origin,angle:head,lengthPixels:65,label:'진행',color:'#a74612'}));break;
 case 'distance':add(G.drawRadius(v,{center:origin,radius:p.radius_m,label:'R='+p.radius_m+'m',fill:true}));break;
 case 'nearest':case 'farthest':case 'highest_degree':add(G.drawRadius(v,{center:origin,radius:a.cutoff,label:(a.policy==='farthest'?'먼':'가까운')+' '+(p.k||p.beta)+'번째',dashed:true}));break;
 case 'mti':
  add(G.drawRadius(v,{center:origin,radius:p.radius_m,label:'MET R='+p.radius_m+'m',fill:a.mode===1,dashed:a.mode===0}));
  if(a.mode===0){let x=0,y=0;for(const id of a.selected){x+=Math.cos(a.headings[id]);y+=Math.sin(a.headings[id]);}add(G.drawDirection(v,{origin,angle:head,lengthPixels:65,label:'나',color:'#a74612'}));if(a.selected.length)add(G.drawDirection(v,{origin,angle:Math.atan2(y,x),lengthPixels:90,label:'이웃 평균'}));}
  else for(const id of a.pair)add(G.drawDirection(v,{origin:a.points[id],angle:a.headings[id],lengthPixels:65,label:'검사 '+id}));break;
 case 'active_search':
  if(!a.randomBranch&&a.probe){const r=a.probe,length=Math.min(130,Math.max(70,r.d*v.scale));add(G.drawDirection(v,{origin,angle:head+r.pastBearing,lengthPixels:length,dashed:true,label:'직전 방위'}));add(G.drawDirection(v,{origin,angle:r.angle,lengthPixels:length,label:'현재 방위'}));}break;
 case 'motion_salience':
  c.save();c.strokeStyle='#765198';c.lineWidth=1.4;for(const r of a.rows.filter(r=>r.candidate)){const [x,y]=v.xy(a.points[r.id]);c.strokeRect(x-13,y-13,26,26);}c.restore();
  if(a.probe){const r=a.probe,length=Math.min(145,Math.max(70,r.d*v.scale));if(r.pastDirection)add(G.drawDirection(v,{origin,angle:r.pastDirection.angle,lengthPixels:length,dashed:true,label:p.time_interval+'초 전'}));add(G.drawDirection(v,{origin,angle:r.angle,lengthPixels:length,label:'현재 시선'}));}break;
 case 'gazing_preference':{
  const [x,y]=v.xy(origin),radius=Math.min(v.w,v.h)*.21;c.save();c.beginPath();
  for(let k=0;k<=96;k++){const angle=-PI+k*TAU/96,weight=((PI-Math.abs(angle))/PI)**p.lambda_coef,r=18+radius*weight,xx=x+r*Math.cos(a.gaze+angle),yy=y-r*Math.sin(a.gaze+angle);k?c.lineTo(xx,yy):c.moveTo(xx,yy);}
  c.closePath();c.fillStyle='#76519812';c.fill();c.strokeStyle='#76519899';c.lineWidth=1.5;c.stroke();c.restore();
  add(G.drawDirection(v,{origin,angle:head,lengthPixels:75,label:'진행',color:'#a74612'}));add(G.drawDirection(v,{origin,angle:a.gaze,lengthPixels:110,label:'선호 시선'}));break;
 }
 case 'visual_attention':
  if(a.probe){add(G.drawDirection(v,{origin,angle:a.probe.angle,lengthPixels:Math.min(a.probe.d*v.scale,140),dashed:true,label:'나→'+a.probe.id}));add(G.drawDirection(v,{origin:a.points[a.probe.id],angle:a.headings[a.probe.id],lengthPixels:80,label:'후보 진행'}));}break;
 }
 if(['gazing_preference','visual_attention'].includes(a.policy)){
  c.save();const maximum=Math.max(...a.rows.map(r=>r.probability));for(const r of a.rows){const [x,y]=v.xy(a.points[r.id]);c.beginPath();c.arc(x,y,8+13*Math.sqrt(r.probability/Math.max(maximum,1e-12)),0,TAU);c.strokeStyle='#76519888';c.lineWidth=1.4;c.stroke();}c.restore();
 }
 if(a.probe){const [x,y]=v.xy(a.points[a.probe.id]);c.save();c.beginPath();c.moveTo(x,y-18);c.lineTo(x+18,y);c.lineTo(x,y+18);c.lineTo(x-18,y);c.closePath();c.strokeStyle='#3f3058';c.lineWidth=1.7;c.stroke();c.restore();}
 c.restore();
 return {labelBoxes:labels};
}
function bar(value,max,label,color='#765198'){
 const percent=Number.isFinite(value)&&max>0?Math.max(0,Math.min(100,value/max*100)):0;
 return `<span class="tr-evidence-bar" aria-label="${esc(label)}"><span style="width:${percent.toFixed(3)}%;background:${color}"></span></span><span>${esc(label)}</span>`;
}
function detail(a){
 if(a.terminal)return '';
 const r=a.probe,p=a.params;if(!r)return '';
 let content=`<b>비교 후보 ${r.id}</b> · ${r.selected?'실제 선택됨':'이번 단계 미선택'}`;
 if(a.policy==='visual_attention'){
  const maximum=Math.max(r.previousAngle||0,r.visualAngle,1e-9);
  content+=`<div class="tr-probe-bars"><label>0.1초 전 각크기</label><div>${bar(r.previousAngle,maximum,r.previousAngle===null?'이력 없음':f(deg(r.previousAngle),4)+'°','#607c9b')}</div><label>현재 각크기</label><div>${bar(r.visualAngle,maximum,f(deg(r.visualAngle),4)+'°')}</div></div><p>감소율 ${f(r.decline,5)}/s × 과거 χ ${f(r.previousChi,4)} × 현재 χ ${f(r.chi,4)} = 점수 ${f(r.score,6)} → 선택 확률 ${f(r.probability*100,3)}%</p>`;
 }else if(a.policy==='motion_salience'){
  const maximum=Math.max(a.maximum,p.motion_salience_threshold);
  content+=`<div class="tr-probe-bars"><label>${a.wasFocus?'참고 점수 S':'후보의 점수 S'}</label><div>${bar(r.score,maximum,f(r.score,4))}</div><label>진입 문턱 C</label><div>${bar(p.motion_salience_threshold,maximum,String(p.motion_salience_threshold),'#9b573e')}</div></div><p>시선 변화 ${f(deg(r.turn),3)}° · ${a.wasFocus?'이번 단계는 기존 집중 대상의 속도 차이로 유지·해제를 판단합니다.':r.candidate?'최근접 검사 대상':'최근접 후보 밖이라 집중 검사에서 제외'}</p>`;
 }else if(a.policy==='active_search'&&!a.randomBranch)content+=`<p>|Δθ| ${f(r.change,6)}rad × |θ| ${f(Math.abs(r.bearing),6)}rad = ${f(r.score,6)}. 직전 방위는 이전 몸 기준 값을 현재 몸 방향에 맞춰 그렸습니다.</p>`;
 else if(a.policy==='gazing_preference')content+=`<p>선호 시선과 ${f(deg(r.angleError),3)}° 차이 → 가중치 ${f(r.score,5)} → 확률 ${f(r.probability*100,3)}%. 실제로 뽑힌 후보는 초록 연결선으로 구분합니다.</p>`;
 else if(a.policy==='mfnn')content+=`<p>구역 S${r.sector+1} · 구역 내 ${r.sectorRank}번째 거리 ${f(r.d,4)}m. 같은 구역의 다른 이웃과 비교할 수 있습니다.</p>`;
 else content+=`<p>거리 ${f(r.d,4)}m. 보라 마름모는 설명을 위해 고른 비교 후보이며 기준 개체를 바꾸지 않습니다.</p>`;
 return content;
}
function table(a){
 const head='<tr><th>비교 후보 ID</th><th>실제 선택</th><th>거리 (m)</th>'+a.columns.map(c=>'<th>'+esc(c.title)+'</th>').join('')+'</tr>';
 const rows=a.rows.slice().sort((x,y)=>x.id-y.id).map(r=>{
  const cells=a.columns.map(col=>{const v=r[col.key];if(col.key==='probability')return '<td class="tr-probability">'+bar(v,1,f(v*100,3)+'%',r.selected?'#087e6c':'#765198')+'</td>';return '<td>'+esc(typeof v==='number'?(['rank','order','degree','sectorRank'].includes(col.key)?v:f(v,6)):v??'—')+'</td>';}).join('');
  return `<tr class="${r.selected?'selected ':''}${a.probe?.id===r.id?'probe':''}"><td><button type="button" data-probe="${r.id}" aria-pressed="${a.probe?.id===r.id}" aria-label="후보 ${r.id}의 선택 근거 보기">${r.id}</button></td><td>${a.terminal?'선택 없음':r.selected?'선택':'—'}</td><td>${f(r.d,3)}</td>${cells}</tr>`;
 }).join('');return {head,rows};
}
globalThis.TrajectorySelectionExplanation=Object.freeze({geometry,analyze,overlay,detail,table,esc});
if(typeof module!=='undefined'&&module.exports)module.exports=globalThis.TrajectorySelectionExplanation;
})();
