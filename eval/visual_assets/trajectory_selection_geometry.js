/* Canvas geometry for selection explanations. Recorded edges remain the truth;
 * polygons and rays illustrate the current positions and never replace actions.
 * Draw these overlays before agent arrows/ID labels. No DOM or dependencies.
 */
(()=>{'use strict';
const TAU=2*Math.PI;
const palette=Object.freeze({rule:'#765198',ruleLight:'#76519842',neighbor:'#087e6c',ego:'#a74612',text:'#32434b'});
const finitePoint=p=>Array.isArray(p)&&p.length>=2&&Number.isFinite(p[0])&&Number.isFinite(p[1]);
const selectedSet=selected=>new Set(selected||[]);
function plotRect(v){return {left:32,top:25,right:Math.max(33,v.w-16),bottom:Math.max(26,v.h-27)};}
function clipped(v,paint){const r=plotRect(v),c=v.c;c.save();c.beginPath();c.rect(r.left,r.top,r.right-r.left,r.bottom-r.top);c.clip();paint();c.restore();}
function trace(v,polygon){const c=v.c;c.beginPath();polygon.forEach((p,i)=>{const q=v.xy(p);i?c.lineTo(q[0],q[1]):c.moveTo(q[0],q[1]);});c.closePath();}
function pathLine(v,a,b,color,width=1){const c=v.c;c.beginPath();c.moveTo(...v.xy(a));c.lineTo(...v.xy(b));c.strokeStyle=color;c.lineWidth=width;c.stroke();}
function textBox(v,text,x,y,color=palette.rule,boxes=[]){
 const c=v.c,r=plotRect(v),width=Math.max(24,Array.from(text).length*7+10),height=19;
 x=Math.max(r.left+width/2+2,Math.min(r.right-width/2-2,x));
 y=Math.max(r.top+height/2+2,Math.min(r.bottom-height/2-2,y));
 const box={x:x-width/2,y:y-height/2,width,height,text};
 if(boxes.some(b=>box.x<b.x+b.width+4&&box.x+box.width+4>b.x&&box.y<b.y+b.height+3&&box.y+box.height+3>b.y))return null;
 c.fillStyle='#fffdf8f2';c.fillRect(box.x,box.y,width,height);c.strokeStyle=color;c.lineWidth=.8;c.strokeRect(box.x,box.y,width,height);
 c.fillStyle=color;c.font='600 12px system-ui';c.textAlign='center';c.textBaseline='middle';c.fillText(text,x,y);c.textAlign='left';c.textBaseline='alphabetic';
 boxes.push(box);return box;
}

// A stable midpoint form avoids subtracting large squared world coordinates.
function clipHalfPlane(poly,normal,midpoint,tolerance){
 if(!poly.length)return [];
 const side=p=>(p[0]-midpoint[0])*normal[0]+(p[1]-midpoint[1])*normal[1];
 const out=[];
 for(let i=0;i<poly.length;i++){
  const a=poly[i],b=poly[(i+1)%poly.length],da=side(a),db=side(b),inA=da<=tolerance,inB=db<=tolerance;
  if(inA)out.push(a);
  if(inA!==inB){const t=da/(da-db);out.push([a[0]+t*(b[0]-a[0]),a[1]+t*(b[1]-a[1])]);}
 }
 return out;
}
function voronoiCells(points,box){
 if(!points.every(finitePoint)||!Array.isArray(box)||box.length<3||!Number.isFinite(box[2])||box[2]<=0)return [];
 const [cx,cy,size]=box,h=size/2,rect=[[cx-h,cy-h],[cx+h,cy-h],[cx+h,cy+h],[cx-h,cy+h]],tol=Math.max(1,size)*1e-10;
 return points.map((p,i)=>{
  let poly=rect.map(v=>v.slice());
  for(let j=0;j<points.length&&poly.length;j++){
   if(i===j)continue;const q=points[j],dx=q[0]-p[0],dy=q[1]-p[1],distance=Math.hypot(dx,dy);
   // Duplicate locations cannot define unique Voronoi owners. The draw helper
   // flags this explicitly; assigning no extra boundary here prevents NaNs.
   if(distance===0)continue;
   poly=clipHalfPlane(poly,[dx/distance,dy/distance],[(p[0]+q[0])/2,(p[1]+q[1])/2],tol);
  }
  return poly;
 });
}
function sharedCellEdges(points,cell,ego,box){
 const result=[],p=points[ego],tol=Math.max(1,box[2])*2e-8;
 if(!p)return result;
 for(let e=0;e<cell.length;e++){
  const a=cell[e],b=cell[(e+1)%cell.length];if(Math.hypot(b[0]-a[0],b[1]-a[1])<=tol)continue;
  for(let j=0;j<points.length;j++){
   if(j===ego)continue;const q=points[j],dx=q[0]-p[0],dy=q[1]-p[1],distance=Math.hypot(dx,dy);if(!distance)continue;
   const nx=dx/distance,ny=dy/distance,mx=(p[0]+q[0])/2,my=(p[1]+q[1])/2;
   if(Math.abs((a[0]-mx)*nx+(a[1]-my)*ny)<=tol&&Math.abs((b[0]-mx)*nx+(b[1]-my)*ny)<=tol)result.push({neighbor:j,a,b});
  }
 }
 return result;
}
function duplicateSites(points){const seen=new Set();for(const p of points){const key=p[0]+','+p[1];if(seen.has(key))return true;seen.add(key);}return false;}
function drawVoronoi(v,{points,box,ego,selected=[],fallback=false}){
 const duplicates=duplicateSites(points);
 if(fallback||duplicates)return {cells:[],sharedEdges:[],fallback:true,duplicateSites:duplicates,labelBoxes:[]};
 const cells=voronoiCells(points,box),chosen=selectedSet(selected),sharedEdges=sharedCellEdges(points,cells[ego]||[],ego,box);
 clipped(v,()=>{
  for(let i=0;i<cells.length;i++){
   if(!cells[i].length)continue;trace(v,cells[i]);
   v.c.fillStyle=i===ego?'#eaa77223':chosen.has(i)?'#087e6c0d':'#76519805';v.c.fill();
   v.c.strokeStyle=palette.ruleLight;v.c.lineWidth=.8;v.c.stroke();
  }
  if(cells[ego]&&cells[ego].length){trace(v,cells[ego]);v.c.strokeStyle=palette.ego;v.c.lineWidth=1.8;v.c.stroke();}
  for(const edge of sharedEdges)if(chosen.has(edge.neighbor))pathLine(v,edge.a,edge.b,palette.neighbor,3.2);
 });
 return {cells,sharedEdges:sharedEdges.map(edge=>({...edge,selected:chosen.has(edge.neighbor)})),fallback:false,duplicateSites:false,labelBoxes:[]};
}

// This is the _GraphPolicy body-frame formula, including the +pi endpoint.
// Agent-ID tie breaks match numpy.lexsort((ids, distances)).
function sectorMembership(points,ego,heading,sectors){
 if(!Number.isInteger(sectors)||sectors<1||!points[ego])return [];
 const c=Math.cos(heading),s=Math.sin(heading),p=points[ego],groups=new Map(),rows=[];
 for(let id=0;id<points.length;id++){
  if(id===ego)continue;const dx=points[id][0]-p[0],dy=points[id][1]-p[1];
  const angle=Math.atan2(-dx*s+dy*c,dx*c+dy*s),sector=Math.max(0,Math.min(sectors-1,Math.floor((angle+Math.PI)*sectors/TAU)));
  const row={id,angle,sector,distance:Math.hypot(dx,dy),rank:0,nearest:false};rows.push(row);
  if(!groups.has(sector))groups.set(sector,[]);groups.get(sector).push(row);
 }
 for(const group of groups.values()){group.sort((a,b)=>a.distance-b.distance||a.id-b.id);group.forEach((row,i)=>{row.rank=i+1;row.nearest=i===0;});}
 return rows;
}
function rayExtent(v,origin,angle){
 const r=plotRect(v),dx=Math.cos(angle),dy=-Math.sin(angle),hits=[];
 if(dx>1e-12)hits.push((r.right-origin[0])/dx);if(dx< -1e-12)hits.push((r.left-origin[0])/dx);
 if(dy>1e-12)hits.push((r.bottom-origin[1])/dy);if(dy< -1e-12)hits.push((r.top-origin[1])/dy);
 return Math.max(0,Math.min(...hits.filter(n=>n>=0)));
}
function drawSectors(v,{points,ego,heading,sectors,selected=[],rows=null,maxLabels=12}){
 rows=rows||sectorMembership(points,ego,heading,sectors);
 const groups=new Map(),chosen=selectedSet(selected),origin=v.xy(points[ego]),radius=Math.hypot(v.w,v.h)*2,step=TAU/sectors;
 for(const row of rows){if(!groups.has(row.sector))groups.set(row.sector,[]);groups.get(row.sector).push(row);}
 const occupied=[...groups.keys()].sort((a,b)=>a-b),labelBoxes=[],hiddenLabels=[];
 clipped(v,()=>{
  for(const sector of occupied){
   const a=heading-Math.PI+sector*step,b=a+step,hasChosen=groups.get(sector).some(row=>chosen.has(row.id));
   const c=v.c;c.beginPath();c.moveTo(...origin);c.lineTo(origin[0]+radius*Math.cos(a),origin[1]-radius*Math.sin(a));c.arc(origin[0],origin[1],radius,-a,-b,true);c.closePath();
   c.fillStyle=hasChosen?'#087e6c14':'#7651980a';c.fill();
  }
  const c=v.c;c.strokeStyle=sectors>32?'#76519838':'#76519870';c.lineWidth=sectors>32?.65:1;
  c.beginPath();for(let k=0;k<sectors;k++){const a=heading-Math.PI+k*step;c.moveTo(...origin);c.lineTo(origin[0]+radius*Math.cos(a),origin[1]-radius*Math.sin(a));}c.stroke();
  const priorities=occupied.slice().sort((a,b)=>Number(groups.get(b).some(row=>chosen.has(row.id)))-Number(groups.get(a).some(row=>chosen.has(row.id)))||a-b);
  const pointBoxes=points.map(p=>{const q=v.xy(p);return {x:q[0]-18,y:q[1]-18,width:36,height:36}});
  for(const sector of priorities){
   if(labelBoxes.length>=maxLabels){hiddenLabels.push(sector);continue;}
   const a=heading-Math.PI+(sector+.5)*step,extent=rayExtent(v,origin,a),anchor=[origin[0]+extent*.85*Math.cos(a),origin[1]-extent*.85*Math.sin(a)];
   let placed=null;
   for(const fraction of [.91,.72,.53]){
    const x=origin[0]+extent*fraction*Math.cos(a),y=origin[1]-extent*fraction*Math.sin(a),text='S'+(sector+1),width=text.length*7+10;
    if(pointBoxes.some(b=>x+width/2>b.x&&x-width/2<b.x+b.width&&y+10>b.y&&y-10<b.y+b.height))continue;
    // A short leader keeps the sector association explicit when the badge spans
    // more than one narrow angular wedge. Failed placements are simply omitted.
    const before=labelBoxes.length;placed=textBox(v,text,x,y,palette.rule,labelBoxes);
    if(placed){c.beginPath();c.moveTo(...anchor);c.lineTo(placed.x+placed.width/2,placed.y+placed.height/2);c.strokeStyle=palette.rule;c.lineWidth=.8;c.stroke();
     c.fillStyle='#fffdf8';c.fillRect(placed.x,placed.y,placed.width,placed.height);c.strokeStyle=palette.rule;c.strokeRect(placed.x,placed.y,placed.width,placed.height);c.fillStyle=palette.rule;c.font='600 12px system-ui';c.textAlign='center';c.textBaseline='middle';c.fillText(text,placed.x+placed.width/2,placed.y+placed.height/2);c.textAlign='left';c.textBaseline='alphabetic';break;}
    if(labelBoxes.length!==before)throw new Error('Sector label placement mismatch');
   }
   if(!placed)hiddenLabels.push(sector);
  }
 });
 return {rows,winners:rows.filter(row=>row.nearest).map(row=>row.id),occupied,labelBoxes,hiddenLabels};
}
function drawRadius(v,{center,radius,label='',color=palette.rule,fill=false,dashed=false}){
 if(!finitePoint(center)||!Number.isFinite(radius)||radius<=0||!Number.isFinite(v.scale)||v.scale<=0)return {labelBoxes:[],visible:false};
 const origin=v.xy(center),pixels=radius*v.scale,labelBoxes=[],rect=plotRect(v);let visible=false;
 clipped(v,()=>{
  const c=v.c;c.beginPath();c.arc(origin[0],origin[1],pixels,0,TAU);if(fill){c.fillStyle=color+'0b';c.fill();}
  c.strokeStyle=color;c.lineWidth=1.7;if(dashed)c.setLineDash([5,4]);c.stroke();c.setLineDash([]);
  if(label)for(const angle of [Math.PI/2,Math.PI/4,3*Math.PI/4,0,Math.PI,-Math.PI/2]){
   const x=origin[0]+pixels*Math.cos(angle),y=origin[1]-pixels*Math.sin(angle);
   if(x>rect.left+12&&x<rect.right-12&&y>rect.top+12&&y<rect.bottom-12){textBox(v,label,x,y,color,labelBoxes);visible=true;break;}
  }
 });
 return {labelBoxes,visible:visible||pixels<Math.hypot(v.w,v.h),radiusPixels:pixels};
}
function drawDirection(v,{origin,angle,length,lengthPixels,label='',color=palette.rule,dashed=false,width=2}){
 const start=v.xy(origin),extent=rayExtent(v,start,angle),requested=lengthPixels==null?Number(length)*v.scale:Number(lengthPixels),pixels=Math.min(Number.isFinite(requested)?requested:90,Math.max(0,extent-8)),end=[start[0]+pixels*Math.cos(angle),start[1]-pixels*Math.sin(angle)],labelBoxes=[];
 clipped(v,()=>{
  const c=v.c;c.beginPath();c.moveTo(...start);c.lineTo(...end);c.strokeStyle=color;c.lineWidth=width;if(dashed)c.setLineDash([5,4]);c.stroke();c.setLineDash([]);
  c.beginPath();c.moveTo(...end);c.lineTo(end[0]-8*Math.cos(angle-.4),end[1]+8*Math.sin(angle-.4));c.lineTo(end[0]-8*Math.cos(angle+.4),end[1]+8*Math.sin(angle+.4));c.closePath();c.fillStyle=color;c.fill();
  if(label)textBox(v,label,end[0]+14*Math.sin(angle),end[1]+14*Math.cos(angle),color,labelBoxes);
 });
 return {start,end,labelBoxes};
}
const api=Object.freeze({palette,plotRect,voronoiCells,sharedCellEdges,sectorMembership,drawVoronoi,drawSectors,drawRadius,drawDirection});
globalThis.TrajectorySelectionGeometry=api;
if(typeof module!=='undefined'&&module.exports)module.exports=api;
})();
