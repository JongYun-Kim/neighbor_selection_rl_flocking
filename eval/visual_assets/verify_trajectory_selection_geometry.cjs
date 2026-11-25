// Numeric and canvas-command checks only. This is not browser rendering.
const assert=require('assert');
const G=require('./trajectory_selection_geometry.js');
function near(a,b,tol=1e-7){assert(Math.abs(a-b)<=tol,`${a} != ${b}`)}
function area(poly){return Math.abs(poly.reduce((sum,p,i)=>{const q=poly[(i+1)%poly.length];return sum+p[0]*q[1]-p[1]*q[0]},0)/2)}
const points=[[0,0],[2,0],[-2,0],[0,2],[0,-2]],box=[0,0,10],cells=G.voronoiCells(points,box);
assert.equal(cells.length,5);near(area(cells[0]),4);near(cells.reduce((s,p)=>s+area(p),0),100);
assert.deepEqual(G.sharedCellEdges(points,cells[0],0,box).map(e=>e.neighbor).sort(),[1,2,3,4]);
for(let id=0;id<cells.length;id++)for(const vertex of cells[id])for(let j=0;j<points.length;j++){
 assert(Math.hypot(vertex[0]-points[id][0],vertex[1]-points[id][1])<=Math.hypot(vertex[0]-points[j][0],vertex[1]-points[j][1])+1e-7);
}
// A point-only contact must never become an adjacent Voronoi edge.
const square=[[-1,-1],[1,-1],[-1,1],[1,1]],sq=G.voronoiCells(square,[0,0,8]);
assert.deepEqual(G.sharedCellEdges(square,sq[0],0,[0,0,8]).map(e=>e.neighbor).sort(),[1,2]);
const moved=points.map(p=>[p[0]+1e6,p[1]-2e6]);
const mc=G.voronoiCells(moved,[1e6,-2e6,10]);
assert.deepEqual(G.sharedCellEdges(moved,mc[0],0,[1e6,-2e6,10]).map(e=>e.neighbor).sort(),[1,2,3,4]);
const directional=[[0,0],[2,0],[1,0],[0,2],[-2,0],[0,-2],[1,0]];
const sectors=G.sectorMembership(directional,0,0,4);
assert.deepEqual(sectors.map(r=>r.sector),[2,2,3,3,1,2]);
assert.deepEqual(sectors.filter(r=>r.nearest).map(r=>r.id),[2,3,5]);
assert.deepEqual(sectors.filter(r=>r.sector===2).map(r=>r.rank),[3,1,2]);
const a=.731,rotate=p=>[p[0]*Math.cos(a)-p[1]*Math.sin(a),p[0]*Math.sin(a)+p[1]*Math.cos(a)];
// Avoid points exactly on a boundary for floating-point rotation invariance.
const shifted=directional.map((p,i)=>i?[p[0]+.017,p[1]+.023]:p);
assert.deepEqual(G.sectorMembership(shifted,0,0,88).map(r=>r.sector),G.sectorMembership(shifted.map(rotate),0,a,88).map(r=>r.sector));
let calls=[];
const ctx=new Proxy({},{get:(_,name)=>(...args)=>{for(const v of args)if(typeof v==='number')assert(Number.isFinite(v),name+' received nonfinite coordinate');calls.push([name,...args]);},set:()=>true});
const v={c:ctx,w:550,h:550,scale:48.6,xy:p=>[275+p[0]*48.6,275-p[1]*48.6]};
const diagram=G.drawVoronoi(v,{points,box,ego:0,selected:[1,3]});
assert.equal(diagram.sharedEdges.filter(e=>e.selected).length,2);assert(calls.some(c=>c[0]==='clip'));
assert.equal(G.drawVoronoi(v,{points:[[0,0],[0,0],[1,1]],box,ego:0,selected:[1,2]}).duplicateSites,true);
const crowded=[[0,0],...Array.from({length:19},(_,i)=>[4*Math.cos(i*.02),4*Math.sin(i*.02)])];
const wedges=G.drawSectors(v,{points:crowded,ego:0,heading:0,sectors:101,selected:[1,4,7,10,13,16,19]});
assert(wedges.labelBoxes.length<=12);assert(wedges.occupied.length>1);
for(let i=0;i<wedges.labelBoxes.length;i++)for(let j=i+1;j<wedges.labelBoxes.length;j++){
 const a=wedges.labelBoxes[i],b=wedges.labelBoxes[j];
 assert(a.x+a.width<=b.x||b.x+b.width<=a.x||a.y+a.height<=b.y||b.y+b.height<=a.y);
}
for(const viewport of [550,320,220]){
 const f={...v,w:viewport,h:viewport,scale:(viewport-64)/10,xy:p=>[viewport/2+p[0]*(viewport-64)/10,viewport/2-p[1]*(viewport-64)/10]};
 for(const result of [G.drawSectors(f,{points:crowded,ego:0,heading:0,sectors:88,selected:[1,4]}),G.drawRadius(f,{center:[0,0],radius:3,label:'R = 3m'}),G.drawDirection(f,{origin:[0,0],angle:Math.PI/3,length:4,label:'선호 시선'})]){
  for(const b of result.labelBoxes){const r=G.plotRect(f);assert(b.x>=r.left&&b.x+b.width<=r.right);assert(b.y>=r.top&&b.y+b.height<=r.bottom);}
 }
}
console.log('PASS: Voronoi partition/adjacency/translation, MFNN body sectors/ties/rotation, dense label collisions, and clipped 550/320/220px canvas command fixtures. No rendered-browser validation.');
