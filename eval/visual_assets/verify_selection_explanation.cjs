// Mathematical/raw-data verification. Canvas spies are not a rendered visual test.
const fs=require('fs'),path=require('path'),vm=require('vm'),zlib=require('zlib'),crypto=require('crypto'),assert=require('assert');
const directory=path.resolve(process.argv[2]||'artifacts/heuristic_study_20261103/nonfc_trajectory_cases_20261112');
const read=name=>fs.readFileSync(path.join(directory,name));
const sha=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
const manifestBytes=read('dense_viewer_data.json'),evidenceBytes=read('explanation_manifest.json');
const data=JSON.parse(manifestBytes),evidence=JSON.parse(evidenceBytes),fixtures=JSON.parse(read('SELECTION_EXPLANATION_FIXTURES.json'));
assert.equal(sha(manifestBytes),fixtures.source_dense_manifest_sha256);
assert.equal(sha(evidenceBytes),fixtures.source_evidence_manifest_sha256);
assert.equal(evidence.source_dense_manifest_sha256,sha(manifestBytes));
const context={};vm.createContext(context);
for(const file of ['trajectory_codec.js','trajectory_selection_geometry.js'])vm.runInContext(fs.readFileSync(path.join(__dirname,file),'utf8'),context);
let directions=[];
const original=context.TrajectorySelectionGeometry;
context.TrajectorySelectionGeometry={...original,drawDirection(v,args){directions.push(args);return original.drawDirection(v,args)}};
vm.runInContext(fs.readFileSync(path.join(__dirname,'trajectory_selection_explanation.js'),'utf8'),context);
const api=context.TrajectorySelectionExplanation;
const arrayBuffer=buffer=>buffer.buffer.slice(buffer.byteOffset,buffer.byteOffset+buffer.byteLength);
const close=(actual,expected,label,tolerance=1e-9)=>{
 if(expected===null){assert(actual===null||Number.isNaN(actual),label+' should have no value');return}
 assert(Number.isFinite(actual),label+' must be finite');
 assert(Math.abs(actual-expected)<=tolerance+Math.abs(expected)*1e-9,`${label}: ${actual} != ${expected}`);
};
const same=(actual,expected,label)=>assert.equal(JSON.stringify(actual),JSON.stringify(expected),label);
function canvasView(points){
 const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]),cx=(Math.min(...xs)+Math.max(...xs))/2,cy=(Math.min(...ys)+Math.max(...ys))/2;
 const size=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys),20)*1.18;
 const c=new Proxy({}, {get(target,key){
  if(key in target)return target[key];
  return (...args)=>{for(const arg of args)if(typeof arg==='number')assert(Number.isFinite(arg),'non-finite canvas '+key)};
 },set(target,key,value){target[key]=value;return true}});
 const scale=(550-64)/size;
 return {v:{c,w:550,h:550,scale,xy:p=>[275+(p[0]-cx)*scale,275-(p[1]-cy)*scale]},box:[cx,cy,size]};
}
let frames=0,candidateRows=0,decodedFields=0,nonmaximumDraws=0,historyScoredFrames=0,rankCorrectionChecked=false;
const realMotionStages={entry:0,retention:0,release:0};
const policies=new Set();
{
 const fixture=fixtures.synthetic_active_coincident,item=fixture.case,expected=fixture.expected;
 const actual=api.analyze(item,1,0,1);
 same(Array.from(actual.selected),expected.selected,'coincident point: actual policy chooses the first noncoincident maximal score');
 for(const row of expected.rows){
  const got=actual.rows.find(r=>r.id===row.id);
  for(const key of ['bearing','pastBearing','change','score'])close(got[key],row[key],'coincident body-frame '+row.id+' '+key,1e-12);
 }
 assert.equal(actual.probe.id,1);assert.equal(actual.probe.score,0);assert(!actual.probe.selected);
}
{
 const fixture=fixtures.synthetic_motion_focus,item=fixture.case;
 for(const expected of fixture.expected){
  const actual=api.analyze(item,expected.t,0);
  same(Array.from(actual.selected),expected.selected,'synthetic motion selected at '+expected.t);
  for(const key of ['warm','wasFocus','focus','previousTarget','target'])assert.equal(actual[key],expected[key],'synthetic motion '+expected.t+' '+key);
  close(actual.velocityDifference,expected.velocityDifference,'synthetic motion release velocity',1e-12);
  for(const row of expected.rows){const got=actual.rows.find(r=>r.id===row.id);assert.equal(got.candidate,row.candidate);close(got.score,row.score,'synthetic motion score',4e-6)}
  if(actual.focus)assert.equal(actual.probe.id,actual.target,'default probe follows retained focus target');
  if(expected.t===11){assert(!actual.probe.candidate);assert(actual.summary.includes('무관하게'));assert(actual.velocityDifference>=.2)}
  if(expected.t===12){assert(!actual.focus);assert(actual.summary.includes('같은 단계'));assert(actual.velocityDifference<.2);assert(actual.best.score>item.parameters.motion_salience_threshold)}
  if(expected.t===13){assert(actual.focus);assert(!actual.wasFocus);assert(actual.summary.includes('새로 집중'));assert(actual.velocityDifference<.2)}
  const {v,box}=canvasView(actual.points);api.overlay(v,box,actual);
  assert(!/NaN|undefined/.test(api.detail(actual)));
 }
}
if(process.argv.includes('--edge-only')){console.log('PASS: actual-policy fixtures cover coincident body bearing plus motion warmup, entry, retention outside kNN, release without same-step re-entry, and next-step new focus.');process.exit(0)}
for(const metadata of data.cases){
 const compressed=read(metadata.series_path);assert.equal(sha(compressed),metadata.series_sha256);
 const item={...metadata,...context.decodeTrajectorySeries(arrayBuffer(zlib.gunzipSync(compressed)))};
 const entry=evidence.cases[item.id];
 if(entry){
  const packed=read(entry.path);assert.equal(sha(packed),entry.sha256);
  item.explanation=context.decodeTrajectoryExplanation(arrayBuffer(zlib.gunzipSync(packed)),entry);
  for(const field of entry.fields){
   const value=item.explanation[field.name];
   assert.equal(sha(Buffer.from(value.buffer,value.byteOffset,value.byteLength)),field.decoded_sha256,item.id+' '+field.name);
   decodedFields++;
  }
 }
 for(const fixture of fixtures.cases[item.id]){
  const {t,ego}=fixture,label=item.id+' t='+t+' ego='+ego;
  const a=api.analyze(item,t,ego);
  same(Array.from(a.selected),fixture.selected,label+' recorded selections');
  assert.equal(a.terminal,fixture.terminal,label+' terminal');assert.equal(a.rows.length,19);
  assert(a.rows.every(row=>row.id!==ego));
  assert(a.title&&a.summary&&a.note,label+' explanation text');
  if(t===6000){
   assert.equal(a.columns.length,0);assert.equal(a.facts.length,0);assert.equal(a.selected.length,0);
   for(const row of a.rows)assert.equal(row.probability,undefined);
   assert.equal(api.detail(a),'');
  }else{
   for(const key of ['mode','nextMode','randomBranch','warm','wasFocus','focus','previousTarget','target','uniform'])if(key in fixture)assert.equal(a[key],fixture[key],label+' '+key);
   if('velocityDifference' in fixture)close(a.velocityDifference,fixture.velocityDifference,label+' release velocity',1e-12);
   if('switchValue' in fixture)close(a.switchValue,fixture.switchValue,label+' switch');
   if('pair' in fixture)same(Array.from(a.pair),fixture.pair,label+' sampled pair');
  }
  for(const expected of fixture.rows){
   const actual=a.rows.find(row=>row.id===expected.id),at=label+' candidate='+expected.id;
   close(actual.distance,expected.distance,at+' distance',fixture.exact_geometry?1e-10:.0015);
   assert.equal(actual.selected,fixture.selected.includes(expected.id),at+' selected');
   if(t<6000){
    if(['nearest','highest_degree','motion_salience','mti'].includes(item.policy)||fixture.exact_geometry)assert.equal(actual.rank,expected.rank,at+' rank');
    if(item.policy==='farthest')assert.equal(actual.farRank,expected.farRank,at+' far rank');
    if(item.policy==='highest_degree')assert.equal(actual.degree,19,at+' available incoming degree');
    for(const key of Object.keys(expected)){
     if(['id','distance','rank','farRank'].includes(key))continue;
     if(typeof expected[key]==='boolean')assert.equal(actual[key],expected[key],at+' '+key);
     else close(actual[key],expected[key],at+' '+key,item.policy==='motion_salience'&&key==='score'?4e-6:key==='turn'?4e-8:1e-8);
    }
   }
   candidateRows++;
  }
  if(t<6000&&a.rows.every(row=>row.probability!==undefined)){
   const total=a.rows.reduce((sum,row)=>sum+row.probability,0);
   close(total,item.policy==='random'?19*item.parameters.selection_probability:1,label+' probability total',1e-12);
   if(item.policy!=='random'){
    assert.equal(a.selected.length,1);
    const picked=a.rows.find(row=>row.selected);assert(picked.probability>0);
    if(picked.probability<Math.max(...a.rows.map(row=>row.probability))-1e-10)nonmaximumDraws++;
   }
  }
  const probeId=a.rows.at(-1).id,probed=api.analyze(item,t,ego,probeId);
  assert.equal(probed.probe.id,probeId);same(Array.from(probed.selected),fixture.selected,label+' probe does not alter decisions');
  const {v,box}=canvasView(a.points);directions=[];
  api.overlay(v,box,probed);
  const detail=api.detail(probed),table=api.table(probed);
  assert(!/NaN|undefined/.test(detail+table.head+table.rows),label+' text finite');
  assert.equal((table.rows.match(/data-probe=/g)||[]).length,19);
  assert.equal((table.rows.match(/aria-pressed="true"/g)||[]).length,1);
  if(t<6000&&item.policy==='active_search'&&!a.randomBranch){
   const previous=directions.find(call=>call.dashed),current=directions.find(call=>call.label==='현재 방위');
   assert(previous&&current);close(previous.angle,a.headings[ego]+probed.probe.pastBearing,label+' body-frame projection',1e-12);
   close(current.angle,probed.probe.angle,label+' current LOS',1e-12);historyScoredFrames++;
   const highest=a.rows.slice().sort((x,y)=>y.score-x.score||x.id-y.id)[0];assert.equal(highest.id,a.selected[0],label+' active winner');
  }
  if(t<6000&&item.policy==='motion_salience'){
   const previous=directions.find(call=>call.dashed);
   if(t>=Math.round(item.parameters.time_interval*10)){
    assert(previous);close(previous.angle,probed.probe.pastDirection.angle,label+' world-frame past LOS',1e-12);
   }else assert(!previous);
   if(item.parameters.motion_salience_threshold>=a.maximum)assert(!a.focus);
   if(a.wasFocus&&a.focus)assert.equal(a.target,a.previousTarget,'focus retains its existing target');
   if(a.wasFocus&&!a.focus)assert(a.velocityDifference<item.parameters.velocity_diff_threshold,'release follows the velocity threshold');
   if(!a.wasFocus&&a.focus)assert(a.best.score>item.parameters.motion_salience_threshold-4e-6,'entry follows the salience threshold within floating-point tolerance');
   if(!a.wasFocus&&a.focus)realMotionStages.entry++;
   if(a.wasFocus&&a.focus)realMotionStages.retention++;
   if(a.wasFocus&&!a.focus)realMotionStages.release++;
  }
  if(item.id==='nearest_12_s1541'&&t===444&&ego===14){
   const displayed=a.rows.slice().sort((x,y)=>x.d-y.d||x.id-y.id).slice(0,12).map(row=>row.id).sort((x,y)=>x-y);
   assert.notEqual(JSON.stringify(displayed),JSON.stringify(a.selected));
   const corrected=a.rows.filter(row=>row.rank<=12).map(row=>row.id);
   same(corrected,fixture.selected,'raw rank overrides 1mm display ambiguity');rankCorrectionChecked=true;
  }
  frames++;policies.add(item.policy);
 }
}
assert.equal(policies.size,13);assert.equal(frames,fixtures.sample_count);assert(nonmaximumDraws>0);assert(rankCorrectionChecked);
const result={all_checks_passed:true,cases:data.cases.length,policies:policies.size,frames,candidate_rows:candidateRows,
 decoded_fields_hash_verified:decodedFields,history_scored_frames:historyScoredFrames,nonmaximum_probability_draws_checked:nonmaximumDraws,
 rank_quantization_correction_checked:rankCorrectionChecked,terminal_and_probe_semantics_verified:true,
 body_and_world_reference_frames_verified:true,coincident_body_bearing_verified:true,motion_focus_state_machine_verified:true,validation_type:'raw-data math fixtures plus canvas command spies; not rendered-browser validation'};
result.recorded_motion_stage_frames_checked=realMotionStages;
fs.writeFileSync(path.join(directory,'SELECTION_EXPLANATION_JS_VERIFICATION.json'),JSON.stringify(result,null,2));
console.log('PASS:',JSON.stringify(result));
