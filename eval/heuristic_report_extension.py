"""Report additions for the auditable wider parameter study."""
import csv,html,json,hashlib,math

def read_rows(path):
    with path.open() as f:return {r['arm_id']:r for r in csv.DictReader(f)}

def load_wide(root):
    dense=root/'attention_dense_20261112'
    complete=(dense/'RESULTS_INTEGRITY.json').exists()
    directory=dense if complete else root/'extra_five_parameter_sweep_20261105'
    proof_path=directory/'RESULTS_INTEGRITY.json'
    if not proof_path.exists():return None
    proof=json.loads(proof_path.read_text());assert proof['all_checks_passed']
    for file,key in [('validation/summary.csv','validation_summary_sha256'),('final/summary.csv','summary_sha256'),('frozen_selection.json','selection_sha256')]:
        assert hashlib.sha256((directory/file).read_bytes()).hexdigest()==proof[key]
    plan=json.loads((directory/'plan.json').read_text())
    if not complete:
        plan=dict(plan,grid=plan['signature']['grid'])
        proof=dict(proof,grid_arms=proof['validation_arms'],final_episodes=proof['final_episode_rows'])
    pending_plan=json.loads((dense/'plan.json').read_text()) if not complete and (dense/'plan.json').exists() else None
    study=dict(directory=directory,kind='dense_same_axes' if complete else 'dense_pending',pending_plan=pending_plan,proof=proof,plan=plan,
                selection=json.loads((directory/'frozen_selection.json').read_text()),
                validation=read_rows(directory/'validation/summary.csv'),final=read_rows(directory/'final/summary.csv'))
    if complete:merge_mti_dense(root,study)
    return study

def merge_mti_dense(root,study):
    """Replace the six-arm MTI family by the dense k x R study once it is fully verified."""
    directory=root/'mti_dense_20261112';proof_path=directory/'RESULTS_INTEGRITY.json'
    if not proof_path.exists():return
    proof=json.loads(proof_path.read_text());assert proof['all_checks_passed']
    for file,key in [('validation/summary.csv','validation_summary_sha256'),('final/summary.csv','final_summary_sha256'),('frozen_selection.json','selection_sha256')]:
        assert hashlib.sha256((directory/file).read_bytes()).hexdigest()==proof[key]
    selection=json.loads((directory/'frozen_selection.json').read_text())
    validation=read_rows(directory/'validation/summary.csv');final=read_rows(directory/'final/summary.csv')
    assert len(validation)==proof['grid_arms'] and all(r['policy']=='mti' for r in validation.values())
    for arm in selection['final_arm_ids']:assert int(final[arm]['n_runs'])==500
    for name in ('validation','final'):
        study[name]={k:v for k,v in study[name].items() if v['policy']!='mti'}
    study['validation'].update(validation);study['final'].update(final)
    selection_copy=json.loads(json.dumps(study['selection']))
    selection_copy['families']['mti']=selection['families']['mti']
    # MTI never reduces to FC (MET mode is radius based), so the FC-excluded family is identical.
    selection_copy['nonfc_families']['mti']=selection['families']['mti']
    study['selection']=selection_copy
    with (directory/'selection.csv').open() as stream:cells=list(csv.DictReader(stream))
    study['mti']=dict(directory=directory,proof=proof,plan=json.loads((directory/'plan.json').read_text()),cells=cells)

def current_nonfc_rows(root, historical_rows, study=None):
    """Only the four attention-method rows use the corrected dense study."""
    if not study or study.get('kind')!='dense_same_axes':return [dict(r) for r in historical_rows]
    path=study['directory']/'nonfc_selection.csv'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==study['proof']['nonfc_selection_sha256']
    with path.open() as stream:new=list(csv.DictReader(stream))
    lookup={(r['policy'],r['objective'],str(r['success_floor_percent'])):r for r in new}
    policies={'active_search','motion_salience','gazing_preference','visual_attention'}
    if study.get('mti'):
        policies.add('mti')
        lookup.update({(r['policy'],r['objective'],str(r['success_floor_percent'])):dict(r,excluded_fc='True') for r in study['mti']['cells']})
    output=[]
    for row in historical_rows:
        key=(row['policy'],row['objective'],str(row['success_floor_percent']))
        if row['policy'] not in policies:output.append(dict(row));continue
        replacement=dict(lookup[key]);family=study['selection']['nonfc_families'][row['policy']]
        expected=family['success'] if row['objective']=='success' else family['floors'][str(row['success_floor_percent'])][row['objective']]
        assert (replacement['arm_id'] or None)==expected
        if expected:
            assert expected in study['validation'] and expected in study['final']
            assert int(study['final'][expected]['n_runs'])==500
            replacement['validation_n_success']=study['validation'][expected]['n_success']
            replacement['final_n_success']=study['final'][expected]['n_success']
            replacement['validation_n']='100';replacement['final_n']='500'
        output.append(replacement)
    return output

def label(policy,p):
    if policy=='motion_salience':
        nearest=p['time_interval']==1 and p['scaling_factor']==100 and p['motion_salience_threshold']>=100*math.pi
        return f"k={p['k_neighbors']} · C={p['motion_salience_threshold']:g}"+(' (k-NN과 동일)' if nearest else '')
    if policy=='gazing_preference':return f"θ={p['theta_g']*180/math.pi:g}° λ={p['lambda_coef']:g}"
    if policy=='visual_attention':return f"α={p['selection_preference']:g} r={p['robot_radius_m']:g}m"
    if policy=='active_search':return '과거 기록 · 현재 제외(무작위 1명)' if p['time_window']==1 else '고정 규칙 · 직전 관측 0.1초 (대표 이력 10)'
    return f"k={p['k']} R={p['radius_m']:g}m"

def table(policy,rows):
    entries=sorted([r for r in rows.values() if r['policy']==policy],key=lambda r:(-int(r['n_success']),float(r['tc_seconds_median'] or 'inf'),r['arm_id']))
    if policy=='active_search':entries.sort(key=lambda r:json.loads(r['parameters_json'])['time_window']==1)
    out=['<div class="wide-table" tabindex="0" role="region" aria-label="확장 탐색 전체 후보"><table><thead><tr><th>파라미터 / 후보 ID</th><th>성공 / 100</th><th>수렴 시간 중앙값 (초)</th><th>E1 중앙값</th><th>E2 중앙값</th></tr></thead><tbody>']
    for r in entries:
        out.append(f'<tr data-arm="{r["arm_id"]}"><th scope="row">{html.escape(label(policy,json.loads(r["parameters_json"])))}<small>{r["arm_id"]}</small></th><td>{r["n_success"]}</td>')
        for k in ('tc_seconds','E1','E2'):out.append('<td>'+ (f'{float(r[k+"_median"]):.2f}' if r[k+'_median'] else '—')+'</td>')
        out.append('</tr>')
    note=('현재 고정 기준을 먼저 표시하고, 이력 1은 무작위 선택의 과거 평가 기록으로만 보존합니다. 이력 2 이상은 같은 규칙이므로 별도 최적값 탐색 대상이 아닙니다.' if policy=='active_search' else '성공 횟수 내림차순 → 성공 에피소드 수렴 시간 중앙값 오름차순.')
    return ''.join(out)+ '</tbody></table></div><p class="hint">'+note+' 미수렴 비용은 0이 아니라 미정(—)입니다. 전체 후보와 사분위 범위는 탐색 CSV에 보존됩니다.</p>'

def dense_motion_heatmap(study):
    """Numeric k x C overview; full validation table remains directly below."""
    if study.get('kind')!='dense_same_axes':return ''
    entries=[r for r in study['validation'].values() if r['policy']=='motion_salience']
    parsed=[(row,json.loads(row['parameters_json'])) for row in entries]
    ks=sorted({p['k_neighbors'] for _,p in parsed});thresholds=sorted({p['motion_salience_threshold'] for _,p in parsed})
    assert len(entries)==len(ks)*len(thresholds)
    lookup={(p['k_neighbors'],p['motion_salience_threshold']):(row,p) for row,p in parsed}
    family=study['selection']['nonfc_families']['motion_salience']
    selected={family['success'],*family['floors']['0'].values()}-{None}
    left,top,cw,ch=62,62,34,25
    width=left+cw*len(thresholds)+16;height=top+ch*len(ks)+32
    out=[f'<div class="dense-heatmap" role="region" tabindex="0" aria-label="MST k와 C별 검증 성공 횟수"><svg viewBox="0 0 {width} {height}" style="min-width:{width}px;width:100%" role="img" aria-label="행은 k, 열은 C, 각 셀은 검증 100회 중 성공 횟수"><text x="12" y="24" class="ctitle">MST · 검증 성공 / 100</text><text x="12" y="49" class="label">k / C</text>']
    for j,value in enumerate(thresholds):out.append(f'<text x="{left+(j+.5)*cw}" y="49" text-anchor="middle" style="font-size:12px;fill:#263e47">{value:g}</text>')
    for i,k in enumerate(ks):
        y=top+i*ch
        out.append(f'<text x="{left-9}" y="{y+17}" text-anchor="end" style="font-size:12px;fill:#263e47">{k}</text>')
        for j,threshold in enumerate(thresholds):
            row,p=lookup[(k,threshold)];n=int(row['n_success']);x=left+j*cw
            fill=('#f4f0e9' if n==0 else '#dceee7' if n<25 else '#b4dacb' if n<50 else '#7abb9f' if n<75 else '#387d69' if n<95 else '#09624f')
            color='#fff' if n>=75 else '#173f4b';chosen=row['arm_id'] in selected
            alias=k>=19 and threshold>=100*math.pi and p['time_interval']==1 and p['scaling_factor']==100
            stroke='#152e3a' if chosen else '#a55e23' if alias else '#fff'
            dash=' stroke-dasharray="4 2"' if alias else ''
            title=f'k={k}, C={threshold:g}: 성공 {n}/100'+(' · FC 제외 하한 없음 선정' if chosen else '')+(' · FC 동일' if alias else '')
            out.append(f'<g data-heatmap-arm="{row["arm_id"]}" data-success="{n}" data-selected="{str(chosen).lower()}" data-fc-equivalent="{str(alias).lower()}"><title>{html.escape(title)}</title><rect x="{x+1}" y="{y+1}" width="{cw-2}" height="{ch-2}" fill="{fill}" stroke="{stroke}" stroke-width="{2.5 if chosen or alias else 1}"{dash}/><text x="{x+cw/2}" y="{y+17}" text-anchor="middle" style="font-size:12px;fill:{color};font-variant-numeric:tabular-nums">{n}</text></g>')
    out.append('</svg></div><p class="hint">행: 선택 개수 k · 열: 주목도 문턱 C · 숫자: 검증 성공 / 100. 검은 테두리는 성공률 하한 없음에서 FC를 제외하고 고른 성공률·시간·E1·E2 대표 설정입니다. 갈색 점선 테두리는 FC와 동일한 설정입니다. 모든 후보의 시간·비용과 ID는 아래 표에서 확인할 수 있습니다.</p>')
    return ''.join(out)

def dense_mti_heatmap(study):
    """k x R overview of validation success and successful median time for the dense MTI study."""
    if not study or not study.get('mti'):return ''
    entries=[r for r in study['validation'].values() if r['policy']=='mti']
    parsed=[(row,json.loads(row['parameters_json'])) for row in entries]
    ks=sorted({p['k'] for _,p in parsed});radii=sorted({p['radius_m'] for _,p in parsed})
    assert len(entries)==len(ks)*len(radii)
    lookup={(p['k'],p['radius_m']):row for row,p in parsed}
    family=study['selection']['families']['mti']
    selected={family['success'],*family['floors']['0'].values()}-{None}
    left,top,cw,ch=62,62,64,30
    width=left+cw*len(radii)+16;height=top+ch*len(ks)+32
    out=[f'<div class="dense-heatmap" role="region" tabindex="0" aria-label="MTI k와 R별 검증 성공 횟수"><svg viewBox="0 0 {width} {height}" style="min-width:{width}px;width:100%" role="img" aria-label="행은 k, 열은 R, 각 셀은 검증 100회 중 성공 횟수와 성공 시 수렴 시간 중앙값"><text x="12" y="24" class="ctitle">MTI · 검증 성공 / 100 (아래: 수렴 시간 중앙값 초)</text><text x="12" y="49" class="label">k / R(m)</text>']
    for j,value in enumerate(radii):out.append(f'<text x="{left+(j+.5)*cw}" y="49" text-anchor="middle" style="font-size:12px;fill:#263e47">{value:g}</text>')
    for i,k in enumerate(ks):
        y=top+i*ch
        out.append(f'<text x="{left-9}" y="{y+19}" text-anchor="end" style="font-size:12px;fill:#263e47">{k}</text>')
        for j,radius in enumerate(radii):
            row=lookup[(k,radius)];n=int(row['n_success']);x=left+j*cw
            fill=('#f4f0e9' if n==0 else '#dceee7' if n<25 else '#b4dacb' if n<50 else '#7abb9f' if n<75 else '#387d69' if n<95 else '#09624f')
            color='#fff' if n>=75 else '#173f4b';chosen=row['arm_id'] in selected
            tc=f"{float(row['tc_seconds_median']):.0f}" if row['tc_seconds_median'] else '—'
            title=f'k={k}, R={radius:g}m: 성공 {n}/100, 시간 중앙값 {tc}초'+(' · 하한 없음 선정' if chosen else '')
            out.append(f'<g data-heatmap-arm="{row["arm_id"]}" data-heatmap-policy="mti" data-success="{n}" data-selected="{str(chosen).lower()}"><title>{html.escape(title)}</title><rect x="{x+1}" y="{y+1}" width="{cw-2}" height="{ch-2}" fill="{fill}" stroke="{"#152e3a" if chosen else "#fff"}" stroke-width="{2.5 if chosen else 1}"/><text x="{x+cw/2}" y="{y+14}" text-anchor="middle" style="font-size:12px;fill:{color};font-variant-numeric:tabular-nums">{n}</text><text x="{x+cw/2}" y="{y+26}" text-anchor="middle" style="font-size:10px;fill:{color};font-variant-numeric:tabular-nums">{tc}</text></g>')
    out.append('</svg></div><p class="hint">행: TOP 모드 이웃 수 k · 열: MET 모드 반경 R(m) · 위 숫자: 검증 성공 / 100, 아래 숫자: 성공 에피소드 수렴 시간 중앙값(초). 검은 테두리는 성공률 하한 없음에서 고른 성공률·시간·E1·E2 대표 설정입니다. MTI는 MET 모드가 반경 기준이므로 FC와 동일한 설정이 없습니다.</p>')
    return ''.join(out)

def protocol_section(wide):
    n=wide['proof']['grid_arms'] if wide else 23
    pending=wide and wide.get('kind')=='dense_pending'
    validation_rows=wide['proof'].get('validation_episodes',n*100) if wide else n*100
    current_row=('<tr><th>기존 변수 세밀 탐색 · 실행 중</th><td>계획 650개 후보 + FC 기준 1개 · 각 100회 = 65,100행 · 재사용 포함</td><td>완료 전 · 새 성능값은 아직 미반영</td></tr>' if pending else f'<tr><th>기존 변수 세밀 탐색 · 완료</th><td>{n}개 후보 + FC 기준 1개 · 각 100회 = {validation_rows:,}행 · 재사용 포함</td><td>{wide["proof"]["final_episodes"] if wide else "—"}행 · 선정 설정·FC 기준 각각 500회</td></tr>')
    return f'''<section id="experiment-protocol" class="protocol-section"><h2>실험 설계 · 수렴 윈도우와 에피소드</h2>
<div class="protocol-grid"><article><h3>수렴 판정</h3><p><b>안정성 윈도우 10초 = 100개 상태 × dt 0.1초</b></p><ul><li>정렬: φ &gt; 0.98을 50개 상태(명목 5초) 유지</li><li>연결: 거리 ≤ 60m 근접 그래프가 100개 상태 동안 연결</li><li>공간 안정성: 100개 상태의 공간 크기 지표(s_ent) (최대−최소)/평균 &lt; 0.05</li></ul><p>세 조건이 같은 검출 시점에 충족되어야 성공입니다. 수렴 시각은 검출 구간의 시작으로 되돌리되 연속 정렬 구간 시작보다 앞서지 않습니다. 100개 샘플의 첫·끝 시각 차이는 엄밀히 9.9초입니다.</p><p class="hint">s_ent = √(Var(x)+Var(y)): 군집 중심을 기준으로 위치가 퍼진 크기(m)입니다. 저장 변수의 이름은 spatial_entropy이지만, 계산은 위치 분산으로 정의한 공간 크기입니다.</p></article>
<article><h3>탐색과 최종 평가</h3><p><b>설정당 탐색 100회 → 선정 후 평가 500회</b></p><ul><li>탐색·선정: seed 1000–1099</li><li>최종 평가: seed 1500–1999</li><li>두 단계 seed는 겹치지 않으며, 단계 안에서는 방법끼리 초기 조건을 공유합니다.</li></ul><p>코드의 validation은 파라미터를 고르는 데이터입니다. 거친·세밀한 탐색도 같은 100개 seed를 사용합니다. 최종 seed는 과거에 관측된 조건이므로 이번 확장은 새로운 블라인드 검증이 아닙니다.</p></article></div>
<div class="wide-table"><table><thead><tr><th>실험</th><th>탐색</th><th>최종 평가</th></tr></thead><tbody><tr><th>기존 기본 휴리스틱</th><td>293설정 × 100회 = 29,300행</td><td>36설정 × 500회 = 18,000행</td></tr><tr><th>기존 상태·시선 탐색 · 과거 기록</th><td>23설정 × 100회 = 2,300행 · 제외된 이력 1 포함</td><td>11설정(FC 포함) × 500회 = 5,500행</td></tr>{current_row}</tbody></table></div>
<p class="hint">한 에피소드는 드론 20대의 600초(6,000스텝) 실행입니다. 성공 시간·비용은 성공한 실행만 집계하고 실패는 성공률 분모에 포함합니다. 재사용한 기록과 FC 동일 설정을 포함하므로 표의 행 수를 독립 신규 실행 수로 합산하면 안 됩니다.</p></section>'''

def axis_text(values):
    values=sorted(set(round(float(x),10) for x in values))
    if not values:return '계획에 기록될 후보 값'
    if len(values)>6:
        step=values[1]-values[0]
        if all(math.isclose(values[i]-values[i-1],step,abs_tol=1e-8) for i in range(2,len(values))):
            return f'{values[0]:g}–{values[-1]:g} ({step:g} 간격)'
    return '{'+', '.join(f'{v:g}' for v in values)+'}'

def same_axis_section(study):
    pending=study['kind']=='dense_pending'
    plan=study.get('pending_plan') if pending else study['plan']
    grid=(plan or {}).get('grid',[])
    groups={policy:[row['parameters'] for row in grid if row['policy']==policy] for policy in ('active_search','motion_salience','gazing_preference','visual_attention','mti')}
    def vals(policy,key,scale=1):return axis_text([p[key]*scale for p in groups[policy]])
    specs=[('active_search','Active Search','고정 규칙 · 이력 2 이상 동일, 대표 이력 10. 이력 1 무작위 제외.'),
           ('motion_salience','MST',('k='+vals('motion_salience','k_neighbors')+' × C='+vals('motion_salience','motion_salience_threshold')+'. ' if grid else '기존 k와 C만 세밀 탐색. ')+'τ=1초 · 해제 Δv=0.2m/s · 배율 100 고정.'),
           ('gazing_preference','Gazing Preference',('θ='+vals('gazing_preference','theta_g',180/math.pi)+'°. ' if grid else '기존 θ만 세밀 탐색. ')+'λ=3 · β=0.5 고정.'),
           ('visual_attention','Visual Attention',('α='+vals('visual_attention','selection_preference')+'. ' if grid else '기존 α만 세밀 탐색. ')+'시각적 반경 r=1m 고정.'),
           ('mti','MTI',('k='+axis_text(study['mti']['plan']['axes']['k'])+' × R='+axis_text(study['mti']['plan']['axes']['radius_m'])+'m 세밀 탐색' if study.get('mti') else '기존 6개 조합 유지. k={12,19} × R={60,120,190}m')+'; a=0.1rad · b=0.5rad 고정.')]
    expected={'active_search':1,'motion_salience':570,'gazing_preference':37,'visual_attention':36,'mti':study['mti']['proof']['grid_arms'] if study.get('mti') else 6}
    if study.get('mti'):groups['mti']=[s['parameters'] for s in study['mti']['plan']['grid']]
    rows=''.join('<tr><th>'+name+'</th><td>'+html.escape(description)+'</td><td>'+str(len(groups[policy]) if grid else expected[policy])+(' (계획)' if pending else '')+'</td></tr>' for policy,name,description in specs)
    intro=('현재 기존 변수만 촘촘히 탐색하는 작업을 실행 중입니다. 새 650개 후보와 FC 기준 1개(총 65,100개 탐색 행)의 결과가 완전히 검증되기 전까지 성능 그래프와 궤적은 완료된 이전 동일 변수 평가를 표시합니다.' if pending else f'기존 변수만 촘촘히 나눈 {len(grid)}개 후보와 FC 기준 1개를 검증했습니다(총 {study["proof"]["validation_episodes"]:,}행). MST는 k·C, Gazing Preference는 θ, Visual Attention은 α만 탐색했습니다. 비교 그래프와 궤적은 이 검증으로 선정한 후보를 사용합니다.')
    links=('<a href="attention_dense_20261112/plan.json">현재 세밀 탐색 계획</a>' if plan else '<span>세밀 탐색 계획 생성 중</span>')
    if study.get('mti'):
        n=study['mti']['proof']['grid_arms']
        intro+=f' MTI는 1차 탐색의 6개 조합 대신 k×R {n}개 조합(검증 {study["mti"]["proof"]["validation_episodes"]:,}행)을 별도로 촘촘히 탐색해 반영했습니다.'
        links+=' · <a href="mti_dense_20261112/plan.json">MTI 세밀 탐색 계획</a> · <a href="mti_dense_20261112/validation/summary.csv">MTI 탐색 CSV</a> · <a href="mti_dense_20261112/final/summary.csv">MTI 최종 평가 CSV</a> · <a href="mti_dense_20261112/RESULTS_INTEGRITY.json">MTI 검증 기록</a>'
    if not pending:links+=' · <a href="attention_dense_20261112/validation/summary.csv">현재 탐색 CSV</a> · <a href="attention_dense_20261112/nonfc_selection.csv">현재 FC 제외 선정 CSV</a> · <a href="attention_dense_20261112/final/summary.csv">현재 최종 평가 CSV</a> · <a href="attention_dense_20261112/RESULTS_INTEGRITY.json">현재 검증 기록</a> · <a href="attention_dense_20261112/INDEPENDENT_RESULTS_AUDIT.json">전체 결과 독립 대조</a>'
    return '<section id="expanded-search" class="appendix"><h2>부록 B · 세밀 탐색 기록'+(' · 실행 중' if pending else '')+'</h2><p>'+intro+'</p><div class="wide-table"><table><thead><tr><th>방법</th><th>현재 탐색 변수와 고정 조건</th><th>설정 수</th></tr></thead><tbody>'+rows+'</tbody></table></div><p class="hint">τ·해제 Δv·λ·시각적 반경 r을 바꾼 이전 확장은 후보에서 제외했습니다. Active Search는 고정 규칙이며, 이력 1의 무작위 선택은 후보에서 제외했습니다. 기존 100개 탐색 seed와 500개 최종 seed를 사용하며 기록 재사용을 포함합니다.</p><p>'+links+'</p><details><summary>이전의 다른 변수 확장 기록 · 현재 후보에서 제외</summary><p>과거 132개 조합에서는 τ·해제 Δv·λ·시각적 반경 r까지 바꿨습니다. 현재 요구한 동일 변수 세밀 탐색과 다르므로 아래 기록만 보존하고 현재 후보 선정에는 사용하지 않습니다.</p><p><a href="attention_expansion_20261111/plan.json">과거 확장 계획</a> · <a href="attention_expansion_20261111/validation/summary.csv">과거 132개 기록 CSV</a> · <a href="attention_expansion_20261111/RESULTS_INTEGRITY.json">과거 검증 기록</a></p></details></section>'

STYLE='''<style>.protocol-section,.protocol-grid article{border:1px solid #d1dcd5;background:#fff;padding:16px;border-radius:3px}.protocol-section{margin:24px 0}.protocol-section h2{margin:0 0 14px;font-size:23px}.protocol-grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.protocol-grid h3{margin:0}.protocol-grid p,.protocol-grid li{font-size:14px}.wide-table{max-height:500px;overflow:auto;margin:12px 0;border:1px solid #d1dcd5}.wide-table table{border-collapse:collapse;width:100%;font-size:14px;background:#fff}.wide-table th,.wide-table td{padding:10px 12px;text-align:left;border-bottom:1px solid #dce6df;vertical-align:top}.wide-table thead th{position:sticky;top:0;background:#e8efe9;z-index:1}.wide-table th small{display:block;font-weight:400;font-size:12px;color:#53676b;overflow-wrap:anywhere}.wide-table td{font-variant-numeric:tabular-nums}.dense-heatmap{overflow:auto;max-width:100%;margin:12px 0;border:1px solid #d1dcd5;background:#fff}.dense-heatmap:focus-visible{outline:3px solid #b85b19;outline-offset:3px}.comparison-chart{min-width:0;overflow-x:auto}.comparison-chart>svg{min-width:500px}.sweep .wide-table{min-width:650px}.sweep:has(.wide-table){overflow:auto}select:focus-visible,button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid #b85b19;outline-offset:3px}@media(max-width:750px){.protocol-grid{grid-template-columns:1fr}.protocol-section{padding:12px}.wide-table table{min-width:580px}}</style>'''
