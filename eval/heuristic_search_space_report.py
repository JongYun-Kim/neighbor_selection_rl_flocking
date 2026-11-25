"""Build the method-by-method search-space table from completed validation grids."""
import csv,html,json,math
from eval.heuristic_report_extension import load_wide, axis_text
from eval.heuristic_report_names import ORDER, SHORT, FULL

METHODS=[(key,SHORT[key],FULL[key]) for key in ORDER]

def load(path):
    with path.open() as stream:rows=list(csv.DictReader(stream))
    groups={}
    for row in rows:
        assert int(row['n_runs'])==100
        groups.setdefault(row['policy'],[]).append(json.loads(row['parameters_json']))
    return groups

def signature(params):return {json.dumps(p,sort_keys=True) for p in params}
def values(grid,key,transform=lambda x:x):return sorted({transform(p[key]) for p in grid})
def joined(items):return ', '.join(f'{v:g}' if isinstance(v,(int,float)) else str(v) for v in items)
def segment(lead,body):return '<p><b>'+html.escape(lead)+'</b> '+html.escape(body)+'</p>'

def search_space_section(root):
    basic=load(root/'validation/summary.csv')
    previous=load(root/'extra_five_parameter_sweep_20261105/validation/summary.csv')
    current=load_wide(root);pending=current['kind']=='dense_pending'
    expanded=load(current['directory']/'validation/summary.csv')
    expanded['active_search']=[p for p in expanded['active_search'] if p['time_window']>=2]
    if current.get('mti'):expanded['mti']=load(current['mti']['directory']/'validation/summary.csv')['mti']
    old={**basic,**previous};latest={**basic,**expanded}
    assert set(old)==set(latest)=={p for p,_,_ in METHODS}
    for policy in old:
        if policy!='active_search':assert signature(old[policy])<=signature(latest[policy])
    # These checks keep compact range notation exactly equal to the stored grid.
    assert values(old['random'],'selection_probability')==sorted({round(i/20,2) for i in range(21)}|{.96,.97,.98,.99})
    radii=set(range(5,251,5))|set(range(275,501,25))|{600,800,1000}|set(range(165,176))|set(range(185,196))
    assert set(values(old['distance'],'radius_m'))==radii
    assert values(old['mfnn'],'k',lambda x:x-1)==list(range(1,129))+[192,256]
    for p,key in [('nearest','k'),('farthest','k'),('highest_degree','beta')]:assert values(old[p],key)==list(range(1,20))
    assert all(p['time_interval']==1 and p['velocity_diff_threshold']==.2 and p['scaling_factor']==100 for p in expanded['motion_salience'])
    assert all(p['lambda_coef']==3 and p['beta']==.5 for p in expanded['gazing_preference'])
    assert all(p['robot_radius_m']==1 for p in expanded['visual_attention'])
    old_text={
      'fc':segment('고정 규칙','유효한 외부 이웃 전체 선택. 탐색 파라미터 없음.'),
      'random':segment('선택 확률 p','0–1 (0.05 간격) ∪ {0.96, 0.97, 0.98, 0.99}'),
      'distance':segment('반경 R (m)','5–250 (5m 간격), 275–500 (25m 간격), {600, 800, 1000}')+segment('세밀 탐색 추가','165–175, 185–195 (각 1m 간격). 중복값 제외.'),
      'nearest':segment('외부 이웃 수 k','1–19, 1명 간격'),
      'farthest':segment('외부 이웃 수 k','1–19, 1명 간격'),
      'highest_degree':segment('선택 수 β','1–19, 1명 간격'),
      'voronoi':segment('고정 규칙','보로노이 인접성으로 결정. 탐색 파라미터 없음.'),
      'mfnn':segment('방향 구역 수 s','1–128 (1구역 간격) ∪ {192, 256}')+segment('코드 파라미터','k=s+1 → k=2–129, 193, 257. 구역 수는 이웃 수가 아님.'),
      'mti':segment('k × R','{12, 19} × {60, 120, 190}m')+segment('고정','전환 문턱 a=0.1rad, b=0.5rad'),
      'active_search':segment('과거 평가 기록','이력 길이 time_window={1,10}스텝. 이력 1은 무작위 1명 선택이므로 현재 후보에서 제외.')+segment('현재 고정 규칙','이력 2 이상은 같은 직전 관측 규칙. 평가된 이력 10을 대표로 사용; alignment_enabled=true, search_enabled=true'),
      'motion_salience':segment('k × C','{7, 12, 19} × {1, 100, 350}')+segment('고정','이력 τ=1초, 집중 해제 Δv=0.2m/s, 점수 배율=100'),
      'gazing_preference':segment('선호 각도 θg','{−60°, 0°, 60°}')+segment('고정','집중 지수 λ=3, β=0.5 (이웃 선택에 미사용)'),
      'visual_attention':segment('선호 지수 α','{0.5, 1, 2}')+segment('고정','시각적 반경 r=1m')}
    extended={
      'active_search':segment('현재 고정 규칙 1개','이력 2·5·10·20·50·100은 모두 직전 0.1초 관측을 비교. 보로노이처럼 별도 최적 파라미터 탐색 대상에서 제외.')+segment('대표 평가 결과','이력 10: 검증 0/100, 최종 0/500. 동등한 이력 길이를 각각 100회·500회 평가한 것은 아님. 이력 1의 과거 결과는 현재 비교·궤적에서 제외.'),
      'motion_salience':segment('k × C','k='+axis_text(values(expanded['motion_salience'],'k_neighbors'))+' × C='+axis_text(values(expanded['motion_salience'],'motion_salience_threshold')))+segment('고정','τ=1초, 해제 Δv=0.2m/s, 배율=100. τ·Δv 확장 후보 제외.'),
      'gazing_preference':segment('θg만 탐색',axis_text(values(expanded['gazing_preference'],'theta_g',lambda x:x*180/math.pi))+'°')+segment('고정','λ=3, β=0.5. λ 확장 후보 제외.'),
      **({'mti':segment('k × R','k='+axis_text(values(expanded['mti'],'k'))+' × R='+axis_text(values(expanded['mti'],'radius_m'))+'m')+segment('고정','전환 문턱 a=0.1rad, b=0.5rad')} if current.get('mti') else {}),
      'visual_attention':segment('α만 탐색',axis_text(values(expanded['visual_attention'],'selection_preference')))+segment('고정','시각적 반경 r=1m. 반경 확장 후보 제외.')}
    # Multidimensional full products, including fixed parameters.
    for p,keys in [('mti',('k','radius_m')),('gazing_preference',('theta_g','lambda_coef')),('visual_attention',('selection_preference','robot_radius_m'))]:
        for source in (old,latest):
            assert len(source[p])==math.prod(len(values(source[p],k)) for k in keys)
    output=['''<section id="search-space" class="appendix" aria-labelledby="search-space-title"><h2 id="search-space-title">부록 A · 파라미터 탐색 공간</h2>
<p>방법마다 검증 seed 100개(1000–1099)로 평가한 파라미터 범위입니다. 1차 탐색 뒤 같은 변수를 더 촘촘히 나눈 최종 범위에서 대표 설정을 골랐습니다. Active Search는 이력 1을 제외하고 이력 10을 고정 기준으로 씁니다.</p>
<p class="hint" id="search-space-notes">각 설정은 100회(seed 1000–1099) 평가했습니다. 최종 평가는 선정된 설정에 한해 500회(seed 1500–1999)입니다. ‘×’는 모든 조합, ‘∪’는 중복을 제외한 합집합입니다. 1차 설정 수에는 Active Search 이력 1의 과거 기록이 포함되며, 최종 범위에서는 제외합니다.</p>
<div class="search-space-scroll" role="region" aria-label="방법별 파라미터 탐색 공간 표" tabindex="0"><table aria-describedby="search-space-notes"><caption>검증 seed 1000–1099 기록 기준</caption><colgroup><col class="search-method"><col class="search-before"><col class="search-after"><col class="search-count"></colgroup><thead><tr><th scope="col">방법</th><th scope="col">1차 탐색</th><th scope="col">최종 탐색 범위</th><th scope="col">설정 수<br>1차 → 최종</th></tr></thead><tbody>''']
    for policy,short,full in METHODS:
        a,b=len(old[policy]),len(latest[policy])
        assert policy in extended or signature(old[policy])==signature(latest[policy])
        count_note='고정 1개 · 무작위 이력 1 제외' if policy=='active_search' else f'추가 {b-a}개'
        subtitle=html.escape(full) if full!=short else ''
        output.append(f'<tr data-search-policy="{policy}" data-previous-count="{a}" data-expanded-count="{b}"><th scope="row">{html.escape(short)}<small>{subtitle}</small></th><td>{old_text[policy]}</td><td>{extended.get(policy,"1차 탐색과 동일")}</td><td class="search-count-value"><b>{a} → {b}</b><small>{count_note}</small></td></tr>')
    a=sum(map(len,old.values()));b=sum(map(len,latest.values()))
    output.append(f'''</tbody><tfoot><tr><th scope="row">전체</th><td>13개 방법 · {a:,}개 설정</td><td>최종 {b:,}개 설정 · 이력 1 제외</td><td><b>{a:,} → {b:,}</b></td></tr></tfoot></table></div>
<p class="hint">탐색 후보에는 FC와 동일해지는 설정도 포함됩니다. ‘FC와 다른 설정 중 최적’ 보기에서는 이 후보들을 선정에서 빼고 FC 자체만 기준으로 남깁니다. 완전 통신에서 Highest Degree β는 k-NN k=β와 같으며, FC 동일 설정·동등 설정의 기록 재사용도 있으므로 설정 수 × 100을 서로 독립적인 신규 실행 수로 해석하면 안 됩니다.</p>
<p><a href="validation/summary.csv">개수·거리·공간 구조 계열 탐색 CSV</a> · <a href="extra_five_parameter_sweep_20261105/validation/summary.csv">상태 전환·지각 계열 1차 탐색 CSV</a> · <a href="#expanded-search">세밀 탐색 기록</a></p></section>''')
    if pending:output.insert(1,'<p class="callout">기존 변수 세밀 탐색이 실행 중입니다. 이 표는 현재 완료된 동일 변수 기록만 표시합니다. 새 계획의 값과 고정 조건은 아래 실행 상태 표에서 확인할 수 있습니다.</p>')
    return ''.join(output)

STYLE='''<style>.search-space-scroll{overflow:auto;max-height:720px;margin:14px 0;border:1px solid var(--line);background:#fff}.search-space-scroll:focus-visible{outline:3px solid #b85b19;outline-offset:3px}.search-space-scroll table{width:100%;min-width:860px;border-collapse:separate;border-spacing:0;table-layout:fixed;font-size:14px;line-height:1.65}.search-space-scroll caption{text-align:left;padding:10px 12px;color:var(--muted);font-size:13px}.search-space-scroll th,.search-space-scroll td{padding:10px 12px;border-bottom:1px solid var(--line);vertical-align:top;text-align:left;overflow-wrap:anywhere}.search-space-scroll thead th{position:sticky;top:0;z-index:2;background:#e8efe9}.search-space-scroll tbody th{background:#f7f9f5}.search-space-scroll small{display:block;color:#53676b;font-size:12px;font-weight:400}.search-space-scroll p{margin:0 0 6px}.search-space-scroll p:last-child{margin-bottom:0}.search-space-scroll tfoot th,.search-space-scroll tfoot td{background:#e8efe9;border-bottom:0}.search-method{width:16%}.search-before{width:32%}.search-after{width:40%}.search-count{width:12%}.search-count-value{font-variant-numeric:tabular-nums;white-space:nowrap}.search-count-value small{white-space:normal}@media print{.search-space-scroll{max-height:none;overflow:visible}.search-space-scroll table{min-width:0;table-layout:auto}.search-space-scroll thead th{position:static}}</style>'''
