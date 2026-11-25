"""Embed native-step episode replays in the standalone visual report."""
import json,hashlib,base64
from pathlib import Path
from eval.heuristic_report_names import SHORT

def trajectory_parts(root,number='08'):
    """Return (style, section, tail scripts) or None; method names are shown in English."""
    directory=root/'nonfc_trajectory_cases_20261112'
    if not (directory/'RESULTS_INTEGRITY.json').exists():return None
    proof=json.loads((directory/'RESULTS_INTEGRITY.json').read_text())
    source=directory/'viewer_data.json'
    assert proof['all_checks_passed'] and hashlib.sha256(source.read_bytes()).hexdigest()==proof['viewer_sha256']
    dense_proof=json.loads((directory/'DENSE_RESULTS_INTEGRITY.json').read_text())
    dense_source=directory/'dense_viewer_data.json'
    assert dense_proof['all_checks_passed'] and dense_proof['source_viewer_sha256']==proof['viewer_sha256']
    assert hashlib.sha256(dense_source.read_bytes()).hexdigest()==dense_proof['manifest_sha256']
    data=json.loads(dense_source.read_text());n=len(data['cases'])
    explanation_source=directory/'explanation_manifest.json'
    explanation_proof=json.loads((directory/'EXPLANATION_INTEGRITY.json').read_text())
    assert explanation_proof['all_checks_passed'] and explanation_proof['source_dense_manifest_sha256']==dense_proof['manifest_sha256']
    assert hashlib.sha256(explanation_source.read_bytes()).hexdigest()==explanation_proof['manifest_sha256']
    explanations=json.loads(explanation_source.read_text())
    # Display names only; the verified manifest on disk keeps its original labels.
    for policy,item in data['coverage'].items():item['name']=SHORT[policy]
    for case in data['cases']:case['name']=SHORT[case['policy']]
    for view in data['views'].values():
        if view.get('parameter_label'):view['parameter_label']=view['parameter_label'].replace('(최근접 동작)','(k-NN과 동일)')
    series=[]
    for case in data['cases']:
        compressed=(directory/case['series_path']).read_bytes()
        assert hashlib.sha256(compressed).hexdigest()==case['series_sha256']
        series.append(f'<script id="trajectory-series-{case["id"]}" type="application/octet-stream">{base64.b64encode(compressed).decode("ascii")}</script>')
        if case['id'] in explanations['cases']:
            evidence=explanations['cases'][case['id']]
            compressed=(directory/evidence['path']).read_bytes()
            assert hashlib.sha256(compressed).hexdigest()==evidence['sha256']
            series.append(f'<script id="trajectory-explanation-{case["id"]}" type="application/octet-stream">{base64.b64encode(compressed).decode("ascii")}</script>')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    explanation_payload=json.dumps(explanations,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/')
    section=f'''<section id="trajectory-cases" aria-labelledby="trajectory-title"><h2 id="trajectory-title">{number} · 실제 에피소드 · 궤적과 이웃 선택</h2>
<p>성능 비교의 <b>‘FC와 다른 설정 중 최적 · 검증 성공률 하한 없음’</b> 보기에서 고른 설정에 해당하는 <b>{n}개 실제 사례</b>입니다. FC와 동일해지는 설정은 빼고 FC 자체만 기준으로 남겼습니다. 휴리스틱과 선정 지표를 고르면 비교 그래프와 같은 설정의 에피소드만 표시합니다.</p>
<p class="hint">그래프의 시간·E1·E2는 성공 에피소드의 중앙값이며 특정 한 에피소드의 값이 아닙니다. 기본 사례는 해당 설정의 중앙값에 가장 가까운 성공 에피소드입니다. 같은 설정 내 최소값 사례와 실패 유형별 사례도 선택할 수 있습니다. 사례 간 seed가 달라 직접적인 짝 비교는 아닙니다. 미선정 지표는 궤적을 표시하지 않습니다. Active Search는 무작위 분기인 이력 1을 제외한 고정 규칙이며, 수렴한 실행이 없어도 고정 기준의 실패 사례를 볼 수 있습니다.</p>
<div id="tr-section-anchor" tabindex="-1"></div><div class="trajectory-controls"><label>휴리스틱<select id="tr-method"></select></label><label>선정 지표<select id="tr-objective"><option value="success">최종 성공률</option><option value="tc_seconds" selected>수렴 시간</option><option value="E1">회전 비용 E1</option><option value="E2">제어 에너지 E2</option></select></label><label class="case-picker">에피소드 사례<select id="tr-case"></select></label></div>
<div id="tr-selected-setting" class="trajectory-meta" aria-live="polite"></div><p id="tr-coverage" class="hint"></p><p id="tr-empty" class="callout" role="status" hidden></p><div id="tr-player"><p class="hint">아래 수치는 현재 선택한 단일 에피소드의 결과입니다.</p><div id="tr-meta" class="trajectory-meta"></div><div id="tr-summary" class="trajectory-summary"></div>
<div class="trajectory-controls"><button id="tr-play" type="button">재생</button><button id="tr-start" type="button">처음으로</button><button id="tr-onset" type="button">수렴 시점</button><button id="tr-rule-event" type="button" hidden>첫 규칙 전환</button><label>재생 속도<select id="tr-speed"><option value="0.25">0.25배</option><option value="0.5">0.5배</option><option value="1" selected>1배</option><option value="5">5배</option><option value="20">20배</option><option value="60">60배</option></select></label><label>표시 구간<select id="tr-horizon"><option value="onset">수렴 검출 + 20초</option><option value="full">전체 600초</option></select></label><label>선택 개체<select id="tr-agent"></select></label><label>이웃 보기<select id="tr-zoom"><option value="all">현재 전체 배치</option><option value="ego">선택 개체·이웃 확대</option></select></label></div><p id="tr-event-note" class="hint" hidden></p>
<div class="trajectory-time"><label for="tr-time">시간 이동</label><input id="tr-time" type="range" min="0" max="6000" value="0" step="1" aria-describedby="tr-time-help"><output id="tr-stamp" for="tr-time tr-time-input"></output><div class="trajectory-step"><button id="tr-prev" type="button" aria-label="0.1초 이전으로">−0.1초</button><button id="tr-next" type="button" aria-label="0.1초 다음으로">+0.1초</button><label for="tr-time-input">시간(초)</label><input id="tr-time-input" type="number" inputmode="decimal" min="0" max="600" step="0.1" value="0" aria-describedby="tr-time-help"></div></div>
<p id="tr-time-help" class="hint">0.1초 단위 실제 기록 · 슬라이더의 좌우 방향키 또는 ±0.1초 버튼으로 한 단계씩 이동합니다. 시간을 직접 입력한 뒤 Enter를 눌러 이동할 수도 있습니다.</p>
<div class="trajectory-panes"><figure><figcaption>이동 궤적 · 현재 시점까지</figcaption><canvas id="tr-scene" role="img" aria-label="전체 개체 이동 궤적과 선택 개체의 현재 이웃"></canvas></figure><figure><figcaption>현재 이웃 선택 · 개체를 눌러 기준 변경</figcaption><canvas id="tr-local" role="img" aria-label="현재 선택 이웃과 방법별 선택 기준 도형" aria-describedby="tr-rule-title tr-rule-summary tr-rule-legend"></canvas></figure></div>
<p class="trajectory-legend"><span class="ego-key">주황: 선택 개체</span><span class="neighbor-key">초록 테두리·연결선: 선택된 이웃</span><span>회색: 나머지 개체</span></p><p id="tr-neighbors" class="trajectory-neighbors"></p>
<div class="trajectory-interpretation"><div class="trajectory-rule"><h3 id="tr-rule-title"></h3><p id="tr-rule-summary"></p><div id="tr-rule-facts" class="trajectory-rule-facts"></div><p id="tr-rule-legend" class="hint"></p><label class="trajectory-probe-label">자세히 비교할 후보<select id="tr-probe" aria-describedby="tr-probe-help"></select></label><p id="tr-probe-help" class="hint">보라 마름모: 비교 후보 · 후보를 바꿔도 주황 기준 개체는 유지됩니다.</p><div id="tr-probe-detail" class="trajectory-probe-detail"></div></div><div class="trajectory-evidence"><h3>후보별 선택 근거 · 현재 시점</h3><p id="tr-rule-note" class="hint"></p><div class="trajectory-evidence-table" tabindex="0" role="region" aria-label="후보별 선택 기준과 실제 선택 비교 표"><table><thead id="tr-evidence-head"></thead><tbody id="tr-evidence"></tbody></table></div></div></div>
<div id="tr-status" class="trajectory-status" aria-label="현재 수렴 조건"></div><canvas id="tr-diagnostic" role="img" aria-label="시간에 따른 정렬 연결 공간 안정 조건 충족"></canvas><p class="hint">조건 타임라인: 초록 = 유지 윈도우 충족, 옅은 갈색 = 미충족(초기 윈도우 미완성 포함). 실패 유형은 600초 전체에서 각 유지 조건이 한 번이라도 충족됐는지로 분류합니다. 이는 판정 조건의 진단이며 물리적 실패 원인을 확정하는 것은 아닙니다.</p>
<details><summary>개체별 선택·거리 표</summary><div class="trajectory-agent-table"><table><thead><tr><th>개체 ID · 클릭해서 선택</th><th>현재 선택</th><th>선택 개체와 거리</th></tr></thead><tbody id="tr-agents"></tbody></table></div></details>
<p class="hint">시뮬레이션과 화면 모두 0.1초 간격입니다. 에피소드마다 0~600초의 6,001개 상태를 표시하며 중간 시점 보간은 사용하지 않습니다. 연결선은 상태 t에서 계산해 다음 상태로 진행하는 실제 제어 이웃입니다. 자기 연결은 생략하며 600초 종료 상태에는 다음 제어 선택이 없습니다. 화면 좌표만 1mm 단위로 반올림했고 원시 기록은 보존했습니다.</p>
<p><a id="tr-raw" href="#trajectory-cases">현재 사례 원시 궤적 NPZ</a> · <a href="nonfc_trajectory_cases_20261112/selection.json">사례 선정 및 실패 유형별 집계</a> · <a href="nonfc_trajectory_cases_20261112/RESULTS_INTEGRITY.json">원래 성능값 재현 검증</a> · <a href="nonfc_trajectory_cases_20261112/DENSE_RESULTS_INTEGRITY.json">0.1초 기록 내보내기 검증</a> · <a href="nonfc_trajectory_cases_20261112/EXPLANATION_INTEGRITY.json">선택 규칙·전환 상태 재현 검증</a></p></div></section>'''
    style='''
<style>#trajectory-cases{margin-top:40px}
[data-replay-policy]{cursor:pointer}
[data-replay-policy]:hover .label{text-decoration:underline}
[data-replay-policy]:focus{outline:2px solid #b85b19}
#tr-section-anchor{scroll-margin-top:20px}
.trajectory-controls{display:flex;gap:10px;align-items:end;flex-wrap:wrap;margin:16px 0}
.trajectory-controls label{display:grid;gap:4px;font-size:13px;font-weight:650}
.trajectory-controls select{max-width:100%;min-height:44px;padding:8px}
.case-picker{flex:1;min-width:230px}
.trajectory-controls button,.trajectory-step button,.trajectory-agent-table button,.trajectory-evidence-table button{font:inherit;min-height:44px;min-width:44px;padding:7px 13px;border:1px solid #8ca49b;border-radius:3px;background:#fff;color:#173c46;cursor:pointer}
.trajectory-controls button:hover,.trajectory-step button:hover,.trajectory-agent-table button:hover,.trajectory-evidence-table button:hover{background:#e3eee7}
#tr-play{background:#176d5e;color:#fff;min-width:86px}
.trajectory-controls button:disabled,.trajectory-step button:disabled{opacity:.45;cursor:default}
.trajectory-meta{border-left:3px solid #087e6c;padding:8px 12px;background:#fff;font-size:14px}
.trajectory-meta span{display:block;overflow-wrap:anywhere}
.trajectory-summary{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:12px 0}
.trajectory-summary span{padding:10px;background:#fff;border:1px solid #d2ded6;font-size:12px}
.trajectory-summary b{display:block;font-size:19px;color:#173f4b}
.trajectory-time{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:14px 0}
.trajectory-time input[type="range"]{flex:1;min-width:100px;min-height:44px;accent-color:#087e6c}
.trajectory-time output{font-variant-numeric:tabular-nums;min-width:135px}
.trajectory-panes{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start}
.trajectory-panes figure{margin:0;border:1px solid #cbd9cf;background:white;min-width:0}
.trajectory-panes figcaption{padding:8px 12px;font-size:14px;font-weight:700;border-bottom:1px solid #dce6df}
.trajectory-panes canvas{display:block;width:100%;aspect-ratio:1/1;max-height:550px}
.trajectory-legend{display:flex;flex-wrap:wrap;gap:8px 18px;font-size:13px}
.ego-key{color:#9b4016;font-weight:700}
.neighbor-key{color:#076b5c;font-weight:700}
.trajectory-neighbors{background:#fff;padding:10px 12px;border-left:3px solid #087e6c;overflow-wrap:anywhere}
.trajectory-status{display:grid;grid-template-columns:repeat(3,1fr);gap:8px}
.trajectory-status div{border-left:4px solid #ab634d;background:#f6eae5;padding:8px;font-size:13px}
.trajectory-status .pass{border-color:#167e69;background:#e4f1e9}
.trajectory-status span{display:block}
#tr-diagnostic{width:100%;height:115px;display:block;margin:12px 0}
.trajectory-agent-table{max-height:330px;overflow:auto}
.trajectory-agent-table table{width:100%;border-collapse:collapse;font-size:14px}
.trajectory-agent-table td,.trajectory-agent-table th{padding:6px 12px;border-bottom:1px solid #d1ded4;text-align:left}
.trajectory-agent-table .selected{background:#dfefe6}
#trajectory-cases details>summary{cursor:pointer;min-height:44px;padding:8px 0}
@media(max-width:750px){.trajectory-panes{grid-template-columns:1fr}
.trajectory-summary{grid-template-columns:1fr 1fr}
.trajectory-status{grid-template-columns:1fr}
.trajectory-time{flex-wrap:wrap}
.trajectory-time input[type="range"]{flex-basis:calc(100% - 90px)}
.trajectory-controls .case-picker{flex-basis:100%}
.trajectory-controls label{max-width:100%}
.trajectory-panes canvas{max-height:none}
}
.trajectory-step{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
.trajectory-step label{font-size:13px}
.trajectory-step input{box-sizing:border-box;width:100px;min-height:44px;padding:8px;border:1px solid #8ca49b;border-radius:3px;font:inherit;font-variant-numeric:tabular-nums}
#trajectory-cases button:focus-visible,#trajectory-cases input:focus-visible,#trajectory-cases select:focus-visible{outline:2px solid #a74612;outline-offset:2px}
#tr-player[hidden],#tr-empty[hidden]{display:none}
.trajectory-interpretation{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:12px;margin:16px 0;align-items:start}
.trajectory-rule{padding:12px;border:1px solid #d2ded6;min-width:0;background:#faf9f5;font-size:14px;line-height:1.55}
.trajectory-rule h3,.trajectory-evidence h3{font-size:16px;margin:0 0 8px;color:#263e47}
.trajectory-rule p{margin:6px 0 10px}
.trajectory-rule-facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:6px;margin:8px 0}
.trajectory-rule-facts div{border-left:3px solid #765198;padding:5px 8px;background:#fff}
.trajectory-rule-facts small{display:block;color:#52616a;font-size:12px}
.trajectory-rule-facts b{font-size:14px;overflow-wrap:anywhere}
.trajectory-probe-label{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-weight:600}
.trajectory-probe-label select{font:inherit;min-height:44px;padding:6px 10px;max-width:100%;border:1px solid #8ca49b;border-radius:3px}
.trajectory-probe-detail{border-left:3px solid #765198;background:white;padding:8px 10px;font-size:13px}
.trajectory-probe-detail p{margin:7px 0 0}
.tr-probe-bars{display:grid;grid-template-columns:auto minmax(100px,1fr);gap:6px 10px;align-items:center;margin-top:8px}
.tr-probe-bars>div{display:flex;align-items:center;gap:8px;font-variant-numeric:tabular-nums}
.tr-evidence-bar{display:inline-block;position:relative;flex:1;min-width:45px;height:8px;background:#e9e4ed;vertical-align:middle;margin-right:6px}
.tr-evidence-bar>span{display:block;height:100%}
.trajectory-evidence{margin:0;padding:12px;min-width:0;border:1px solid #cbd9cf;background:#fff}
.trajectory-evidence-table{max-height:380px;overflow:auto;border:1px solid #d2ded6}
.trajectory-evidence-table table{width:100%;border-collapse:separate;border-spacing:0;font-size:13px;font-variant-numeric:tabular-nums}
.trajectory-evidence-table th{position:sticky;top:0;z-index:1;background:#eef1eb;text-align:left;font-weight:700}
.trajectory-evidence-table td,.trajectory-evidence-table th{padding:6px 10px;border-bottom:1px solid #d2ded6;white-space:nowrap}
.trajectory-evidence-table .selected{background:#e5f2eb}
.trajectory-evidence-table .probe td{border-top:1px solid #765198;border-bottom:1px solid #765198}
.trajectory-evidence-table button[aria-pressed="true"]{border:2px solid #765198;color:#4d3268}
.trajectory-evidence-table .tr-probability{min-width:150px}
.tr-probability .tr-evidence-bar{width:65px}
@media(max-width:950px){.trajectory-interpretation{grid-template-columns:1fr}}
@media(max-width:750px){.trajectory-rule-facts{grid-template-columns:1fr 1fr}.trajectory-rule{padding:10px}.trajectory-evidence{padding:8px}.tr-probe-bars{grid-template-columns:1fr}.trajectory-rule h3{font-size:15px}}
</style>'''
    script='\n'.join((Path(__file__).parent/'visual_assets'/name).read_text() for name in ('trajectory_codec.js','trajectory_selection_geometry.js','trajectory_selection_explanation.js','trajectory_viewer.js'))
    tail=(f'<script id="trajectory-data" type="application/json">{payload}</script><script id="trajectory-explanation-data" type="application/json">{explanation_payload}</script>'
          +''.join(series)+f'<script>{script}</script>')
    return style,section,tail
