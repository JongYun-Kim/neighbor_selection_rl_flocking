"""Extract metric-specific optima from the completed validation grid only.

This is a descriptive secondary analysis. It preserves the original success-first
selection and never ranks or selects parameters using the final evaluation data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd


POLICIES = ("random", "distance", "nearest", "farthest", "highest_degree", "mfnn", "voronoi", "fc")
NAMES = dict(zip(POLICIES, ("무작위", "거리 반경", "가까운 k", "먼 k", "연결 차수", "방향 구역", "보로노이", "전체 이웃 FC")))
METRICS = ("tc_seconds", "E1", "E2")
LABELS = {"tc_seconds": "수렴 시간(초)", "E1": "E1", "E2": "E2"}


def parameter(row):
    p = json.loads(row["parameters_json"])
    policy = row["policy"]
    if policy == "mfnn":
        return p["k"] - 1, f"{p['k'] - 1}구역 (생성자 k={p['k']})"
    if policy == "distance":
        return p["radius_m"], f"R={p['radius_m']:g}m"
    if policy == "random":
        return p["selection_probability"], f"p={p['selection_probability']:g}"
    if policy in ("nearest", "farthest", "highest_degree"):
        key = "beta" if policy == "highest_degree" else "k"
        return p[key], f"{'β' if key == 'beta' else 'k'}={p[key]}"
    return 0, "고정 규칙"


def table(headers, rows):
    return '<div class="scroll"><table><thead><tr>' + ''.join('<th>' + escape(h) + '</th>' for h in headers) + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join('<td>' + str(v) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def number(value):
    return "—" if pd.isna(value) else f"{value:.2f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("artifacts/heuristic_study_20261103"))
    args = parser.parse_args()
    study = args.study.resolve()
    output = study / "metric_optima_20261104"
    output.mkdir(exist_ok=True)
    validation = pd.read_csv(study / "validation/summary.csv")
    episodes = pd.read_csv(study / "validation/episodes.csv", low_memory=False)
    final = pd.read_csv(study / "final/summary.csv").set_index("arm_id")
    frozen = json.loads((study / "frozen_selection.json").read_text())

    # Recompute every selection input from episode-level data, including failures.
    assert set(episodes.seed) == set(range(1000, 1100))
    assert set(validation.arm_id) == set(episodes.arm_id)
    assert not episodes.duplicated(["arm_id", "seed"]).any()
    for _, row in validation.iterrows():
        raw = episodes[episodes.arm_id == row.arm_id]
        successes = raw[raw.success == True]
        failures = raw[raw.success == False]
        assert len(raw) == row.n_runs == 100
        assert len(successes) == row.n_success
        assert failures[list(METRICS)].isna().all().all()
        for metric in METRICS:
            expected = successes[metric].median() if len(successes) else np.nan
            np.testing.assert_allclose(row[metric + "_median"], expected, rtol=1e-12, atol=1e-12, equal_nan=True)
    validation["parameter_number"] = validation.apply(lambda r: parameter(r)[0], axis=1)

    selected = []
    panels = []
    maxima = []
    for floor in (0, 90, 95, 100):
        records = []
        for policy in POLICIES:
            group = validation[validation.policy == policy]
            eligible = group[(group.n_success >= floor) & (group.n_success > 0)]
            cells = [NAMES[policy]]
            for metric in METRICS:
                ranked = eligible.dropna(subset=[metric + "_median"]).sort_values(
                    [metric + "_median", "n_success", "parameter_number", "arm_id"],
                    ascending=[True, False, True, True])
                if ranked.empty:
                    cells.append("해당 없음")
                    continue
                row = ranked.iloc[0]
                ties = ranked[ranked[metric + "_median"] == row[metric + "_median"]].arm_id.tolist()
                _, label = parameter(row)
                result = {"success_floor_percent": floor, "policy": policy, "objective": metric,
                          "arm_id": row.arm_id, "parameters_json": row.parameters_json,
                          "parameter_display": label, "validation_n_success": int(row.n_success),
                          "validation_n": int(row.n_runs), "validation_metric_median": row[metric + "_median"],
                          "tied_arm_ids_json": json.dumps(ties), "final_available": row.arm_id in final.index}
                cells.append(f"<strong>{escape(label)}</strong><br>검증 {number(row[metric + '_median'])} · 성공 {int(row.n_success)}/100")
                if row.arm_id in final.index:
                    heldout = final.loc[row.arm_id]
                    result.update(final_n_success=int(heldout.n_success), final_n=int(heldout.n_runs),
                                  final_metric_median=heldout[metric + "_median"])
                    cells[-1] += f"<br><small>최종 {number(heldout[metric + '_median'])} · 성공 {int(heldout.n_success)}/500</small>"
                else:
                    cells[-1] += "<br><small>최종 평가 없음</small>"
                selected.append(result)
                if floor == 100 and policy not in ("fc", "voronoi"):
                    assert frozen["families"][policy]["representatives"][metric] == row.arm_id
            records.append(cells)
        panels.append(f'<section class="panel" id="floor{floor}"' + (' hidden' if floor else '') + '>' + table(
            ["방법", "시간 중앙값 최소", "E1 중앙값 최소", "E2 중앙값 최소"], records) + '</section>')

    success_records = []
    for policy in POLICIES:
        group = validation[validation.policy == policy]
        best = group[group.n_success == group.n_success.max()].sort_values("parameter_number")
        labels = [parameter(r)[1] for _, r in best.iterrows()]
        maxima.append({"policy": policy, "validation_n_success": int(best.n_success.iloc[0]),
                       "validation_n": 100, "tied_arm_ids": best.arm_id.tolist(), "parameters": labels})
        display = " · ".join(escape(s) for s in labels)
        if len(labels) > 8:
            display = f'<details><summary>{len(labels)}개 설정 동률 · 전체 보기</summary>{display}</details>'
        success_records.append([NAMES[policy], f"{int(best.n_success.iloc[0])}/100", display])

    optima = pd.DataFrame(selected)
    optima.to_csv(output / "by_metric.csv", index=False)
    (output / "success_maxima.json").write_text(json.dumps(maxima, ensure_ascii=False, indent=2), encoding="utf-8")
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "verification_status": "ANALYZED",
        "analysis": "secondary descriptive metric-wise selection using validation seeds only",
        "selection_input": "validation seeds 1000..1099 only; 293 settings; successful-run median",
        "final_use": "lookup of previously completed 500-run results only; no ranking or retuning",
        "tie_break": "metric ascending, validation success count descending, numeric parameter ascending, arm_id ascending; all exact ties retained",
        "success_floors": "observed validation percentages 0/90/95/100; not guaranteed population success rates",
        "validation_episode_summary_recomputed": True,
        "original_success_first_selection_unchanged": True,
        "all_unconstrained_optima_have_existing_final_results": bool(optima[optima.success_floor_percent == 0].final_available.all()),
        "source_sha256": {str(p.relative_to(study)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            study / "validation/summary.csv", study / "validation/episodes.csv", study / "final/summary.csv", study / "frozen_selection.json")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "fallacy_scan_coverage": "11/11; see prior statistical_checks.json; conditional costs and post-hoc scope explicitly disclosed here",
        "limitations": ["N20/L250 and searched grid only; no global optimum claim",
                        "Costs are undefined for failures; lower conditional costs may select rare easy successes",
                        "This secondary analysis was requested after the final report; it does not replace the frozen primary analysis",
                        "Validation winners need not win in the final data; neither statistical superiority nor parameter equivalence is certified",
                        "MFNN local angular-sector rule verified; original full-text formula fidelity remains partial"]}
    (output / "analysis_validation.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    html = '''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>지표별 최적 휴리스틱 파라미터</title><style>
    *{box-sizing:border-box}body{margin:0;background:#f5f7f2;color:#213c42;font:15px/1.8 system-ui,sans-serif;word-break:keep-all}main{max-width:1250px;margin:auto;padding:35px 24px}h1{font-size:32px;letter-spacing:-.04em}h2{margin-top:35px;font-size:23px}.box{padding:18px 22px;background:#dfede5;border-left:4px solid #08746b;margin:23px 0}.scroll{overflow:auto;background:white;border:1px solid #dae4dd;border-radius:10px}table{width:100%;border-collapse:collapse}th,td{padding:15px;border-bottom:1px solid #dae4dd;text-align:left;vertical-align:top;min-width:135px}th{background:#e9f0ea}td small{color:#60726e}a{color:#08746b}select{padding:9px 15px;font:inherit;color:#213c42;margin:10px 0 20px;background:white;border:1px solid #b8cfc3;border-radius:7px}summary{cursor:pointer}p{max-width:1050px}.note{font-size:13px;color:#60726e}footer{margin-top:35px;padding-top:15px;border-top:1px solid #dae4dd;font-size:12px;color:#60726e}[hidden]{display:none!important}</style></head><body><main>
    <p class="note">LOCAL · 2026.11.04 · N=20 / L=250m · 지표별 추가 분석</p><h1>성능지표마다 최적 파라미터는 다릅니다</h1>
    <p>검증 초기 조건 100개에서 각 방법의 시간·E1·E2 중앙값을 각각 최소화했습니다. 성공률을 먼저 최대화하지 않은 결과입니다. 아래 최종 성능은 해당 설정의 기존 500회 평가 결과를 그대로 조회했으며, 최종 점수로 파라미터를 다시 고르지 않았습니다.</p>
    <div class="box"><strong>가까운 이웃: 시간 k=15 · E1 k=12 · E2 k=8</strong><br>방향 구역: 시간 88구역 · E1 101구역 · E2 98구역.<br>거리 방식의 무제약 최솟값은 시간 90m, E1·E2 85m지만 최종 성공은 각각 24/500, 2/500에 그쳤습니다. 낮은 비용을 높은 성공률로 해석하면 안 됩니다.</div>
    <label for="floor"><strong>검증 성공률 하한</strong></label><br><select id="floor"><option value="0">제한 없음 — 지표만 최소화</option><option value="90">검증에서 90% 이상 성공한 후보</option><option value="95">검증에서 95% 이상 성공한 후보</option><option value="100">검증에서 100% 성공한 후보</option></select>
    <p class="note">각 셀은 선정 파라미터 → 검증 중앙값·성공 수 → 최종 중앙값·성공 수 순서입니다. 시간 단위 초, E1 단위 m/s, E2 단위 rad²/s. 모든 시간·비용은 성공 실행에 조건부인 값입니다. 하한은 관측 검증 성공률이며 미래의 성공률 보장이 아닙니다.</p>'''
    html += ''.join(panels)
    html += '<h2>성공률만 최대화하면 — 동률 전체 보존</h2><p>성공률만으로는 하나의 파라미터가 정해지지 않을 수 있습니다. 다음은 검증 데이터의 모든 최대 성공률 설정입니다.</p>' + table(["방법", "최대 검증 성공", "모든 동률 파라미터"], success_records)
    html += '''<h2>앞선 결과와 달라진 이유</h2><p>앞선 주 분석은 성공 횟수를 먼저 최대화하고 그 안에서 시간·비용을 최소화했습니다. 이번 요청에서는 각 성능지표 자체를 최소화했습니다. 성공률 하한을 100%로 바꾸면 앞선 주 분석의 대표 파라미터와 정확히 일치합니다. 예를 들어 가까운 k는 세 지표 모두 19로 바뀝니다.</p><p>완전 통신에서는 모든 후보의 연결 차수가 같고 거리로 동률을 풀기 때문에, 연결 차수 방식은 같은 개수의 가까운 이웃 방식과 같습니다. 방향 구역 수는 실제 이웃 수가 아닙니다. 비어 있지 않은 각 구역에서 최근접 한 명을 선택하며 생성자 k는 구역 수+1입니다.</p>
    <h2>해석 범위와 검증</h2><p>이번 분석은 기존 검증 데이터에서 293개 설정의 중앙값과 성공 수를 에피소드 원자료로 다시 계산해 확인했습니다. 새로운 시뮬레이션은 수행하지 않았습니다. 각 지표의 무제약 최적값은 모두 기존 최종 평가에 포함되어 있습니다. 원래의 선택·실험 결과·통계 검정은 변경하지 않았습니다.</p><p>전체 탐색 범위는 가까운/먼 이웃 k=1~19, 방향 구역 1~128 및 192·256, 반경 5~1000m 중 79개 후보, 확률 0~1 중 25개 후보입니다. 조사하지 않은 값이나 다른 군집 크기에서의 전역 최적을 뜻하지 않습니다. MFNN은 명시된 로컬 구역 규칙을 검증했으며 원전 전문 수식과의 완전한 일치는 미확인입니다.</p><p>검증에서 가장 좋았다는 사실은 최종 평가에서의 우수성을 보장하지 않습니다. 예를 들어 Random E1의 검증 최적 p=.97은 최종 E1=138.07로 p=1의 135.03보다 높았습니다. 가까운 k=15는 검증 성공률 96%였지만 최종 성공률은 90.2%였습니다. 성공한 실행만의 비용에는 생존자 선택 편향이 남습니다.</p><p class="note">통계 오류 11개 범주를 검토한 기존 기록을 유지했습니다. 이번에는 새 유의성 검정을 수행하지 않았으며, 최솟값을 통계적으로 유일한 최적값으로 인증하지 않습니다. 검증 상태: ANALYZED — 원자료 집계 재계산 완료, 새 재현 시뮬레이션 없음.</p>
    <p><a href="by_metric.csv">지표별 최적값 CSV</a> · <a href="success_maxima.json">성공률 동률 전체 JSON</a> · <a href="analysis_validation.json">분석·입력 해시 기록</a> · <a href="../REPORT_KO.html">기존 전체 실험 보고서</a> · <a href="../statistical_checks.json">통계 오류 검토</a></p><footer>검증 seed 1000–1099 / 최종 seed 1500–1999 · 이번 결과는 기존 보고서 이후 요청한 추가 기술 분석입니다. 사전에 고정한 주 분석을 대체하지 않습니다. 로컬 파일만 작성했습니다.</footer></main><script>document.getElementById('floor').addEventListener('change',function(){document.querySelectorAll('.panel').forEach(p=>p.hidden=p.id!=='floor'+this.value)});</script></body></html>'''
    (output / "REPORT_KO.html").write_text(html, encoding="utf-8")
    print(json.dumps({"report": str(output / "REPORT_KO.html"), "selection_rows": len(selected),
                      "all_unconstrained_optima_have_final_results": metadata["all_unconstrained_optima_have_existing_final_results"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
