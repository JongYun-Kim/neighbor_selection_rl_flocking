"""Render the completed local heuristic study as an offline Korean HTML report."""
from __future__ import annotations

import argparse
import base64
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval.heuristic_study_analysis import METRICS

NAMES = {"fc":"FC · 전체 이웃", "random":"Random · 무작위", "distance":"Distance · 반경",
         "nearest":"Nearest-k · 가까운 k명", "farthest":"Farthest-k · 먼 k명",
         "voronoi":"Voronoi · 보로노이", "highest_degree":"Highest Degree · 연결 차수",
         "mfnn":"MFNN · 방향 구역"}
METRIC_NAMES = {"tc_seconds":"수렴 시간", "E1":"회전 비용 E1", "E2":"제어 에너지 E2"}
COLORS = {"tc_seconds":"#08746b", "E1":"#bf6729", "E2":"#7564aa"}
STYLE = {"font.family":"DejaVu Sans", "font.size":10, "axes.spines.top":False,
         "axes.spines.right":False, "axes.edgecolor":"#b7c4bf", "text.color":"#233c43",
         "axes.labelcolor":"#233c43", "xtick.color":"#52696d", "ytick.color":"#52696d",
         "grid.color":"#dce5e0", "grid.alpha":.65, "figure.facecolor":"white",
         "axes.facecolor":"white"}


def params(row):
    return json.loads(row["parameters_json"])


def parameter_value(row):
    p = params(row)
    if row["policy"] in ("nearest", "farthest"):
        return p["k"]
    if row["policy"] == "highest_degree":
        return p["beta"]
    if row["policy"] == "mfnn":
        return p["k"] - 1
    if row["policy"] == "distance":
        return p["radius_m"]
    if row["policy"] == "random":
        return p["selection_probability"]
    return np.nan


def parameter_label(row):
    value = parameter_value(row)
    if row["policy"] == "mfnn":
        return f"{int(value)}구역 (k={int(value)+1})"
    if row["policy"] == "distance":
        return f"R={value:g}m"
    if row["policy"] == "random":
        return f"p={value:g}"
    if row["policy"] in ("nearest", "farthest", "highest_degree"):
        return f"{'β' if row['policy']=='highest_degree' else 'k'}={int(value)}"
    return "고정 규칙"


def number(value, digits=2):
    return "—" if pd.isna(value) else f"{value:.{digits}f}"


def interval(row, metric):
    return f"{number(row[metric+'_median'])} [{number(row[metric+'_q25'])}, {number(row[metric+'_q75'])}]"


def pvalue(value):
    if pd.isna(value):
        return "—"
    return f"{value:.2e}" if 0 < value < .0001 else f"{value:.4f}"


def embedded_image(path):
    return "data:image/png;base64," + base64.b64encode(Path(path).read_bytes()).decode()


def parameter_plot(policy, validation, family, output):
    group = validation[validation.policy == policy].copy()
    group["x"] = group.apply(parameter_value, axis=1)
    group = group.sort_values("x")
    axes_labels = {"nearest":"Number of external nearest neighbors k",
                   "farthest":"Number of external farthest neighbors k",
                   "highest_degree":"Number of highest-degree external neighbors beta",
                   "random":"Independent selection probability p", "distance":"Physical radius R [m]",
                   "mfnn":"Number of angular sectors m (constructor k=m+1)"}
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), constrained_layout=True)
        x = group.x.to_numpy()
        ax = axes[0, 0]
        ax.plot(x, group.success_rate, color="#08746b", marker=".", linewidth=1.4)
        ax.fill_between(x, group.success_wilson95_low.to_numpy(), group.success_wilson95_high.to_numpy(),
                        color="#08746b", alpha=.12, label="Wilson 95% interval")
        ax.set(title="Validation success rate (all 100 seeds)", ylim=(-.02, 1.04))
        ax.legend(fontsize=8, loc="lower right")
        for axis, metric in zip(axes.flat[1:], METRICS):
            median = group[metric+"_median"].to_numpy()
            axis.plot(x, median, color=COLORS[metric], marker=".", linewidth=1.3)
            axis.fill_between(x, group[metric+"_q25"].to_numpy(), group[metric+"_q75"].to_numpy(),
                              color=COLORS[metric], alpha=.1)
            axis.set_title({"tc_seconds":"Convergence time [s]", "E1":"Turning cost E1", "E2":"Control energy E2"}[metric]
                           + " (successes; median / IQR)")
        by_id = group.set_index("arm_id")
        for axis in axes.flat:
            if policy in ("distance", "mfnn"):
                axis.set_xscale("log", base=2 if policy == "mfnn" else 10)
            elif policy in ("nearest", "farthest", "highest_degree"):
                axis.set_xticks(range(1,20,2))
            for metric, selected in family["representatives"].items():
                if selected is not None:
                    axis.axvline(by_id.loc[selected, "x"], color=COLORS[metric], linewidth=1,
                                 linestyle="--", alpha=.75)
            axis.set_xlabel(axes_labels[policy])
            axis.grid(axis="y")
        markers = [plt.Line2D([], [], color=COLORS[key], linestyle="--", label=key+" representative") for key in METRICS]
        fig.legend(handles=markers, loc="outside lower center", ncol=3, fontsize=9)
        fig.suptitle(policy + ": held-out outcomes were not used for parameter selection", fontsize=13)
        path = output / (policy + "_parameter_sweep.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


def comparison_plot(summary, output):
    display = summary.copy().sort_values(["policy", "arm_id"])
    y = np.arange(len(display))
    labels = display.arm_id.tolist()
    height = max(6.2, .34 * len(display) + 1.6)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(16, height), sharey=True, constrained_layout=True)
        rates = display.success_rate.to_numpy()
        axes[0].errorbar(rates, y, xerr=np.maximum(0, np.stack([
            rates-display.success_wilson95_low.to_numpy(), display.success_wilson95_high.to_numpy()-rates])),
            fmt="o", color="#08746b", markersize=4, capsize=2)
        axes[0].set(title="Success rate / Wilson 95%", xlim=(-.02, 1.04))
        for ax, metric in zip(axes[1:], METRICS):
            median = display[metric+"_median"].to_numpy()
            good = np.isfinite(median)
            ax.errorbar(median[good], y[good], xerr=np.stack([
                median[good]-display[metric+"_q25"].to_numpy()[good],
                display[metric+"_q75"].to_numpy()[good]-median[good]]), fmt="o", markersize=4,
                color=COLORS[metric], capsize=2)
            ax.set_title({"tc_seconds":"Time [s] / median, IQR", "E1":"E1 / median, IQR", "E2":"E2 / median, IQR"}[metric])
        axes[0].set_yticks(y, labels, fontsize=8)
        axes[0].invert_yaxis()
        for axis in axes:
            axis.grid(axis="x")
        fig.suptitle("Independent final evaluation: 500 paired initial conditions, N=20", fontsize=14)
        path = output / "final_comparison.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


def table(headers, rows):
    return '<div class="table-wrap"><table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("artifacts/heuristic_study_20261103"))
    args = parser.parse_args()
    root = args.outdir.resolve()
    selection = json.loads((root/"frozen_selection.json").read_text())
    plan = json.loads((root/"study_plan.json").read_text())
    validation = pd.read_csv(root/"validation/summary.csv")
    final = pd.read_csv(root/"final/summary.csv")
    paired = pd.read_csv(root/"final/paired_vs_fc.csv")
    rows = pd.read_csv(root/"final/episodes.csv", low_memory=False)
    images = root/"figures"
    images.mkdir(exist_ok=True)
    choices = {}
    for policy, family in selection["families"].items():
        for metric in METRICS:
            name = family["representatives"].get(metric)
            if name:
                choices.setdefault(name, []).append(METRIC_NAMES[metric])
    selected_records = []
    selected_data = []
    by_id = final.set_index("arm_id")
    for policy in ("random", "distance", "nearest", "farthest", "highest_degree", "mfnn"):
        family = selection["families"][policy]
        for metric in METRICS:
            name = family["representatives"][metric]
            if name is None:
                selected_records.append([NAMES[policy], METRIC_NAMES[metric], "해당 없음", "0/100", "—", "—"])
            else:
                row = by_id.loc[name]
                selected_data.append({"policy":policy,"objective":metric,"arm_id":name,
                    "parameters_json":row.parameters_json,"validation_success":family["max_success"],
                    "validation_n":100,"final_success":int(row.n_success),"final_n":500,
                    "final_tc_median":row.tc_seconds_median,"final_E1_median":row.E1_median,
                    "final_E2_median":row.E2_median,
                    "selection_basis":"max validation successes, then metric-specific median minimum; not final-score optimization"})
                selected_records.append([NAMES[policy], METRIC_NAMES[metric], parameter_label(row),
                    f"{family['max_success']}/100", f"{row.n_success}/500 ({row.success_rate:.1%})",
                    interval(row, metric)])
    result_records = []
    average_neighbors = rows.groupby("arm_id").mean_selected_neighbors.mean()
    for _, row in final.sort_values(["policy", "arm_id"]).iterrows():
        role = " / ".join(choices.get(row.arm_id, []))
        if row.arm_id in {"fc", "voronoi", "nearest_12", "farthest_12", "highest_degree_12", "random_0p5", "distance_60p0", "mfnn_13"}:
            role = (role+' / ' if role else '')+'고정 기준값'
        if not role:
            role = "검증 Pareto 절충 후보"
        result_records.append([NAMES[row.policy]+'<br><small>'+escape(str(row.arm_id))+'</small>', parameter_label(row),
            escape(role), f"{row.n_success}/500", f"{100*row.success_rate:.1f}%<br><small>[{100*row.success_wilson95_low:.1f}, {100*row.success_wilson95_high:.1f}]</small>",
            interval(row,"tc_seconds"), interval(row,"E1"), interval(row,"E2"), number(average_neighbors.loc[row.arm_id])])
    pair_records = []
    for _, row in paired.iterrows():
        pair_records.append([escape(row.arm_id), METRIC_NAMES[row.metric], str(row.n_paired_success),
            f"{number(row.median_difference)} [{number(row.median_difference_bootstrap95_low)}, {number(row.median_difference_bootstrap95_high)}]",
            pvalue(row.wilcoxon_two_sided_p), pvalue(row.wilcoxon_holm_p),
            f"{100*row.failure_rate_difference:.1f}pp",pvalue(row.mcnemar_holm_p)])
    figure = comparison_plot(final, images)
    sections = []
    for policy in ("random", "distance", "nearest", "farthest", "highest_degree", "mfnn"):
        family = selection["families"][policy]
        path = parameter_plot(policy, validation, family, images)
        note = '完全 연결에서 Nearest와 동일한 궤적을 재사용한 별칭입니다.' if policy == "highest_degree" else ''
        note = note.replace('完全','완전')
        sections.append(f'<section><h3>{NAMES[policy]}</h3><p>{note} 검증 초기 조건 100개에서 관측한 결과입니다. 세로 점선은 성공 횟수 우선 원칙으로 선정한 시간·E1·E2별 대표값입니다. 옅은 영역은 성공률의 Wilson 95% 구간 또는 성공한 실행 비용의 IQR입니다.</p><img class="plot" src="{embedded_image(path)}" alt="{policy} 파라미터별 검증 성공률과 시간 E1 E2 그래프"></section>')
    fc = by_id.loc["fc"]
    counts = f"검증 {len(validation)}개 설정 × 100개 초기 조건, 최종 {len(final)}개 설정 × 500개 초기 조건"
    validation_rows = pd.read_csv(root/"validation/episodes.csv", low_memory=False)
    unique_validation = validation_rows.computed_arm_id.nunique() * 100
    unique_final = rows.computed_arm_id.nunique() * 500
    context = """<div class="conditions"><div><strong>명목 물리 조건</strong><p>N=20 · 배치 폭 L=250m · 속력 15m/s · 최대 선회율 8/15rad/s · dt=0.1초 · ACS λ=5, β=1/3, σ=1, K1=1, K2=3, r0=60m.</p></div><div><strong>모든 실행의 동일 조건</strong><p>완전 통신 · 선택을 정렬항과 결속항에 모두 적용 · 600초(6,000스텝) 전체 실행 · 매 에피소드 새 정책 · 같은 seed의 초기 위치·방향 해시 일치 확인.</p></div><div><strong>수렴 판정</strong><p>φ&gt;0.98을 50개 상태 유지, 근접 그래프 연결과 공간 엔트로피 (max−min)/mean&lt;0.05를 100개 상태 유지. 최초 검출 구간의 시작 시각으로 되돌려 기록.</p></div><div><strong>비용과 실패</strong><p>E1=v·dt·Σ mean|u|, E2=dt·Σ mean(u²). 수렴 전 제어만 누적. 미수렴 실행의 시간·비용은 NaN이며 성공률에 포함. J의 시간 벌점은 E1에 섞지 않음.</p></div></div>"""
    html = f'''<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>휴리스틱 파라미터 탐색 · 독립 최종 실험 결과</title><style>
    :root{{--ink:#213c42;--muted:#60726e;--teal:#08746b;--line:#dae4dd;--paper:#f5f7f2}}*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.85 system-ui,-apple-system,"Malgun Gothic",sans-serif;word-break:keep-all}}main{{max-width:1320px;margin:auto;padding:42px 28px}}h1{{font-size:36px;line-height:1.4;letter-spacing:-.04em;margin:10px 0 18px}}h2{{font-size:25px;margin:40px 0 14px}}h3{{font-size:21px;margin:28px 0 10px}}p{{max-width:1080px}}.eyebrow{{font-size:12px;letter-spacing:.12em;color:var(--teal);font-weight:700}}.lead{{font-size:17px;color:var(--muted)}}.banner{{background:#dfede5;border-left:4px solid var(--teal);padding:18px 24px;margin:25px 0}}.conditions{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}.conditions>div{{background:#fff;border:1px solid var(--line);padding:18px 22px;border-radius:12px}}.conditions p{{font-size:14px;margin:7px 0 0;color:var(--muted)}}.table-wrap{{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:#fff}}table{{border-collapse:collapse;width:100%;font-size:13px}}th,td{{padding:12px 13px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top;min-width:95px}}th{{background:#e9f0ea;font-weight:700;white-space:nowrap}}td{{font-variant-numeric:tabular-nums}}td small{{color:var(--muted);font-size:11px;white-space:nowrap}}.plot{{width:100%;height:auto;display:block;background:white;border-radius:10px;margin:18px 0}}.note{{font-size:13px;color:var(--muted)}}a{{color:var(--teal);text-underline-offset:3px}}nav{{display:flex;gap:22px;flex-wrap:wrap;border-block:1px solid var(--line);padding:14px 0;margin:28px 0}}details{{margin:25px 0;border-top:1px solid var(--line);padding-top:15px}}summary{{cursor:pointer;font-weight:650}}code{{font-family:ui-monospace,monospace;font-size:12px;overflow-wrap:anywhere}}footer{{border-top:1px solid var(--line);margin-top:40px;padding-top:20px;color:var(--muted);font-size:12px}}@media(max-width:700px){{main{{padding:25px 17px}}h1{{font-size:29px}}.conditions{{grid-template-columns:1fr}}th,td{{padding:10px;font-size:12px}}nav{{gap:12px}}}}@media print{{body{{background:white}}main{{max-width:none;padding:0}}.plot{{break-inside:avoid}}.table-wrap{{overflow:visible}}th,td{{font-size:8pt;padding:6px}}details{{display:none}}}}
    </style></head><body><main><div class="eyebrow">LOCAL EXPERIMENT REPORT · 2026.11.03 · CPU</div><h1>가까운 이웃, 먼 이웃, 방향 구역<br>어떤 설정이 더 잘 수렴했나?</h1><p class="lead">요청한 두 분류의 7개 휴리스틱과 FC를 최신 원고의 명목 조건에서 비교했습니다. {counts}. 최적값은 검증 초기 조건에서 먼저 고르고, 이번 파라미터 탐색과 분리한 500개 초기 조건에서 최종 평가했습니다.</p>
    <nav><a href="#optimal">선정 파라미터</a><a href="#final">500개 최종 결과</a><a href="#curves">전체 파라미터 곡선</a><a href="#paired">FC와 짝 비교</a><a href="#verification">구현·동일성 검증</a></nav>
    <div class="banner"><strong>실험에서 확인한 핵심</strong><p>성공률을 우선해 검증에서 고른 대표 설정 중, FC보다 시간·비용이 개선됐다는 근거를 다중비교 보정 후 확인한 방법은 없었습니다. Nearest·Farthest·Highest Degree의 대표는 모두 19개 이웃으로 FC와 같습니다.</p><p>Nearest-11은 478/500 성공, 시간 중앙값 24.55초였고 Nearest-12는 469/500, 24.40초였습니다. 두 방법 모두 공동 성공 실행에서 FC보다 빠르고 비용이 낮았지만, 실패 증가도 보정 검정에서 지지됐습니다. 이들은 검증 Pareto 후보이며, 최종 점수를 보고 다시 고른 최적 k가 아닙니다.</p><p>Distance의 대표 반경 171·172·191m와 MFNN의 대표 88·98·101구역은 모두 500/500 성공했습니다. FC 대비 개선은 확인하지 못했습니다. 방향 구역은 구역마다 가장 가까운 이웃 한 명을 고르므로, 구역 수가 실제 이웃 수와 같지는 않습니다.</p></div>
    <div class="banner"><strong>‘최적’의 뜻을 구분했습니다.</strong><br>검증 성공 횟수를 먼저 최대화하고, 그 동률 후보 안에서 수렴 시간·E1·E2 중앙값을 각각 최소화했습니다. 세 지표를 임의의 가중합으로 합치지 않았습니다. 성공률과 속도·비용을 절충하는 검증 Pareto 후보도 최종 평가 전에 고정해 함께 조사했습니다. 아래 파라미터는 <strong>선언한 탐색 범위와 N=20 조건에서 관측한 최적</strong>이며, 전역 최적이나 다른 군집 크기의 최적값은 아닙니다.</div>
    <h2>실험 조건과 성능지표</h2>{context}<p class="note">원고 main.tex 275–303행을 기준으로 했습니다. 근접 연결은 원고대로 거리 ≤ r0를 사용합니다. 기존 코드의 &lt;r0 경계와는 구분합니다. 검증 seed 1000–1099 / 최종 seed 1500–1999, 정책 난수는 SeedSequence([42, 초기조건 seed])입니다.</p>
    <h2 id="optimal">검증에서 고른 파라미터, 새 데이터에서 확인한 결과</h2>{table(['방법','최소화한 지표','선정 파라미터','검증 성공','최종 성공','최종 해당 지표 중앙값 [IQR]'],selected_records)}
    <p class="note">각 방법의 세 목표에서 같은 파라미터가 선택될 수 있습니다. 후보 전체와 Pareto 집합은 frozen_selection.json에 남겼습니다. Random의 확률과 Distance 반경은 1차 탐색 후 검증셋에서만 주변을 세분화했습니다. MFNN 구역 수는 생성자 k보다 1 작습니다.</p>
    <h2 id="final">최종 평가 — 500개 동일 초기 조건</h2><p>FC 성공은 <strong>{int(fc.n_success)}/500</strong>, 수렴 시간 중앙값은 <strong>{number(fc.tc_seconds_median)}초</strong>였습니다. 표의 시간·비용은 해당 방법이 성공한 실행들의 중앙값과 IQR입니다. 서로 다른 성공 집합에 따른 차이는 아래 공동 성공 짝 비교로 따로 확인합니다.</p>
    {table(['방법 / 실행 ID','파라미터','선정 근거','성공 수','성공률 [Wilson 95%]','시간(초) [IQR]','E1(m/s) [IQR]','E2(rad²/s) [IQR]','평균 외부 이웃 수'],result_records)}<img class="plot" src="{embedded_image(figure)}" alt="최종 평가 성공률과 시간 E1 E2 비교 그래프">
    <p class="note">Highest Degree는 완전 연결에서 같은 k의 Nearest와 정확히 같아 같은 궤적을 명시적으로 재사용했습니다. k=19인 Nearest/Farthest 및 p=1인 Random도 FC와 같습니다. 별칭 결과를 독립적인 알고리즘 효과로 중복 해석하면 안 됩니다.</p>
    <h2 id="curves">파라미터 전체 탐색 결과</h2><p>Nearest/Farthest는 외부 이웃 수 k=1~19를 전부 조사했습니다. MFNN은 1~128개 구역을 빠짐없이 조사하고 192·256개 구역도 확인했습니다. 1차 검증 결과를 바탕으로 보강한 범위와 Pareto 최종 평가 확장은 최종 점수를 보기 전에 별도 기록했습니다. Distance와 Random의 정확한 최종 후보 목록은 검증 CSV와 계획 파일에 있습니다. 비용이 낮아도 성공률이 떨어지는 설정을 숨기지 않았습니다.</p>{''.join(sections)}
    <h2 id="paired">같은 초기 조건에서 FC 대비 차이</h2><p>시간·비용은 두 방법 모두 성공한 seed만 비교했습니다. 차이는 ‘해당 방법 − FC’이므로 음수가 작거나 빠른 쪽입니다. 실패율 차이는 전체 500개 seed에서 비교합니다. 비용 차이의 95% 구간은 10,000회 paired bootstrap이며 개별 구간입니다. Holm p값은 다중비교를 보정한 값입니다.</p>
    {table(['실행 ID','지표','공동 성공 수','중앙값 차이 [bootstrap 95%]','Wilcoxon p','Holm p','실패율 차이','McNemar Holm p'],pair_records)}
    <h2 id="verification">구현과 수치 동일성 검증</h2><p>새 실험 관련 테스트 30개를 모두 통과했습니다. 로컬 규칙은 독립 거리·방향 구역·보로노이 그래프 oracle, 강체 변환, 마스크와 padding, 확률 표본으로 확인했습니다. 대규모 실행기는 기본 18개, 경계 추가 7개, 선정된 파라미터 7개로 총 32개 사례에서 각각 6,000스텝 전체 상태·제어·선택·지표가 원래 환경과 비트 단위로 일치했습니다. 파라미터 경계와 N/L 변화 사례도 포함합니다. 계산은 CPU로 수행했고 Numba는 연결성 탐색과 구역 최소 선택에만 사용했습니다.</p><p>최종 고유 궤적 14,000개를 저장된 시계열에서 다시 판정하고 E1·E2를 재계산했습니다. 모든 성공 판정·비용·CSV 해시·초기 조건 짝·선택 고정 시점이 일치했습니다. <a href="RESULTS_INTEGRITY.json">전체 결과 무결성 확인</a> · <a href="study_tests.log">테스트 실행 기록</a></p><p>제공 원고 tables/tab_nominal.tex의 기준값도 재현했습니다. FC는 500/500, 31.8초, E1=135.0, E2=3.73이고 Nearest-12는 469/500, 24.4초, E1=97.3, E2=2.62로 원고 표의 반올림 정밀도에서 일치합니다. 원고의 모든 학습 모델 결과까지 재실행했다는 뜻은 아닙니다.</p><p>완전 통신에서는 모든 후보의 연결 차수가 같으므로 Highest Degree의 차수 비교가 동률이 됩니다. 거리로 동률을 푸는 현재 규칙에 따라 같은 k의 Nearest와 같아집니다. MFNN은 로컬에 명시한 몸체 기준 등각 구역 규칙을 검증했으며 원전 전문과의 완전한 일치는 아직 확인하지 못했습니다. 방법별 개념은 <a href="../../docs/heuristic-guide.html">기존 개념도 안내</a>에서 볼 수 있습니다.</p>
    <p><a href="implementation/IMPLEMENTATION_REVIEW.md">구현 검토</a> · <a href="engine/full_parity.json">6,000스텝 동일성 검증</a> · <a href="engine/extra_parity.json">탐색 경계 추가 검증</a> · <a href="engine/winner_parity.json">선정 파라미터 추가 검증</a> · <a href="study_plan.json">실행 전 계획</a> · <a href="mfnn_dense_extension.json">MFNN 검증 탐색 보강</a> · <a href="pareto_confirmation_extension.json">최종 Pareto 후보 확장</a> · <a href="frozen_selection.json">최종 평가 전 고정한 선택</a> · <a href="final/summary.csv">최종 CSV</a> · <a href="validation/summary.csv">전체 파라미터 CSV</a> · <a href="final/paired_vs_fc.csv">짝 비교 CSV</a></p>
    <details><summary>해석 범위와 재현 정보</summary><p>원전 동역학 전체가 아닌 선택 규칙을 같은 ACS에 적용한 실험입니다. MFNN 원전의 전문 수식은 접근 제한 때문에 완전 확인하지 못했습니다. 검증된 것은 명시된 로컬 구역 규칙입니다. 다른 N·배치 폭·잡음·유한 통신·충돌 회피·실기체 성능은 이 결과로 확정할 수 없습니다.</p><p>성공 조건부 비용 비교에는 선택 편향이 남습니다. 성공률과 공동 성공 수를 함께 읽어야 합니다. 비유의성을 동등성 증거로 해석하지 않습니다. 최종 seed 1500–1999는 저장소의 과거 평가에도 쓰였으므로 역사 전체에서 처음 보는 데이터라는 뜻은 아닙니다. 이번 검색의 선택 함수에는 검증 seed 1000–1099만 넣었습니다. 모든 후보와 실패는 보존했고 선택에는 이번 최종 결과를 사용하지 않았습니다. 11개 통계 오류 범주의 검토는 <a href="statistical_checks.json">statistical_checks.json</a>에 있습니다.</p><p>별칭 행의 resolved_parameters_json은 실제 계산 원본 설정이며, parameters_json은 요청된 방법의 파라미터입니다. 구현 검토와 계획에서 동치 관계를 확인할 수 있습니다.</p><p>계획 해시: <code>{plan['plan_sha256']}</code><br>원고 ZIP 해시: <code>{plan['source_identity']['zip_sha256']}</code></p></details>
    <footer>{counts} · 실제 고유 궤적은 검증 {unique_validation:,}개 / 최종 {unique_final:,}개이며 나머지는 명시적 대수적 별칭입니다. 최종 Voronoi 500개는 미리 병행 수집한 원래 환경의 고정 비교군 궤적을 재사용했습니다. 원래 환경 FC 500개 등의 추가 검증을 독립 표본으로 중복 집계하지 않았습니다. · 로컬 작업 · 최신 원고의 명목 N=20 조건 · 결과와 소스 해시는 계획 파일에 보관</footer></main></body></html>'''
    (root/"REPORT_KO.html").write_text(html, encoding="utf-8")
    pd.DataFrame(selected_data).to_csv(root/"best_parameters.csv",index=False)
    print(root/"REPORT_KO.html")


if __name__ == "__main__":
    main()
