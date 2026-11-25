"""Combine the two completed Korean HTML reports without recalculating results.

Run with /usr/bin/python3; it uses the system lxml installation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import unquote, urlsplit

from lxml import etree, html


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table_values(document):
    return [table.xpath(".//th//text() | .//td//text()") for table in document.xpath("//table")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("artifacts/heuristic_study_20261103"))
    args = parser.parse_args()
    root = args.study.resolve()
    source = root / "REPORT_KO.html"
    metrics_source = root / "metric_optima_20261104/REPORT_KO.html"
    source_hashes = {str(p.relative_to(root)): digest(p) for p in (source, metrics_source)}
    primary = html.parse(str(source))
    metrics = html.parse(str(metrics_source))
    expected_tables = table_values(primary) + table_values(metrics)
    expected_images = primary.xpath("//img/@src") + metrics.xpath("//img/@src")
    main_element = primary.xpath("//main")[0]

    primary.xpath("//title")[0].text = "휴리스틱 실험 통합 보고서 · 성능 비교와 지표별 최적 파라미터"
    primary.xpath("//h1")[0].text = "휴리스틱 실험 통합 보고서"
    for child in list(primary.xpath("//h1")[0]):
        primary.xpath("//h1")[0].remove(child)
    primary.xpath('//div[@class="eyebrow"]')[0].text = "LOCAL EXPERIMENT REPORT · 2026.11.04 · CPU · 통합본"
    primary.xpath('//p[@class="lead"]')[0].text = (
        "7개 휴리스틱과 FC의 전체 성능 비교, 성공률 우선 선정, 지표별 최적 파라미터를 함께 정리했습니다. "
        "293개 설정을 각각 검증 100에피소드로 비교하고, 선정 설정·비교군 36개를 각각 최종 500에피소드로 평가했습니다. "
        "지표별 최적값은 기존 검증 데이터로 추가 분석했습니다.")
    conditions_heading = primary.xpath('//h2[text()="실험 조건과 성능지표"]')[0]
    conditions_heading.set("id", "conditions")
    primary.xpath('//h2[@id="optimal"]')[0].text = "성공률을 우선해 고른 파라미터"

    # Scope the original selection explanation to the success-first primary analysis.
    selection_banner = primary.xpath('//div[@class="banner"][strong[contains(text(), "최적")]]')[0]
    selection_banner.xpath("./strong")[0].text = "주 분석: 성공률을 우선한 선정 규칙"
    for item in selection_banner.iter():
        if item.text:
            item.text = item.text.replace("아래 파라미터는", "이 주 분석의 대표 파라미터는")
        if item.tail:
            item.tail = item.tail.replace("아래 파라미터는", "이 주 분석의 대표 파라미터는")

    section = html.Element("section", id="metric-optimal", attrib={"class": "metric-optima"})
    heading = etree.SubElement(section, "h2")
    heading.text = "지표별 최적 파라미터와 성공률 하한"
    metric_main = metrics.xpath("//main")[0]
    for original in list(metric_main):
        if original.tag == "h1" or original is metric_main[0] or original.tag == "footer":
            continue
        item = deepcopy(original)
        # Resolve all supplementary downloads relative to the combined report.
        for anchor in item.xpath(".//a[@href]"):
            href = anchor.get("href")
            parts = urlsplit(href)
            if parts.scheme or href.startswith("#"):
                continue
            target = (metrics_source.parent / unquote(parts.path)).resolve()
            if target == source:
                anchor.set("href", "#final")
                anchor.text = "전체 최종 실험 결과"
            else:
                anchor.set("href", str(target.relative_to(root)))
        if item.tag == "h2":
            item.tag = "h3"
            item.text = {"성공률만 최대화하면 — 동률 전체 보존": "성공률을 최대화한 모든 동률 설정",
                         "앞선 결과와 달라진 이유": "선정 기준에 따른 차이",
                         "해석 범위와 검증": "지표별 추가 분석의 범위와 검증"}.get(item.text, item.text)
        if item.get("class") == "panel":
            floor = item.get("id").removeprefix("floor")
            item.set("id", "metric-floor-" + floor)
            item.set("class", "metric-panel")
            subtitle = html.Element("h4")
            subtitle.text = "성공률 제한 없이 지표별 최소화" if floor == "0" else f"검증 성공률 {floor}% 이상인 후보에서 최소화"
            item.insert(0, subtitle)
        for control in item.xpath(".//*[@id='floor'] | self::*[@id='floor']"):
            control.set("id", "metric-success-floor")
        for label in item.xpath(".//label[@for='floor'] | self::label[@for='floor']"):
            label.set("for", "metric-success-floor")
        section.append(item)

    # Place both parameter interpretations together, before the full final table.
    optimal_heading = primary.xpath('//h2[@id="optimal"]')[0]
    main_element.insert(main_element.index(optimal_heading), section)
    nav = primary.xpath("//nav")[0]
    nav.clear()
    for target, title in (("conditions", "실험 조건"), ("metric-optimal", "지표별 최적"),
                          ("optimal", "성공률 우선 선정"), ("final", "500회 최종 결과"),
                          ("curves", "파라미터 곡선"), ("paired", "FC와 짝 비교"),
                          ("verification", "구현 검증")):
        etree.SubElement(nav, "a", href="#" + target).text = title

    style = etree.SubElement(primary.xpath("//head")[0], "style")
    style.text = """
    .metric-optima{margin:38px 0 45px;padding:1px 0 24px;border-bottom:1px solid var(--line)}
    .metric-optima h3{font-size:20px;margin:30px 0 10px}
    .metric-optima h4{font-size:15px;margin:10px 0 12px;color:var(--teal)}
    .metric-optima .box{background:#e8eee5;border-left:4px solid var(--teal);padding:18px 24px;margin:22px 0}
    .metric-optima .scroll{overflow-x:auto;border:1px solid var(--line);border-radius:10px;background:white}
    .metric-optima th,.metric-optima td{min-width:150px}
    .metric-optima td small{white-space:normal;font-size:12px}
    .metric-optima select{padding:10px 15px;font:inherit;color:var(--ink);margin:8px 0 10px;background:white;border:1px solid #b8cfc3;border-radius:7px;max-width:100%}
    .metric-optima details{margin:0;border:0;padding:0}
    [hidden]{display:none!important}
    @media print{.metric-panel[hidden]{display:block!important}.metric-optima select{display:none}.metric-optima details{display:block}.metric-optima .scroll{overflow:visible}}
    """
    script = etree.SubElement(primary.xpath("//body")[0], "script")
    script.text = """
    const metricFloor = document.getElementById('metric-success-floor');
    metricFloor.addEventListener('change', function () {
      document.querySelectorAll('#metric-optimal .metric-panel').forEach(function (panel) {
        panel.hidden = panel.id !== 'metric-floor-' + metricFloor.value;
      });
    });
    """
    footer = primary.xpath("//footer")[0]
    footer.text = "통합본 2026.11.04 · 전체 실험 결과와 지표별 추가 분석을 한 문서로 결합했습니다. " + (footer.text or "")

    output = root / "HEURISTIC_REPORT_COMBINED_KO.html"
    rendered = etree.tostring(primary, encoding="unicode", method="html", doctype="<!doctype html>")
    combined = html.fromstring(rendered)
    actual_tables = table_values(combined)
    assert Counter(map(tuple, actual_tables)) == Counter(map(tuple, expected_tables)), "table content changed"
    assert combined.xpath("//img/@src") == expected_images, "embedded figures changed"
    identifiers = combined.xpath("//*[@id]/@id")
    assert len(identifiers) == len(set(identifiers)), "duplicate HTML IDs"
    assert len(combined.xpath("//h1")) == 1
    assert len(combined.xpath("//main")) == 1
    assert len(combined.xpath("//section[@class='metric-panel']")) == 4
    for href in combined.xpath("//a/@href"):
        parts = urlsplit(href)
        if parts.scheme:
            continue
        if href.startswith("#"):
            assert parts.fragment in identifiers, href
        else:
            assert (root / unquote(parts.path)).exists(), href
    assert all(digest(root / name) == value for name, value in source_hashes.items())
    output.write_text(rendered, encoding="utf-8")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": source_hashes,
                "combined_file": output.name, "combined_sha256": digest(output),
                "source_tables_preserved": len(expected_tables), "embedded_figures_preserved": len(expected_images),
                "interactive_success_floor_panels": 4, "links_checked": len(combined.xpath("//a/@href")),
                "source_files_unchanged": True, "experiment_data_recomputed": False}
    (root / "MERGED_REPORT_MANIFEST.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(output), "bytes": output.stat().st_size, **manifest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
