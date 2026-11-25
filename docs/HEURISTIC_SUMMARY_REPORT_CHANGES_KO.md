# 휴리스틱 비교 간략판 · 변경 정리

이 문서는 `heuristic` 브랜치에 올린 휴리스틱 비교 코드와 간략판 보고서를 설명합니다. 무엇이 바뀌었는지, 숫자가 어디서 나왔는지, 어떻게 다시 만드는지를 순서대로 적었습니다.

- 보고서: [`artifacts/heuristic_study_20261103/HEURISTIC_REPORT_SUMMARY_KO_LITE.html`](../artifacts/heuristic_study_20261103/HEURISTIC_REPORT_SUMMARY_KO_LITE.html) (약 4.8 MB, 브라우저로 바로 열림)
- 조건: 드론 20대, 배치 폭 250 m, 600초(dt 0.1초), 완전 통신, ACS 제어기. 선택한 이웃은 정렬항과 결합항에 모두 쓰입니다.
- 수렴 판정: `c2_eval_w100_start`. φ > 0.98을 50상태, r0 = 60 m 연결을 100상태, 공간 크기 변동 5% 미만을 100상태 동안 동시에 만족해야 합니다.

## 1. 한눈에 보기

| 항목 | 이전 | 지금 |
|---|---|---|
| 파라미터 선정에 쓴 초기조건 | 검증 100개 (seed 1000–1099) | 검증 300개 (1000–1099 + 새 2000–2199) |
| 시간·E1·E2 최적의 성공률 하한 | 0%(하한 없음)부터 선택 가능 | 최소 50%, 보고서 선택지는 90·95·100% (기본 90%) |
| 시간·E1·E2 최적을 고르는 방식 | 검증 중앙값이 가장 낮은 설정 | 중앙값 최저 설정이 성공률 최선 설정보다 짝 비교로 유의하게 좋을 때만 채택, 아니면 성공률 최선 유지 |
| 최종 평가 | 선정 설정 × 500회 (seed 1500–1999) | 같음. 새로 뽑힌 11개 설정 5,500회 추가 |
| 간략판 맨 위 | 없음 | 휴리스틱별 핵심 단점 표 |
| 간략판 04번 | 공통 약점 목록 | 휴리스틱 전체의 단점 한 가지 |

## 2. 왜 300개로 다시 골랐나

k-NN의 모든 k를 최종 500개 초기조건에서 돌려 보니, 검증 100개로 매긴 순위와 최종 순위가 거의 맞지 않았습니다(k=8–18 순위 상관 0.10). 성공률이 몇 %p 차이 나는 설정은 100개로 구분할 수 없었습니다. 그래서 최종 seed와 겹치지 않는 새 초기조건 200개(seed 2000–2199)를 더해 300개로 다시 골랐습니다.

| 다시 돌린 후보 | 설정 수 |
|---|---|
| Random, Metric Distance, k-NN, k-Farthest, Highest Degree, MFNN, Voronoi, FC | 각 방법의 모든 설정 (25·79·19·19·19·130·1·1) |
| MST | 검증 100회에서 80회 이상 수렴한 53개 |
| MTI | 검증 100회에서 90회 이상 수렴한 27개 |
| Gazing Preference, Visual Attention, Active Search | 다시 돌리지 않음 (원래 범위에서 모두 0/100, Active Search는 고정 규칙) |

새로 돌린 실행은 373개 설정 × 200개 = 74,600회입니다. MTI는 일괄 실행기가 없어 기준 실행기로 한 회씩 돌렸습니다(회당 약 5초).

## 3. 선정 규칙

1. **성공률 대표**: 검증 성공 수가 가장 많은 설정, 같으면 수렴 시간 중앙값이 짧은 설정.
2. **시간·E1·E2 대표**: 성공률 하한(90·95·100%, 그리고 어떤 경우에도 50% 이상)을 넘는 설정 가운데 그 지표의 검증 중앙값이 가장 낮은 설정.
3. **짝 비교 확인 (새로 추가)**: 2번 설정이 성공률 대표와 다르면, 두 설정이 모두 수렴한 같은 초기조건에서 단측 Wilcoxon 부호순위 검정을 합니다. p < 0.05일 때만 2번 설정을 쓰고, 아니면 성공률 대표를 그대로 둡니다. 보고서에는 이 경우를 '성공률 최선 유지'로 표시합니다.

3번을 넣은 이유는 이렇습니다. 시간·E1·E2는 수렴한 실행만으로 계산합니다. 그래서 성공률이 조금 낮은 설정은 어려운 초기조건이 빠진 채로 중앙값이 나와 유리해 보입니다. 실제로 두 선정이 최종 500회에서 뒤집혔습니다.

- Metric Distance E2 최적 R=130: 최종에서 E2가 성공률 대표 R=191보다 나쁨 (3.84 대 3.79). 검증 짝 비교 p = 0.16.
- MTI 수렴 시간 최적 k=19·R=120: 최종에서 성공률 대표 k=19·R=150보다 느림 (33.1 s 대 32.5 s). 검증 짝 비교 p = 0.34.

3번 규칙으로 남은 선정(MST 시간·E1·E2, MTI E1·E2)은 최종 500회에서도 모두 같은 방향으로 유의했습니다. 전체 200개 선정 칸의 결과는 다음과 같습니다.

| 결과 | 칸 수 |
|---|---|
| 성공률 대표 | 20 |
| 지표 최적이 원래 성공률 대표와 같음 | 104 |
| 짝 비교로 확인되어 지표 최적 채택 | 36 |
| 유의하지 않아 성공률 대표 유지 | 34 |
| 하한을 넘는 후보 없음 (k-NN·Highest Degree에서 FC와 다른 설정 중 100% 없음) | 6 |

## 4. 최종 선정 (FC와 다른 설정 중, 시간·E1·E2는 성공률 90% 이상)

| 방법 | 성공률 대표 | 시간·E1·E2 대표 | 최종 성공 (500회) |
|---|---|---|---|
| Random | p=0.97 → **p=0.98** | 성공률 대표와 같음 | 500 |
| Metric Distance | R=191 | 같음 (R=190, R=130은 유의하지 않음) | 500 |
| k-NN | k=15 → **k=9** | 같음 (k=13은 유의하지 않음) | 451 → 476 |
| Highest Degree | β=15 → **β=9** | 같음 (k-NN과 초기조건별로 완전히 같은 실행) | 451 → 476 |
| k-Farthest | k=18 | 같음 | 500 |
| MFNN | 88구역 | 같음 (93구역은 유의하지 않음) | 500 |
| MTI | k=18·R=190 → **k=19·R=150** | 시간 같음, E1·E2 k=12·R=100 | 500 / 447 |
| MST | k=19·C=300 | 시간 k=13, E1 k=9, E2 k=8 (모두 C=315로 같은 k의 k-NN과 같은 실행) | 500 / 464·476·463 |
| Voronoi | 고정 규칙 | — | 406 |
| Gazing Preference | 범위를 넓힌 λ=8·θ=−60° | 성공률 대표와 같음 | 130 |
| Active Search | 이력 1스텝 (매 스텝 무작위 1명) | 성공률 대표와 같음 | 88 |
| Visual Attention | 수렴한 설정 없음 | — | 0 |

## 5. 점검 단계 (`--stage audit`)

선정 뒤에 아래 항목을 자동으로 찾습니다. 결과는 `revalidation_20261120/audit.json`에 남습니다.

- 선정할 후보가 없는 칸
- FC와 다른 설정 중에서 골라야 하는데 FC와 같은 설정이 뽑힌 칸
- 시간·E1·E2 대표가 검증 50% 미만인 경우
- 성공률 대표 자체가 50% 미만인 방법
- 최종 결과가 없는 선정
- 검증과 최종의 성공률 차이가 5%p를 넘는 경우
- 시간·E1·E2 대표가 최종에서 같은 지표로 성공률 대표보다 나쁜 경우

현재 남은 항목은 'k-NN·Highest Degree에서 FC와 다른 설정 중 성공률 100%인 것이 없음' 하나입니다. 사실 그대로라 그래프에 '미선정'으로 나옵니다.

## 6. 간략판에서 바뀐 곳

| 위치 | 내용 |
|---|---|
| 맨 위 표 | 휴리스틱 12개의 핵심 단점 한두 가지. 문장에 쓴 주장(예: "모든 지표가 FC보다 약간 나쁨")은 보고서를 만들 때 저장된 결과로 다시 확인합니다. |
| 01 휴리스틱 13개 | 변경 없음 |
| 02 성능 비교 | 300개 기준 선정과 최종 결과. "검증 n/300" 표시, 하한 90·95·100%, '성공률 최선 유지' 표시, 동률 표도 300개 기준 |
| 03 휴리스틱별 단점 | 새 선정 반영 (MTI k=19·R=150, k-NN k=9, MFNN 네 기준 모두 88구역, Random p=0.98). 1명 선택 규칙 카드는 범위를 넓힌 결과(대부분 실패, 성공은 무작위 선택의 운)와 그림 2개 |
| 04 전체 단점 | "고정된 규칙은 지금 누구를 봐야 하는지 모른다. 그래서 이웃을 줄이면 특정 배치에서 깨지고, 깨지지 않게 맞추면 결국 FC가 된다." 무실패 설정의 평균 선택 인원 16.6–19.0명 |
| 05 파라미터 변화 | 파라미터가 하나인 6개 방법은 300개 기준 그래프. MST·MTI는 300개로 다시 돌린 후보 표 + 처음 격자(100회) |
| 06 실제 궤적 | 경량판에는 재생 데이터가 없습니다. 재생이 들어간 판(`HEURISTIC_REPORT_SUMMARY_KO.html`, 약 160 MB)의 재생은 이전 선정 설정이라 그 점을 안내합니다. 그래프 행을 눌러 궤적으로 가는 기능은 설정이 어긋나므로 간략판에서 껐습니다. |

전체판(`HEURISTIC_REPORT_VISUAL_KO.html`)은 이번 작업에서 바꾸지 않았습니다. 같은 코드로 다시 만들어도 이전 파일과 바이트 단위로 같습니다.

## 7. 코드 정리

동작이 바뀌지 않는 정리만 했습니다.

- 쓰지 않는 import·변수 제거: `heuristic_report_evaluation`, `heuristic_report_extension`, `heuristic_report_summary`, `heuristic_report_weakness`, `heuristic_revalidation`, `heuristic_search_space_report`, `heuristic_study_report`, `heuristic_trajectory_cases`, `heuristic_trajectory_verify`, `heuristic_non_fc_study`, `heuristic_non_fc_verify`, `heuristic_nonfc_trajectory_cases`, `test_heuristic_sweep_engine`
- 어디서도 부르지 않는 함수 제거: `heuristic_report_extension.expansion_section`, `heuristic_trajectory_report.append_trajectory_section`
- 간략판이 더 이상 쓰지 않는 그림 `sum_single_paths` 생성 코드 제거
- 자리표시자가 없는 f-string을 일반 문자열로

다음 모듈은 결과 파일(`MANIFEST.json`, 실험 계획 파일)에 코드 해시가 기록되어 있어 손대지 않았습니다. 고치면 그 결과를 만든 코드와 달라지기 때문입니다: `heuristics`, `heuristic_policies`, `heuristic_sweep_engine`, `heuristic_attention_batch`, `heuristic_study`, `heuristic_study_analysis`, `heuristic_extra_*`, `heuristic_attention_dense*`, `heuristic_attention_expansion`, `heuristic_mti_dense`, `heuristic_mti_vortex`, `heuristic_weakness_evidence`, `heuristic_random_spread`, `heuristic_straggler_snapshot`, `heuristic_case_snapshots`, `heuristic_wide_attention`, `heuristic_metric_optima`, `heuristic_trajectory_explanations`.

정리 뒤 확인한 것:

- 간략판 그림, 재검증의 요약·선정·점검·그림 단계를 정리한 코드로 다시 돌린 결과와 보고서 3개(간략판 경량·재생 포함, 전체판 경량)가 정리 전과 바이트 단위로 같음 (24개 파일)
- 단위 테스트 54개 통과 (`test_heuristic_*.py`)
- 전체판 검증 스크립트 통과 (`python3 -m eval.heuristic_visual_report_verify`)

## 8. 코드 구조

모든 파일은 `eval/` 아래에 있고 이름이 `heuristic`으로 시작합니다.

| 역할 | 모듈 |
|---|---|
| 정책과 실행기 | `heuristic_policies` (12개 선택 규칙), `heuristic_attention_batch`, `heuristic_sweep_engine` (일괄 실행기), `heuristics` (기준 실행기·판정), `common.rollout` |
| 1차 탐색과 최종 평가 | `heuristic_study`, `heuristic_study_analysis`, `heuristic_metric_optima`, `heuristic_non_fc_*`, `heuristic_extra_*` |
| 세밀·확장 탐색 | `heuristic_attention_dense`, `heuristic_attention_expansion`, `heuristic_mti_dense`, `heuristic_active_fixed_reference`, `heuristic_wide_attention` |
| 300개 재검증 | `heuristic_revalidation` (plan → run → summary → select → final → audit → figures → report → sweeps → manifest) |
| 단점 근거 | `heuristic_weakness_evidence`, `heuristic_random_spread`, `heuristic_straggler_snapshot`, `heuristic_mti_vortex`, `heuristic_case_snapshots`, `heuristic_knn_full_final` |
| 궤적 재생 | `heuristic_trajectory_*`, `heuristic_dense_trajectories`, `heuristic_nonfc_trajectory_*`, `heuristic_selection_explanation_fixtures`, `eval/visual_assets/*.js` |
| 보고서 생성 | `heuristic_visual_report` (조립), `heuristic_report_summary` (간략판 단점·표), `heuristic_report_evaluation`, `heuristic_report_weakness`, `heuristic_report_extension`, `heuristic_report_names`, `heuristic_search_space_report`, `heuristic_trajectory_report`, `heuristic_study_report`, `heuristic_report_merge` |
| 검증 | `heuristic_visual_report_verify`, `heuristic_*_verify`, `heuristic_attention_dense_audit` |
| 테스트 | 저장소 최상위 `test_heuristic_*.py` |

`eval/common.py`의 `rollout`에는 두 가지를 더했습니다. 정책이 환경을 직접 받아야 하는 경우를 위한 `policy_factory`, 그리고 연결 판정을 "거리 ≤ r0"로 하는 `proximity_inclusive`입니다. 기존 호출은 그대로 동작합니다.

## 9. 다시 만들기

결과 데이터(`artifacts/heuristic_study_20261103/`, 약 26 GB)는 git에 올리지 않았습니다. 데이터가 있는 컴퓨터에서 저장소 최상위 기준으로 실행합니다.

```bash
# 300개 재검증 (시간 순서대로, run과 final은 수 시간)
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage run --workers 4
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage summary
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage select
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage final --workers 4
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage audit
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage figures
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage report
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage sweeps
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_revalidation --stage manifest

# 간략판 그림과 보고서
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_report_summary --stage figures
env -u PYTHONPATH OMP_NUM_THREADS=1 .venv/bin/python -m eval.heuristic_report_summary --stage manifest
env -u PYTHONPATH .venv/bin/python -m eval.heuristic_visual_report --summary --lite   # 경량판
env -u PYTHONPATH .venv/bin/python -m eval.heuristic_visual_report --summary          # 궤적 재생 포함 (약 160 MB)

# 테스트와 전체판 검증
env -u PYTHONPATH .venv/bin/python -m unittest test_heuristic_attention_batch test_heuristic_comparison test_heuristic_policies test_heuristic_study_analysis test_heuristic_study_oracles test_heuristic_study_plan test_heuristic_sweep_engine
python3 -m eval.heuristic_visual_report_verify
```

알아 둘 점:

- 보고서는 각 결과 폴더의 `MANIFEST.json`과 무결성 파일로 결과와 코드 해시를 확인한 뒤에만 만들어집니다. 결과를 만든 코드를 고치면 그 단계를 다시 돌려야 보고서가 만들어집니다.
- 이 컴퓨터는 고부하에서 100 °C 가까이 올라 꺼진 적이 있습니다. 재검증 실행기는 CPU 패키지 온도가 86 °C를 넘으면 78 °C까지 쉬고(MTI는 한 회 도중에도 250스텝마다 확인), 쉬는 것은 궤적에 영향을 주지 않습니다.
- 재현성 확인: 저장된 재검증 결과 중 540회를 무작위로 다시 돌려 성공 여부·수렴 시간·E1·E2·초기 상태 해시가 모두 같았습니다. 최종 추가 실행 1,160회를 다시 돌린 결과도 저장값과 같았습니다.
- 최종 seed(1500–1999)는 이전 평가에도 쓰였으므로 이 비교는 블라인드 평가가 아닙니다.
