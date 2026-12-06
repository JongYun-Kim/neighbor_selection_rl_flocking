# 현재 원고 조건의 로컬 휴리스틱 비교

`eval.heuristics`는 ACS 제어기와 원고의 명목 조건을 고정하고, FC 및 이웃 선택 휴리스틱을 같은 초기 상태에서 비교한다. 기본 설정은 [`eval/heuristic_configs/manuscript_nominal.json`](../eval/heuristic_configs/manuscript_nominal.json)이다.

## 실행

저장소 최상위에서 프로젝트 전용 Python 환경을 사용한다. 현재 컴퓨터의 ROS Python 경로가 섞이지 않도록 `PYTHONPATH`를 제거한다. 휴리스틱 평가에는 GPU가 필요하지 않다.

```bash
cd <저장소 최상위>
env -u PYTHONPATH .venv/bin/python -m eval.heuristics --dry-run
```

설정의 `manuscript_path`는 원고 zip의 해시를 manifest에 남기는 선택 항목이다. `null`이면 원고 고정 없이 실행되고, 경로를 주면 그 zip의 `main.tex` 해시를 기록한다.

먼저 작은 범위를 실제 실행할 수 있다. 아래 명령은 FC와 최근접 12개 선택만, 초기조건 seed 0과 1에서 각각 전체 6000스텝 실행한다.

```bash
env -u PYTHONPATH .venv/bin/python -m eval.heuristics \
  --seeds 0-1 --policies fc,nearest --workers 1 \
  --outdir artifacts/heuristic_comparison/check_fc_knn
```

등록된 13개 방법(FC + 휴리스틱 12개)을 동일한 작은 seed 범위로 확인하려면 `--policies`를 생략한다.

```bash
env -u PYTHONPATH .venv/bin/python -m eval.heuristics \
  --seeds 0-1 --workers 1 \
  --outdir artifacts/heuristic_comparison/check_all
```

명목 조건의 기본 계획은 seed `1500-1999`를 포함해 500개 초기 조건이다. 전체 실행은 아래 명령으로 별도 시작한다. 13개 방법을 모두 쓰면 6500개 에피소드이므로, 실행 전에 `--dry-run`으로 계획을 확인한다. 환경 설치나 작은 검증이 이 전체 계획을 자동 실행하지 않는다.

```bash
env -u PYTHONPATH .venv/bin/python -m eval.heuristics \
  --config eval/heuristic_configs/manuscript_nominal.json \
  --workers 1 --outdir artifacts/heuristic_comparison/nominal
```

`--seeds`에는 양끝을 포함하는 범위 또는 쉼표 목록을 준다. 예: `1500-1999`, `0,7,42`. `--policies`는 아래 표의 이름을 쉼표로 연결한다. `--steps`는 빠른 연결 검사용이며, 6000보다 짧은 실행을 원고의 600초 수렴 비교로 해석하면 안 된다.

## 고정한 조건

| 항목 | 설정 |
|---|---|
| 물리 모델 | 일정 속도의 평면 unicycle, ACS alignment + bonding |
| 명목 개체 수 | 20대 |
| 초기 배치 | 한 변 250m 정사각형, 초기 방향 균등 샘플링 |
| 속도 / 최대 선회율 / 시간 간격 | 15m/s / 8/15rad/s / 0.1초 |
| ACS 계수 | λ=5, β=1/3, σ=1, K1=1, K2=3, r0=60m |
| 정보 접근 | 전체 통신, 선택은 ACS 입력에 적용 |
| 이웃 선택 적용 | alignment와 bonding 모두 |
| 관측 | 자기 진행 방향 기준 상대 위치·방향, 위치 정규화 `2/L` |
| 실행 길이 | 6000 제어 스텝 = 600초, 조기 종료 없음 |
| 수렴 판정 | 전체 궤적을 기록한 뒤 사후 판정 |
| 수렴 기준 ID | `c2_eval_w100_start` |

현재 원고의 평가 수렴 조건은 동시에 다음을 만족하는 최초 검출 구간이다.

1. 최근 50개 상태에서 매번 polarization `φ > 0.98`.
2. 최근 100개 상태에서 매번 `r0` 근접 그래프가 연결됨.
3. 같은 100개 상태에서 공간 엔트로피 `(최대−최소)/평균 < 0.05`.

수렴 시각은 검출 구간 시작과 그 검출 시점까지 이어진 정렬 구간 시작 중 늦은 지점이다. 상태 0은 초기 상태이고 상태 인덱스에 0.1초를 곱해 초 단위로 바꾼다. 학습 및 기존 수집 요약에서 쓰는 300개 상태·구간 끝 시각의 `main_c2_v1`과 구분한다.

원고에는 근접 연결을 `거리 ≤ r0`로 정의하지만 기존 공식 코드에는 `거리 < r0`가 있다. 이 로컬 비교 실행기는 원고에 맞춰 `≤ r0`를 사용한다. 따라서 정확히 경계 거리에 있는 상태에서는 기존 공식 평가와 결과가 다를 수 있다. 기존 평가 코드 및 과거 결과의 정의를 바꾸지는 않는다.

## 비교 방법과 파라미터

FC와 `nearest(k=12)`가 현재 원고에서 다룬 비학습 비교 대상이다. 나머지 방법 및 아래 기본 파라미터는 추가 비교를 위한 설정이며, 현재 원고에서 검증된 설정이나 최적 설정을 뜻하지 않는다. 대부분의 복잡한 휴리스틱은 다른 동역학·제어기를 전제로 한 방법의 이웃 선택 부분을 ACS에 적용하므로 결과에 이 사실을 표시해야 한다.

| 이름 | 선택 규칙 / 로컬 설정 |
|---|---|
| `fc` | 모든 외부 이웃 선택 |
| `random` | 외부 이웃을 각각 확률 0.5로 선택 |
| `distance` | 물리적 거리 `radius_m=60` 이내 |
| `nearest` | 가장 가까운 외부 이웃 12개 |
| `farthest` | 가장 먼 외부 이웃 12개 |
| `voronoi` | 보로노이 인접점 |
| `mti` | k=12, 반경 60m, 전환 문턱 0.1/0.5rad |
| `highest_degree` | 연결 차수 상위 12개 |
| `mfnn` | k=13으로 12개 각도 구역 사용 |
| `active_search` | 관측 이력과 시야 이탈 관련 선택, 나머지는 구현 기본값 |
| `gazing_preference` | 선호 시선 기반 확률 선택, 구현 기본값 |
| `motion_salience` | 상태 전환 문턱 1.0, 나머지는 구현 기본값 |
| `visual_attention` | 물리 거리의 시각적 크기 변화와 단위 속도·방향 벡터를 사용하는 로컬 탐색 변형 |

`radius_m`는 이 실행기의 물리 단위 파라미터다. 기존 baseline 클래스의 정규화된 `distance_threshold`에 60을 직접 넣는 것과 다르다. `nearest`와 `farthest`의 k는 자기 자신을 제외한다. `mfnn`의 기존 k는 `k−1`개 구역을 만들므로 12구역에 k=13을 지정했다.

전체 통신 그래프에서 모든 에이전트의 차수는 같다. 따라서 `highest_degree`는 동률 처리가 결과를 좌우하며, 이 조건에서는 차수를 활용하는 방법의 장점을 검증할 수 없다. `active_search`의 원래 탐색 회전 및 `gazing_preference`의 원래 힘 모델까지 재현했다고 해석해서도 안 된다. 원 알고리즘 충실도와 ACS에 이식한 선택기 성능은 별도로 검토한다.

로컬 어댑터 구현은 `eval/heuristic_policies.py`에 있다. 결과마다 `implementation_id`, `status`를 기록한다. Visual Attention은 `local_visual_attention_unit_vectors_v1`이며, `χ=(1+unit(v_j)·unit(p_j−p_i))/2`로 둔 것은 원전 수식을 확인한 결과가 아닌 명시적인 로컬 모델 선택이다. 원래 DLN-S를 정확히 재현했다고 해석하면 안 된다. MST는 실제 `time_interval`초 전의 공통 세계 좌표계 시선 방향을 비교하며, 기본 1초는 10스텝 이력을 뜻한다. Voronoi에서 공선·중복·계산 불가능한 배열은 유효 이웃 전체 선택으로 처리하고 횟수를 원시 궤적 메타데이터에 남긴다.

## 초기 조건과 난수

모든 방법은 같은 환경 seed에서 동일한 초기 위치·방향을 사용한다. 에피소드마다 새 정책 인스턴스를 만들어 이력·내부 상태를 초기화한다. 확률적 정책의 난수는 설정의 `policy_seed=42`와 환경 seed를 바탕으로 재현 가능하게 분리한다. 서로 다른 정책이 동일한 난수열을 소비한다는 의미는 아니다.

정책 파라미터를 바꿀 때는 JSON을 별도 파일로 복사해 `--config`로 지정한다. 비교 조건, seed 범위, 모든 파라미터와 기준을 함께 기록해야 하며 한 seed의 결과로 파라미터를 최적화하거나 우열을 결론 내리지 않는다.

## 출력과 해석

기본 출력 폴더는 `artifacts/heuristic_comparison/nominal`이다. `--outdir`로 각 실행의 위치를 지정할 수 있다.

| 파일 | 내용 |
|---|---|
| `manifest.json` | 설정·기준·실행 범위 등 실행 근거 |
| `episodes.csv` | 방법·초기 조건별 수렴 여부, 수렴 시각, 비용 |
| `summary.csv` | 방법별 성공률 및 성공 에피소드의 시간·비용 요약 |
| `paired_vs_fc.csv` | 동일 초기 조건의 FC 대비 비교 |
| `comparison.png` | 성공률의 Wilson 구간, 성공한 실행의 시간·E1·E2 중앙값/IQR |
| `raw/` | 방법·초기 조건별 원시 궤적과 제어 입력 |

중단된 실행을 이어갈 때는 같은 명령에 `--resume`을 추가한다. 원고·실행 코드·파라미터·seed가 바뀌면 재사용을 거부하므로 새 출력 폴더를 지정한다. 구현 예외는 수렴 실패로 세지 않으며 `errors.json`에 기록하고 실행을 실패 처리한다. 모든 에피소드가 완료되어야 최종 비교표를 만든다. Wilcoxon 검정은 양쪽 모두 성공한 짝이 6개 미만이면 생략하고, 그 이상에서는 다중비교 보정 전 p값임을 표에 남긴다.

핵심 비용은 원고의 `E1 = v·dt·Σ mean|u|`와 `E2 = dt·Σ mean(u²)`다. 수렴 상태 인덱스가 `t_c`이면 그 상태를 만들기까지 적용한 제어 `controls[:t_c]`만 누적한다. 실패 시 수렴까지의 시간·비용은 정의되지 않으므로 성공률과 함께 읽는다. FC와의 시간·비용 비교는 양쪽 모두 성공한 동일 초기 조건에서 해석한다.

기존 수집 요약의 `J`는 시간 벌점을 포함해 `J = E1 + ρ·수렴시간`이다. 이를 원고의 E1 또는 E2로 바꾸어 부르지 않는다. 짧은 실행에서 수렴하지 않은 것은 전체 600초에서의 실패를 의미하지 않는다.

이 구성은 로컬 CPU 비교용이다. 원격 저장소에 push하거나 논문 원고를 수정하지 않는다. 비교 결과가 생겨도 원 휴리스틱 논문의 제어기 전체 재현이나 현재 원고의 12,300회 집계 수치 재현을 자동으로 보장하지 않는다.
