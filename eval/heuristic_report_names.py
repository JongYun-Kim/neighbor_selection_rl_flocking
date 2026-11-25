"""English method names, families, sources and rule text shared by the visual report.

Policy keys are the identifiers used in the experiment files. Display names are
English; explanations stay in Korean like the rest of the report.
"""

FAMILIES = [
    # key, Korean title, the question the family answers
    ('reference', '기준선', '모든 이웃을 쓰면 어떻게 되는가'),
    ('count', '개수·거리', '몇 명을, 얼마나 가까이까지 고를 것인가'),
    ('structure', '공간 구조', '배치의 기하·그래프 구조로 누구를 고를 것인가'),
    ('switching', '상태 전환', '주변 상태에 따라 고르는 규칙을 바꿀 것인가'),
    ('attention', '지각·주의', '시각 단서로 주목할 한 명을 누구로 할 것인가'),
]

# key, short (charts), full name, family, source, DOI or None
METHODS = [
    ('fc', 'FC', 'Full Connectivity', 'reference', '원고 기준선 · ACS 원형', None),
    ('random', 'Random', 'Random Selection', 'count', '일반 규칙', None),
    ('distance', 'Metric Distance', 'Metric Distance', 'count', '일반 규칙', None),
    ('nearest', 'k-NN', 'k-Nearest Neighbors', 'count', '원고 비교군 (k=12)', None),
    ('farthest', 'k-Farthest', 'k-Farthest Neighbors', 'count', '대조 규칙', None),
    ('voronoi', 'Voronoi', 'Voronoi Neighbors', 'structure', 'Ginelli & Chaté, PRL 2010', '10.1103/PhysRevLett.105.168103'),
    ('highest_degree', 'Highest Degree', 'Highest Degree', 'structure', 'Lu et al., Physica A 2021', '10.1016/j.physa.2021.126567'),
    ('mfnn', 'MFNN', 'Modified Fixed Number of Neighbors', 'structure', 'Zhang et al., Physica A 2023', '10.1016/j.physa.2023.129203'),
    ('mti', 'MTI', 'Metric–Topological Interaction', 'switching', 'Niizato & Gunji, Ecol. Model. 2011', '10.1016/j.ecolmodel.2011.06.008'),
    ('motion_salience', 'MST', 'Motion Salience Threshold', 'switching', 'Li et al., Robot. Auton. Syst. 2025', '10.1016/j.robot.2025.105055'),
    ('active_search', 'Active Search', 'Active Search', 'attention', 'Zhou et al., IEEE RA-L 2025', '10.1109/LRA.2025.3568311'),
    ('gazing_preference', 'Gazing Preference', 'Gazing Preference', 'attention', 'Zhou et al., IEEE RA-L 2025', '10.1109/LRA.2025.3560897'),
    ('visual_attention', 'Visual Attention', 'Visual Attention-Based Neighbor Selection (DLN-S)', 'attention', 'Zheng et al., IEEE RA-L 2024', '10.1109/LRA.2024.3458596'),
]

ORDER = [m[0] for m in METHODS]
SHORT = {m[0]: m[1] for m in METHODS}
FULL = {m[0]: m[2] for m in METHODS}
FAMILY = {m[0]: m[3] for m in METHODS}
SOURCE = {m[0]: m[4] for m in METHODS}
DOI = {m[0]: m[5] for m in METHODS}
FAMILY_TITLE = {f[0]: f[1] for f in FAMILIES}


def display(policy):
    """Short name, plus the full name when the short one is an abbreviation."""
    short, full = SHORT[policy], FULL[policy]
    return short if short == full else f'{short} · {full}'


# Rule text: what the selector does in this experiment, the searched range, and
# how the port differs from the source method. Kept in one place so cards,
# tables and the trajectory viewer use the same wording.
RULES = {
    'fc': dict(
        rule='다른 19대를 모두 고릅니다. ACS를 원래 형태로 쓰는 기준선입니다.',
        search='파라미터 없음',
        caveat=''),
    'random': dict(
        rule='매 스텝 각 이웃을 확률 p로 독립 추첨합니다. 고르는 인원은 평균 19p명이고 스텝마다 바뀝니다.',
        search='p = 0–1 (25개 값)',
        caveat='p=1이면 FC와 같습니다.'),
    'distance': dict(
        rule='물리 거리 반경 R(m) 안의 이웃을 모두 고릅니다. 고르는 인원은 배치에 따라 스텝마다 바뀝니다.',
        search='R = 5–1000 m (79개 값)',
        caveat='기본값 R=60m은 결합 거리 r0와 같습니다.'),
    'nearest': dict(
        rule='자신을 뺀 이웃 중 가까운 순서로 k명을 고릅니다. 원고의 비교군입니다.',
        search='k = 1–19',
        caveat='k=19이면 FC와 같습니다.'),
    'farthest': dict(
        rule='자신을 뺀 이웃 중 먼 순서로 k명을 고릅니다. k-NN과 반대 방향의 대조 규칙입니다.',
        search='k = 1–19',
        caveat='k=19이면 FC와 같습니다.'),
    'voronoi': dict(
        rule='보로노이 셀의 경계를 공유하는 이웃을 고릅니다. 고르는 인원은 배치가 정합니다.',
        search='파라미터 없음',
        caveat='공선·중복 배치처럼 셀을 계산할 수 없으면 전체 이웃으로 대체합니다.'),
    'highest_degree': dict(
        rule='연결 수(차수)가 많은 이웃부터 β명을 고르고, 동률이면 가까운 순서로 고릅니다.',
        search='β = 1–19',
        caveat='완전 통신에서는 모든 차수가 같아 k-NN(k=β)과 선택이 같습니다.'),
    'mfnn': dict(
        rule='진행 방향 기준으로 주변을 같은 각도의 구역 s개로 나누고, 이웃이 있는 구역마다 가장 가까운 1명을 고릅니다.',
        search='s = 1–128, 192, 256 (130개 값, 코드 k = s+1)',
        caveat='구역 수는 이웃 수가 아닙니다. 빈 구역에서는 고르지 않습니다. 원전 구역 규칙과의 완전한 일치는 미확인입니다.'),
    'mti': dict(
        rule='에이전트마다 두 모드를 오갑니다. TOP은 가까운 k명, MET은 반경 R 안 전원을 고릅니다. '
             '주변과 정렬되면(방향 차 ≤ 0.1 rad) MET로, 무작위 두 이웃의 방향 차가 0.5 rad를 넘으면 TOP으로 돌아갑니다.',
        search='k = 1–19 × R = 20–250 m (171개 조합), 전환 문턱 고정',
        caveat='전환 문턱은 고정했고 원전 전환식과의 일치는 미검증입니다.'),
    'motion_salience': dict(
        rule='평소에는 가까운 k명을 봅니다. 어떤 이웃의 시선 방향 변화율(1초 기준, 배율 100)이 문턱 C를 넘으면 그 1명에게만 집중하고, '
             '속도 차가 0.2 m/s 아래로 떨어지면 집중을 풉니다.',
        search='k = 1–19 × C = 0–350 (570개 조합)',
        caveat='C ≥ 315는 점수 상한 100π를 넘어 집중이 켜지지 않으므로 k-NN과 같습니다.'),
    'active_search': dict(
        rule='직전 0.1초 동안 방위가 가장 크게 변한 이웃 1명을 고릅니다.',
        search='고정 규칙 (이력 길이는 결과에 영향 없음)',
        caveat='원전의 시야 제한과, 이웃이 없을 때의 탐색 회전은 빠졌습니다. 선택 규칙만 옮겼습니다.'),
    'gazing_preference': dict(
        rule='진행 방향 기준 선호 각도 θ에 가까운 이웃일수록 높은 확률로 매 스텝 1명을 추첨합니다.',
        search='θ = −90–90° (37개 값), λ = 3 고정',
        caveat='원전은 회전 군집(milling)을 유도하는 규칙이고 별도의 시선 힘을 씁니다. β는 선택에 쓰이지 않습니다.'),
    'visual_attention': dict(
        rule='시각 크기가 빨리 줄어드는(멀어지는) 이웃일수록 높은 확률로 매 스텝 1명을 추첨합니다. 확률은 점수^α에 비례합니다.',
        search='α = 0.1–8 (36개 값), 시각 반경 1 m 고정',
        caveat='점수 식의 방향 항은 로컬에서 정한 탐색적 모델이며 원전 DLN-S 식과의 일치는 미검증입니다.'),
}
