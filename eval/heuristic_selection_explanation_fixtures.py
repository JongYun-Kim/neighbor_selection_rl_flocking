"""Independent raw-data expectations for the JavaScript selection explanations."""
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import QhullError, Voronoi
from eval.heuristic_policies import create_policy
from eval.heuristic_attention_batch import AttentionBatch

ROOT = Path(__file__).resolve().parents[1] / 'artifacts/heuristic_study_20261103'
OUT = ROOT / 'nonfc_trajectory_cases_20261112'


def sha(content):
    return hashlib.sha256(content).hexdigest()


def evidence_fields(entry):
    """Decode metadata directly; independent of the exporter's decoder."""
    payload = gzip.decompress((OUT / entry['path']).read_bytes())
    fields = {}
    for field in entry['fields']:
        raw = payload[field['offset']:field['offset'] + field['nbytes']]
        if field['encoding'] == 'xor_time_byte_shuffle':
            bits = np.frombuffer(raw, dtype='u1').reshape(8, -1).T.copy().view('<u8').reshape(field['shape'])
            values = np.bitwise_xor.accumulate(bits, axis=0).view('<f8')
        else:
            values = np.frombuffer(raw, dtype='<' + field['dtype']).reshape(field['shape'])
        assert sha(values.tobytes()) == field['decoded_sha256']
        fields[field['name']] = values
    return fields


def body_bearings(states, ego):
    rel = states[:, :2] - states[ego, :2]
    heading = states[ego, 4]
    body = np.stack((rel[:, 0]*np.cos(heading) + rel[:, 1]*np.sin(heading),
                     -rel[:, 0]*np.sin(heading) + rel[:, 1]*np.cos(heading)), axis=-1)/125.
    return body, np.arctan2(body[:, 1], body[:, 0])


def expected(case, states, actions, fields, t, ego):
    p, policy = case['parameters'], case['policy']
    current = states[t]
    ids = np.delete(np.arange(20), ego)
    rel = current[:, :2] - current[ego, :2]
    distance = np.linalg.norm(rel, axis=-1)
    unit = rel / np.maximum(distance[:, None], 1e-12)
    near = ids[np.lexsort((ids, distance[ids]))]
    far = ids[np.lexsort((ids, -distance[ids]))]
    ranks = {int(j): i+1 for i, j in enumerate(near)}
    far_ranks = {int(j): i+1 for i, j in enumerate(far)}
    chosen = np.flatnonzero(actions[t, ego]).tolist() if t < 6000 else []
    chosen = [i for i in chosen if i != ego]
    result = dict(t=t, ego=ego, selected=chosen, terminal=t == 6000,
                  exact_geometry='positions' in fields, rows=[])
    values = {}
    if t < 6000:
        if policy in ('nearest', 'highest_degree'):
            assert sorted(near[:p.get('k', p.get('beta'))].tolist()) == chosen
        elif policy == 'farthest':
            assert sorted(far[:p['k']].tolist()) == chosen
        elif policy == 'fc':
            assert chosen == ids.tolist()
        elif policy == 'distance':
            assert ids[distance[ids] <= p['radius_m']].tolist() == chosen
        elif policy == 'voronoi':
            points = current[:, :2]
            fallback = len(np.unique(points, axis=0)) != 20 or np.linalg.matrix_rank(points-points[:1]) < 2
            if not fallback:
                try:
                    diagram = Voronoi(points)
                    adjacency = {int(b if a == ego else a) for a, b in diagram.ridge_points if a == ego or b == ego}
                except QhullError:
                    fallback = True
            assert (ids.tolist() if fallback else sorted(adjacency)) == chosen
            result['voronoi_fallback'] = bool(fallback)
        elif policy == 'mfnn':
            _, angle = body_bearings(current, ego)
            sectors = np.minimum(p['k']-2, np.floor((angle+np.pi)*(p['k']-1)/(2*np.pi)).astype(int))
            sector_rank = np.zeros(20, int)
            winners = []
            for sector in np.unique(sectors[ids]):
                members = ids[sectors[ids] == sector]
                order = members[np.lexsort((members, distance[members]))]
                sector_rank[order] = np.arange(1, len(order)+1)
                winners.append(int(order[0]))
            assert sorted(winners) == chosen
            values.update(sector=sectors, sectorRank=sector_rank)
        elif policy == 'mti':
            mode = int(fields['mti_mode_before'][t, ego])
            after = int(fields['mti_mode_after'][t, ego])
            pair = [int(j) for j in fields['mti_sampled_pair'][t, ego] if j >= 0]
            switch = float(fields['mti_switch_value_rad'][t, ego])
            result.update(mode=mode, nextMode=after, pair=pair,
                          switchValue=switch if np.isfinite(switch) else None)
            assert (sorted(near[:p['k']].tolist()) if mode == 0 else ids[distance[ids] <= p['radius_m']].tolist()) == chosen
        elif policy == 'active_search':
            random = t == 0 or p['time_window'] == 1 or not p['alignment_enabled'] or not p['search_enabled']
            result['randomBranch'] = random
            if random:
                values['probability'] = np.full(20, 1/19)
            else:
                _, current_angle = body_bearings(current, ego)
                _, previous_angle = body_bearings(states[t-1], ego)
                delta = current_angle-previous_angle
                change = np.abs(np.arctan2(np.sin(delta), np.cos(delta)))
                scores = change*np.abs(current_angle)
                assert int(ids[np.argmax(scores[ids])]) == chosen[0]
                values.update(bearing=current_angle, pastBearing=previous_angle, change=change, score=scores)
        elif policy == 'motion_salience':
            lag = int(round(p['time_interval']/.1))
            score = np.zeros(20)
            turn = np.zeros(20)
            if t >= lag:
                past = states[t-lag, :, :2]-states[t-lag, ego, :2]
                past_distance = np.linalg.norm(past, axis=-1)
                past_unit = past/np.maximum(past_distance[:, None], 1e-12)
                turn = np.arccos(np.clip((past_unit*unit).sum(axis=-1), -1, 1))
                turn[(distance <= 1e-12) | (past_distance <= 1e-12)] = 0
                score = turn/p['time_interval']*p['scaling_factor']
            candidate = np.zeros(20, bool); candidate[near[:p['k_neighbors']]] = True
            values.update(score=score, turn=turn, candidate=candidate)
            result.update(warm=t < lag, focus=bool(fields['motion_focus_after'][t, ego]),
                          target=int(fields['motion_target_after'][t, ego]),
                          wasFocus=bool(fields['motion_focus_before'][t, ego]),
                          previousTarget=int(fields['motion_target_before'][t, ego]))
            target = result['previousTarget'] if result['wasFocus'] else result['target']
            result['velocityDifference'] = float(15*np.hypot(np.cos(current[ego, 4])-np.cos(current[target, 4]),
                np.sin(current[ego, 4])-np.sin(current[target, 4]))) if target >= 0 else None
            if not result['focus']:
                assert sorted(near[:p['k_neighbors']].tolist()) == chosen
            else:
                assert chosen == [result['target']]
        elif policy == 'gazing_preference':
            body, _ = body_bearings(current, ego)
            unit_body = body/np.maximum(np.linalg.norm(body, axis=-1)[:, None], 1e-8)
            gaze = np.array([np.cos(p['theta_g']), np.sin(p['theta_g'])])
            angle = np.arccos(np.clip((unit_body*gaze).sum(axis=-1), -1, 1))
            scores = (np.pi-angle)**p['lambda_coef']
            total = scores[ids].sum()
            values.update(angleError=angle, score=scores,
                          probability=scores/total if total > 1e-8 else np.full(20, 1/19))
        elif policy == 'visual_attention':
            visual = 2*np.arctan2(p['robot_radius_m'], np.maximum(distance, 1e-12))
            velocities = np.stack((np.cos(current[:, 4]), np.sin(current[:, 4])), axis=-1)
            chi = np.clip((1+(unit*velocities).sum(axis=-1))/2, 0, 1)
            previous_angle = np.full(20, np.nan); previous_chi = np.full(20, np.nan); decline = np.zeros(20)
            scores = np.zeros(20)
            if t:
                past = states[t-1, :, :2]-states[t-1, ego, :2]
                past_distance = np.linalg.norm(past, axis=-1)
                past_unit = past/np.maximum(past_distance[:, None], 1e-12)
                previous_angle = 2*np.arctan2(p['robot_radius_m'], np.maximum(past_distance, 1e-12))
                previous_velocity = np.stack((np.cos(states[t-1, :, 4]), np.sin(states[t-1, :, 4])), axis=-1)
                previous_chi = np.clip((1+(past_unit*previous_velocity).sum(axis=-1))/2, 0, 1)
                decline = np.maximum(0, (previous_angle-visual)/np.maximum(previous_angle, 1e-12)/.1)
                scores = decline*previous_chi*chi
            maximum = scores[ids].max()
            weights = (scores/maximum)**p['selection_preference'] if maximum > 0 else np.zeros(20)
            total = weights[ids].sum()
            probability = weights/total if total else np.full(20, 1/19)
            values.update(visualAngle=visual, previousAngle=previous_angle, chi=chi, previousChi=previous_chi,
                          decline=decline, score=scores, probability=probability)
            result['uniform'] = bool(total == 0)
        elif policy == 'random':
            values['probability'] = np.full(20, p['selection_probability'])
    for j in ids:
        row = dict(id=int(j), distance=float(distance[j]), rank=ranks[int(j)], farRank=far_ranks[int(j)])
        for name, array in values.items():
            value = array[j].item()
            row[name] = None if isinstance(value, float) and not np.isfinite(value) else value
        result['rows'].append(row)
    return result


def main():
    dense_bytes = (OUT/'dense_viewer_data.json').read_bytes()
    evidence_bytes = (OUT/'explanation_manifest.json').read_bytes()
    dense, evidence = json.loads(dense_bytes), json.loads(evidence_bytes)
    assert evidence['source_dense_manifest_sha256'] == sha(dense_bytes)
    cases = {}
    for case in dense['cases']:
        fields = evidence_fields(evidence['cases'][case['id']]) if case['id'] in evidence['cases'] else {}
        with np.load(ROOT/case['raw_path'], allow_pickle=False) as raw:
            states, actions = raw['agent_states'], raw['binary_actions']
            probes = {(t, ego) for t in (0, 1, 9, 10, 11, 444, 5999, 6000) for ego in (0, 19)}
            if case['policy'] == 'mti':
                changed = np.argwhere(fields['mti_mode_before'][:-1] != fields['mti_mode_after'][:-1])
                for t, ego in changed[:4]:
                    probes.add((int(t), int(ego))); probes.add((int(t+1), int(ego)))
            if case['policy'] == 'motion_salience':
                before = fields['motion_focus_before'][:6000].astype(bool)
                after = fields['motion_focus_after'][:6000].astype(bool)
                for stage in (~before & after, before & after, before & ~after):
                    for t, ego in np.argwhere(stage)[:2]:
                        probes.add((int(t), int(ego)))
                        probes.add((min(int(t)+1, 5999), int(ego)))
            if case['id'] == 'nearest_12_s1541':
                probes.add((444, 14))
            cases[case['id']] = [expected(case, states, actions, fields, t, ego) for t, ego in sorted(probes)]
    # A coincident external point has a zero body bearing even when ego turns.
    # Computing atan2(world_y, world_x)-heading invents a nonzero score here.
    states = np.zeros((2, 20, 5), dtype=float)
    states[:, :, 0] = 1
    states[:, :2, 0] = 0
    states[:, 0, 4] = [.4, 1.1]
    states[:, :, 2] = 15*np.cos(states[:, :, 4])
    states[:, :, 3] = 15*np.sin(states[:, :, 4])
    env = SimpleNamespace(config=SimpleNamespace(env=SimpleNamespace(dt=.1, periodic_boundary=False),
                          control=SimpleNamespace(speed=15.)), episode_position_bound=250.)
    selector, metadata = create_policy('active_search', env, {'time_window': 10}, 42)
    obs = dict(padding_mask=np.ones(20, bool), neighbor_masks=np.ones((20, 20), bool))
    actions = []
    for state in states:
        env.state = dict(agent_states=state)
        actions.append(selector(obs))
    actions = np.array(actions)
    masks = actions.copy(); masks[:, np.arange(20), np.arange(20)] = 0
    masks = (masks.astype(np.uint32)*(1 << np.arange(20, dtype=np.uint32))).sum(axis=-1)
    synthetic = dict(id='synthetic_active_coincident', policy='active_search', parameters=metadata['parameters'],
                     positions=states[..., :2].tolist(), headings=states[..., 4].tolist(), neighbors=masks.tolist())
    fixture = expected(synthetic, states, actions, {'positions': states[..., :2]}, 1, 0)
    assert fixture['selected'] == [2] and fixture['rows'][0]['score'] == 0

    # Four meaningful post-warmup stages: enter, retain a now-distant target,
    # leave despite another candidate exceeding C, and enter on the next step.
    motion_states = np.zeros((14, 20, 5), dtype=float)
    motion_states[:, :, 0] = 1000+np.arange(20)*100
    motion_states[:, :, 1] = np.arange(20)*20
    motion_states[:, 0, :2] = [0, 0]
    motion_states[:, 1, :2] = [10, 0]
    motion_states[:, 2, :2] = [20, 0]
    motion_states[:, 1, 4] = np.pi/2
    motion_states[10, 1, :2] = [0, 10]
    motion_states[11:, 1, :2] = [0, 1000]
    motion_states[11:, 2, :2] = [1, 0]
    motion_states[11:, 3, :2] = [2, 0]
    motion_states[12:, 2, :2] = [0, 1]
    motion_states[12:, 1, 4] = 0
    motion_states[:, :, 2] = 15*np.cos(motion_states[:, :, 4])
    motion_states[:, :, 3] = 15*np.sin(motion_states[:, :, 4])
    canonical, motion_meta = create_policy('motion_salience', env, {'k_neighbors': 2, 'motion_salience_threshold': 1.}, 42)
    batch = AttentionBatch('motion_salience', [motion_meta['parameters']], [np.random.RandomState(42)], 20)
    state_fields = {name: np.zeros((14, 20), dtype=int) for name in
                    ('motion_focus_before', 'motion_focus_after', 'motion_target_before', 'motion_target_after')}
    motion_actions = []
    for t, state in enumerate(motion_states):
        state_fields['motion_focus_before'][t] = batch.focus[0]
        state_fields['motion_target_before'][t] = np.where(batch.focus[0], batch.target[0], -1)
        action = batch(motion_states[t:t+1])[0]
        env.state = dict(agent_states=state)
        np.testing.assert_array_equal(action, canonical(obs))
        state_fields['motion_focus_after'][t] = batch.focus[0]
        state_fields['motion_target_after'][t] = np.where(batch.focus[0], batch.target[0], -1)
        motion_actions.append(action)
    motion_actions = np.array(motion_actions)
    mask = motion_actions.copy(); mask[:, np.arange(20), np.arange(20)] = 0
    mask = (mask.astype(np.uint32)*(1 << np.arange(20, dtype=np.uint32))).sum(axis=-1)
    motion_case = dict(id='synthetic_motion_focus_stages', policy='motion_salience', parameters=motion_meta['parameters'],
        positions=motion_states[..., :2].tolist(), headings=motion_states[..., 4].tolist(), neighbors=mask.tolist(),
        explanation={key: value.ravel().tolist() for key, value in state_fields.items()})
    motion_fixtures = [expected(motion_case, motion_states, motion_actions, state_fields, t, 0) for t in (9, 10, 11, 12, 13)]
    assert [x['selected'] for x in motion_fixtures] == [[1, 2], [1], [1], [2, 3], [2]]
    assert not motion_fixtures[2]['rows'][0]['candidate'] and motion_fixtures[3]['rows'][1]['score'] > 1
    result = dict(source_dense_manifest_sha256=sha(dense_bytes), source_evidence_manifest_sha256=sha(evidence_bytes),
                  cases=cases, sample_count=sum(map(len, cases.values())),
                  synthetic_active_coincident=dict(case=synthetic, expected=fixture),
                  synthetic_motion_focus=dict(case=motion_case, expected=motion_fixtures))
    target = OUT/'SELECTION_EXPLANATION_FIXTURES.json'
    target.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False))
    print('Independent raw-data fixtures:', len(cases), 'episodes;', result['sample_count'], 'ego frames;', target)


if __name__ == '__main__':
    main()
