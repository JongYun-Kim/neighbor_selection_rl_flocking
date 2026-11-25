"""Replay saved states to export exact evidence for the neighbor-choice display.

No dynamics are simulated or changed. Each action produced from the saved states
must equal the original binary_actions record. Exact geometry is exported only
for rules whose geometric boundaries, probabilities, or history need it.
"""
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from eval.heuristic_attention_batch import AttentionBatch, POLICIES
from eval.heuristic_policies import create_policy
from eval.heuristic_sweep_engine import _actions

ROOT = Path(__file__).resolve().parents[1] / 'artifacts/heuristic_study_20261103'
OUT = ROOT / 'nonfc_trajectory_cases_20261112'
EXACT_POLICIES = {'mti', 'active_search', 'motion_salience', 'gazing_preference',
                  'visual_attention', 'mfnn', 'voronoi'}
RANK_POLICIES = {'nearest', 'farthest', 'highest_degree'}


def sha(content):
    return hashlib.sha256(content).hexdigest()


def encode_field(array, encoding):
    a = np.ascontiguousarray(array)
    if encoding == 'plain':
        return a.tobytes()
    assert a.dtype == np.dtype('<f8') and encoding == 'xor_time_byte_shuffle'
    bits = a.view('<u8')
    delta = bits.copy()
    delta[1:] = bits[1:] ^ bits[:-1]
    return delta.view('u1').reshape(-1, 8).T.copy().tobytes()


def decode_field(content, field):
    raw = content[field['offset']:field['offset'] + field['nbytes']]
    dtype = np.dtype('<' + field['dtype'])
    if field['encoding'] == 'plain':
        return np.frombuffer(raw, dtype=dtype).reshape(field['shape'])
    bits = np.frombuffer(raw, dtype='u1').reshape(8, -1).T.copy().view('<u8').reshape(field['shape'])
    return np.bitwise_xor.accumulate(bits, axis=0).view('<f8')


class _SampleRecorder:
    def __init__(self, rng, pairs):
        self.rng, self.pairs = rng, pairs
        self.step, self.agent = 0, 0

    def choice(self, *args, **kwargs):
        result = self.rng.choice(*args, **kwargs)
        self.pairs[self.step, self.agent] = result
        return result


def recover_case(case):
    raw_bytes = (ROOT / case['raw_path']).read_bytes()
    assert sha(raw_bytes) == case['raw_sha256']
    with np.load(ROOT / case['raw_path'], allow_pickle=False) as raw:
        states = raw['agent_states'].copy()
        original = raw['binary_actions'].copy()
    frames, n = states.shape[:2]
    assert (frames, n) == (6001, 20) and original.shape == (6000, 20, 20)
    policy, params = case['policy'], case['parameters']
    seed = int(np.random.SeedSequence([42, case['seed']]).generate_state(1)[0])
    values = {
        'positions': np.ascontiguousarray(states[..., :2], dtype='<f8'),
        'headings': np.ascontiguousarray(states[..., 4], dtype='<f8'),
    } if policy in EXACT_POLICIES else {}
    if policy in RANK_POLICIES:
        distance = np.linalg.norm(states[:-1, None, :, :2] - states[:-1, :, None, :2], axis=-1)
        for name, sign in [('nearest_rank', 1)] + ([('farthest_rank', -1)] if policy == 'farthest' else []):
            key = distance * sign
            key[:, np.arange(n), np.arange(n)] = np.inf
            order = np.argsort(key, axis=-1, kind='stable')
            ranks = np.empty((frames, n, n), dtype='u1')
            np.put_along_axis(ranks[:-1], order, np.broadcast_to(np.arange(1, n+1, dtype='u1'), order.shape), axis=2)
            ranks[:, np.arange(n), np.arange(n)] = 255
            ranks[-1] = 255
            values[name] = ranks
    if policy == 'mti':
        values.update(mti_mode_before=np.full((frames, n), 255, dtype='u1'),
                      mti_mode_after=np.full((frames, n), 255, dtype='u1'),
                      mti_switch_value_rad=np.full((frames, n), np.nan, dtype='<f8'),
                      mti_sampled_pair=np.full((frames, n, 2), -1, dtype='i1'))
        env = SimpleNamespace(config=SimpleNamespace(env=SimpleNamespace(dt=.1, periodic_boundary=False),
                              control=SimpleNamespace(speed=15.0)), episode_position_bound=250.)
        selector, _ = create_policy(policy, env, params, seed)
        obs = dict(padding_mask=np.ones(n, bool), neighbor_masks=np.ones((n, n), bool))
        delegate = selector.delegate
        recorder = _SampleRecorder(delegate.rng, values['mti_sampled_pair'])
        delegate.rng = recorder
        top_check, met_check = delegate._check_top_to_met_switch, delegate._check_met_to_top_switch

        def top(i, selected, rel):
            angles = rel[i, selected]
            values['mti_switch_value_rad'][recorder.step, i] = abs(np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles))))
            return top_check(i, selected, rel)

        def met(i, selected, rel):
            recorder.agent = i
            result = met_check(i, selected, rel)
            a, b = values['mti_sampled_pair'][recorder.step, i]
            assert a >= 0 and b >= 0 and a != b
            delta = rel[i, a] - rel[i, b]
            values['mti_switch_value_rad'][recorder.step, i] = abs(np.arctan2(np.sin(delta), np.cos(delta)))
            return result

        delegate._check_top_to_met_switch, delegate._check_met_to_top_switch = top, met
    elif policy in POLICIES:
        selector = AttentionBatch(policy, [params], [np.random.RandomState(seed)], n)
        if policy == 'motion_salience':
            values.update(motion_focus_before=np.full((frames, n), 255, dtype='u1'),
                          motion_focus_after=np.full((frames, n), 255, dtype='u1'),
                          motion_target_before=np.full((frames, n), -1, dtype='i1'),
                          motion_target_after=np.full((frames, n), -1, dtype='i1'),
                          motion_max_salience=np.full((frames, n), np.nan, dtype='<f8'),
                          motion_candidate_target=np.full((frames, n), -1, dtype='i1'),
                          motion_velocity_difference=np.full((frames, n), np.nan, dtype='<f8'))
    else:
        rngs, fallbacks = [np.random.RandomState(seed)], np.zeros(1, np.int64)
    mismatch_count = 0
    for t in range(frames - 1):
        if policy == 'mti':
            recorder.step = t
            env.state = dict(agent_states=states[t])
            values['mti_mode_before'][t] = delegate.modes if delegate.modes is not None else 0
            action = selector(obs)
            values['mti_mode_after'][t] = delegate.modes
        elif policy in POLICIES:
            if policy == 'motion_salience':
                values['motion_focus_before'][t] = selector.focus[0]
                values['motion_target_before'][t] = np.where(selector.focus[0], selector.target[0], -1)
                # Follow the actual batch selector's arithmetic/order exactly. These
                # scalar decision values prevent browser libm roundoff near C=0
                # from contradicting a recorded enter/hold/release transition.
                pos, head = states[t:t+1, :, :2], states[t:t+1, :, 4]
                rel = pos[:, None, :, :] - pos[:, :, None, :]
                dist = np.linalg.norm(rel, axis=-1)
                direction = rel/np.maximum(dist[..., None], 1e-12)
                salience = np.zeros_like(dist)
                if len(selector.hist) == selector.hist.maxlen:
                    past = selector.hist[0]
                    salience = np.arccos(np.clip(np.sum(direction*past, axis=-1), -1, 1))/params['time_interval']*params['scaling_factor']
                    salience[(dist <= 1e-12) | (np.linalg.norm(past, axis=-1) <= 1e-12)] = 0
                rank = dist.copy(); rank[:, np.arange(n), np.arange(n)] = np.inf
                nearest = np.argsort(rank, axis=-1, kind='stable')[..., :min(n-1, params['k_neighbors'])]
                scores = np.take_along_axis(salience, nearest, axis=-1)
                target = np.take_along_axis(nearest, scores.argmax(axis=-1)[..., None], axis=-1)[..., 0]
                values['motion_max_salience'][t] = salience[0, np.arange(n), target[0]]
                values['motion_candidate_target'][t] = target[0]
                velocity = 15*np.stack((np.cos(head), np.sin(head)), axis=-1)
                dv = np.linalg.norm(velocity-velocity[np.arange(1)[:, None], selector.target], axis=-1)
                values['motion_velocity_difference'][t] = np.where(selector.focus[0], dv[0], np.nan)
            action = selector(states[t:t+1])[0]
            if policy == 'motion_salience':
                values['motion_focus_after'][t] = selector.focus[0]
                values['motion_target_after'][t] = np.where(selector.focus[0], selector.target[0], -1)
        else:
            distance = np.linalg.norm(states[t, None, :, :2] - states[t, :, None, :2], axis=-1)[None]
            action = _actions(policy, [params], states[t:t+1, :, :2], states[t:t+1, :, 4], distance, rngs, fallbacks)[0]
        if not np.array_equal(action, original[t]):
            mismatch_count += 1
            raise AssertionError((case['id'], 'saved action mismatch', t, np.argwhere(action != original[t]).tolist()))
    if policy == 'motion_salience' and params['motion_salience_threshold'] >= np.pi / params['time_interval'] * params['scaling_factor']:
        assert not values['motion_focus_after'][:-1].any()
    fields, chunks, offset = [], [], 0
    for name, array in values.items():
        encoding = 'xor_time_byte_shuffle' if name in ('positions', 'headings') else 'plain'
        packed = encode_field(array, encoding)
        field = dict(name=name, dtype=array.dtype.str[1:], shape=list(array.shape),
                     offset=offset, nbytes=len(packed), encoding=encoding,
                     decoded_sha256=sha(array.tobytes()))
        fields.append(field); chunks.append(packed); offset += len(packed)
    payload = b''.join(chunks)
    for field in fields:
        decoded = decode_field(payload, field)
        assert decoded.tobytes() == values[field['name']].tobytes()
    compressed = gzip.compress(payload, compresslevel=6, mtime=0)
    path = OUT / 'explanation_series' / (case['id'] + '.bin.gz')
    path.write_bytes(compressed)
    return dict(id=case['id'], policy=policy, path=str(path.relative_to(OUT)),
                sha256=sha(compressed), compressed_bytes=len(compressed),
                uncompressed_bytes=len(payload), frames=frames, agents=n, fields=fields,
                raw_sha256=case['raw_sha256'], action_steps_verified=frames-1,
                action_mismatches=mismatch_count, policy_rng_seed=seed)


def main():
    manifest_bytes = (OUT / 'dense_viewer_data.json').read_bytes()
    data = json.loads(manifest_bytes)
    cases = [c for c in data['cases'] if c['policy'] in EXACT_POLICIES | RANK_POLICIES]
    (OUT / 'explanation_series').mkdir(exist_ok=True)
    result = {}
    fingerprint = sha(Path(__file__).read_bytes())
    previous_path = OUT / 'explanation_manifest.json'
    if previous_path.exists():
        previous = json.loads(previous_path.read_text())
        if previous.get('exporter_fingerprint') == fingerprint:
            for case in cases:
                saved = previous['cases'].get(case['id'])
                if saved and saved['raw_sha256'] == case['raw_sha256'] and sha((OUT / saved['path']).read_bytes()) == saved['sha256']:
                    result[case['id']] = saved
    pending = [c for c in cases if c['id'] not in result]
    print('Cached', len(result), 'cases; recover', len(pending), flush=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(recover_case, c) for c in pending]
        for future in as_completed(futures):
            item = future.result(); result[item['id']] = item
            print('Verified exact choice evidence', len(result), '/', len(cases), item['id'], flush=True)
    output = dict(schema='trajectory-explanations-v1', frames=6001, agents=20,
                  exporter_fingerprint=fingerprint,
                  source_dense_manifest_sha256=sha(manifest_bytes),
                  cases={c['id']: result[c['id']] for c in cases},
                  terminal_rule='Frame 6000 has no action: state fields use 255/-1/NaN sentinels.',
                  geometry_rule='Exact original float64 positions/headings; XOR of IEEE754 bits with previous time slice, then byte-plane shuffle, losslessly gzipped.',
                  state_rule='MTI before mode chooses this step; after mode applies next step. Motion before/after describe focus update within this step.',
                  rank_rule='nearest_rank/farthest_rank are 1..19, self and terminal frame 255; distance ties break by ascending agent ID in either order.',
                  random_rule='Policy RNG SeedSequence([42, episode_seed]); actual original sampled actions are verified, never resampled for display.')
    content = json.dumps(output, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'explanation_manifest.json').write_bytes(content)
    proof = dict(all_checks_passed=True, schema=output['schema'], cases=len(cases),
                 action_steps_verified=sum(c['action_steps_verified'] for c in result.values()),
                 directed_choices_verified=sum(c['action_steps_verified']*20 for c in result.values()),
                 action_mismatches=0, geometry_lossless=True, raw_source_hashes_verified=True,
                 source_dense_manifest_sha256=sha(manifest_bytes),
                 manifest_sha256=sha(content), compressed_bytes=sum(c['compressed_bytes'] for c in result.values()))
    (OUT / 'EXPLANATION_INTEGRITY.json').write_text(json.dumps(proof, indent=2))
    print(proof)


if __name__ == '__main__':
    main()
