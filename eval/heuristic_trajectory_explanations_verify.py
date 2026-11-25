"""Independent geometry, ranking, MTI state/transition and codec verification."""
import gzip
import json
import numpy as np
from eval.heuristic_trajectory_explanations import ROOT, OUT, decode_field, sha


def main():
    source = (OUT / 'explanation_manifest.json').read_bytes()
    manifest = json.loads(source)
    dense_bytes = (OUT / 'dense_viewer_data.json').read_bytes()
    assert manifest['source_dense_manifest_sha256'] == sha(dense_bytes)
    cases = {c['id']: c for c in json.loads(dense_bytes)['cases']}
    records = 0
    for item in manifest['cases'].values():
        compressed = (OUT / item['path']).read_bytes()
        assert sha(compressed) == item['sha256']
        content = gzip.decompress(compressed)
        assert len(content) == item['uncompressed_bytes']
        fields = {}
        for field in item['fields']:
            array = decode_field(content, field)
            assert sha(array.tobytes()) == field['decoded_sha256']
            fields[field['name']] = array
        case = cases[item['id']]
        with np.load(ROOT / case['raw_path'], allow_pickle=False) as raw:
            states = raw['agent_states']
            if 'positions' in fields:
                np.testing.assert_array_equal(fields['positions'], states[..., :2])
                np.testing.assert_array_equal(fields['headings'], states[..., 4])
            action = raw['binary_actions'].copy()
            action[:, np.arange(20), np.arange(20)] = 0
            if 'nearest_rank' in fields:
                rank = fields.get('farthest_rank', fields['nearest_rank'])
                k = case['parameters'].get('k', case['parameters'].get('beta'))
                np.testing.assert_array_equal(action, rank[:-1] <= k)
                assert (rank[-1] == 255).all()
                assert (rank[:, np.arange(20), np.arange(20)] == 255).all()
            if item['policy'] == 'mti':
                before, after = fields['mti_mode_before'], fields['mti_mode_after']
                value, pairs = fields['mti_switch_value_rad'], fields['mti_sampled_pair']
                assert (before[-1] == 255).all() and (after[-1] == 255).all()
                assert np.isnan(value[-1]).all() and (pairs[-1] == -1).all()
                assert (before[0] == 0).all()
                np.testing.assert_array_equal(after[:-2], before[1:-1])
                heads = states[:-1, :, 4]
                rel = heads[:, None, :] - heads[:, :, None]
                rel = np.arctan2(np.sin(rel), np.cos(rel))
                top, met = before[:-1] == 0, before[:-1] == 1
                count = action.sum(axis=-1)
                pos = states[:-1, :, :2]
                delta = pos[:, None, :, :] - pos[:, :, None, :]
                c, s = np.cos(heads)[..., None], np.sin(heads)[..., None]
                body = np.stack((delta[..., 0]*c + delta[..., 1]*s, -delta[..., 0]*s + delta[..., 1]*c), axis=-1)/125.
                distances = np.linalg.norm(body, axis=-1)
                ranked = distances.copy(); ranked[:, np.arange(20), np.arange(20)] = np.inf
                k = case['parameters']['k']
                top_ids = np.argpartition(ranked, k-1, axis=-1)[..., :k]
                # Preserve the legacy argpartition summation order, including floating roundoff.
                top_rel = np.take_along_axis(rel, top_ids, axis=2)
                mean = np.abs(np.arctan2(np.sin(top_rel).mean(axis=-1), np.cos(top_rel).mean(axis=-1)))
                np.testing.assert_array_equal(value[:-1][top], mean[top])
                np.testing.assert_array_equal(after[:-1][top], (value[:-1][top] <= case['parameters']['threshold_a']).astype('u1'))
                valid_pairs = met & (count >= 2)
                assert (pairs[:-1][~valid_pairs] == -1).all() and (pairs[:-1][valid_pairs] >= 0).all()
                left, right = pairs[:-1, :, 0], pairs[:-1, :, 1]
                assert (left[valid_pairs] != right[valid_pairs]).all()
                a = np.take_along_axis(rel, left[..., None], axis=2)[..., 0]
                b = np.take_along_axis(rel, right[..., None], axis=2)[..., 0]
                gap = np.abs(np.arctan2(np.sin(a-b), np.cos(a-b)))
                np.testing.assert_array_equal(gap[valid_pairs], value[:-1][valid_pairs])
                for ids in (left, right):
                    selected = np.take_along_axis(action, ids[..., None], axis=2)[..., 0]
                    assert selected[valid_pairs].all()
                np.testing.assert_array_equal(after[:-1][valid_pairs], (value[:-1][valid_pairs] <= case['parameters']['threshold_b']).astype('u1'))
                assert (after[:-1][met & ~valid_pairs] == 1).all()
                metric = distances <= case['parameters']['radius_m']/125.
                metric[:, np.arange(20), np.arange(20)] = 0
                np.testing.assert_array_equal(action[met], metric[met])
                assert (count[top] == case['parameters']['k']).all()
            elif item['policy'] == 'motion_salience':
                p = case['parameters']; before = fields['motion_focus_before'][:-1].astype(bool)
                after = fields['motion_focus_after'][:-1].astype(bool)
                old_target, new_target = fields['motion_target_before'][:-1], fields['motion_target_after'][:-1]
                assert not before[0].any()
                np.testing.assert_array_equal(before[1:], after[:-1])
                relative = states[:-1, None, :, :2] - states[:-1, :, None, :2]
                distance = np.linalg.norm(relative, axis=-1)
                direction = relative/np.maximum(distance[..., None], 1e-12)
                lag = round(p['time_interval']/.1); salience = np.zeros_like(distance)
                salience[lag:] = np.arccos(np.clip((direction[lag:]*direction[:-lag]).sum(axis=-1), -1, 1))/p['time_interval']*p['scaling_factor']
                salience[lag:][(distance[lag:] <= 1e-12) | (np.linalg.norm(direction[:-lag], axis=-1) <= 1e-12)] = 0
                rank = distance.copy(); rank[:, np.arange(20), np.arange(20)] = np.inf
                nearest = np.argsort(rank, axis=-1, kind='stable')[..., :p['k_neighbors']]
                candidates = np.take_along_axis(salience, nearest, axis=2)
                target = np.take_along_axis(nearest, candidates.argmax(axis=2)[..., None], axis=2)[..., 0]
                value = np.take_along_axis(salience, target[..., None], axis=2)[..., 0]
                velocity = 15*np.stack((np.cos(states[:-1, :, 4]), np.sin(states[:-1, :, 4])), axis=-1)
                target_velocity = velocity[np.arange(6000)[:, None], old_target]
                dv = np.linalg.norm(velocity-target_velocity, axis=-1)
                if 'motion_max_salience' in fields:
                    np.testing.assert_array_equal(fields['motion_max_salience'][:-1], value)
                    np.testing.assert_array_equal(fields['motion_candidate_target'][:-1], target)
                    np.testing.assert_array_equal(fields['motion_velocity_difference'][:-1], np.where(before, dv, np.nan))
                    assert np.isnan(fields['motion_max_salience'][-1]).all()
                    assert np.isnan(fields['motion_velocity_difference'][-1]).all()
                    assert (fields['motion_candidate_target'][-1] == -1).all()
                leave = before & (dv < p['velocity_diff_threshold'])
                enter = ~before & (value > p['motion_salience_threshold'])
                np.testing.assert_array_equal(after, (before | enter) & ~leave)
                expected_target = np.where(after, np.where(enter, target, old_target), -1)
                np.testing.assert_array_equal(new_target, expected_target)
                expected_action = np.zeros_like(action)
                np.put_along_axis(expected_action, nearest, np.broadcast_to((~after)[..., None], nearest.shape), axis=2)
                t, i = np.where(after); expected_action[t, i, new_target[t, i]] = 1
                np.testing.assert_array_equal(action, expected_action)
                if p['scaling_factor']*np.pi/p['time_interval'] <= p['motion_salience_threshold']:
                    assert not before.any() and not after.any()
        records += 6000*20
    proof = dict(all_checks_passed=True, manifest_sha256=sha(source), cases=len(manifest['cases']),
                 ego_decisions_checked=records, exact_geometry_and_binary_codec_verified=True,
                 ranked_actions_verified=True, mti_modes_masks_sampled_pairs_and_switches_verified=True,
                 motion_focus_transitions_and_selected_targets_verified=True)
    (OUT / 'EXPLANATION_DISPLAY_VERIFICATION.json').write_text(json.dumps(proof, indent=2))
    print(proof)


if __name__ == '__main__':
    main()
