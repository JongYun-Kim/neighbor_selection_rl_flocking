"""Check every 0.1 s display record against immutable original simulation data."""
import gzip
import hashlib
import json
import struct

import numpy as np
import pandas as pd

from eval.heuristic_dense_trajectories import ROOT, OUT, SERIES_FIELDS


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    old = json.loads((OUT / 'viewer_data.json').read_text())
    manifest = (OUT / 'dense_viewer_data.json').read_bytes()
    data = json.loads(manifest)
    assert data['views'] == old['views'] and data['coverage'] == old['coverage'] and data['scope'] == old['scope']
    results = {}
    subsecond_changes = 0
    assert len(data['cases']) == len(old['cases'])
    for case, previous in zip(data['cases'], old['cases']):
        assert {k: case[k] for k in previous if k not in SERIES_FIELDS} == {k: v for k, v in previous.items() if k not in SERIES_FIELDS}
        compressed = (OUT / case['series_path']).read_bytes()
        assert sha(compressed) == case['series_sha256']
        packed = gzip.decompress(compressed)
        magic, frames, agents, millis = struct.unpack('<4sIII', packed[:16])
        assert (magic, frames, agents, millis) == (b'TRJ1', 6001, 20, 100)
        offset = 16

        def take(dtype, shape):
            nonlocal offset
            count = int(np.prod(shape))
            a = np.frombuffer(packed, dtype=dtype, count=count, offset=offset).reshape(shape)
            offset += count * np.dtype(dtype).itemsize
            return a

        arrays = dict(
            positions=np.cumsum(take('<i4', (frames, agents, 2)), axis=0, dtype=np.int64) / 1000,
            headings=np.cumsum(take('<i4', (frames, agents)), axis=0, dtype=np.int64) / 100000,
            neighbors=take('<u4', (frames, agents)), phi=take('<f8', (frames,)),
            band=take('<f8', (frames,)), components=take('u1', (frames,)),
            conditions=take('u1', (frames, 3)),
        )
        assert offset == len(packed)
        assert sha((ROOT / case['raw_path']).read_bytes()) == case['raw_sha256']
        with np.load(ROOT / case['raw_path'], allow_pickle=False) as raw:
            np.testing.assert_array_equal(arrays['positions'], np.round(raw['agent_states'][..., :2], 3))
            np.testing.assert_array_equal(arrays['headings'], np.round(raw['agent_states'][..., 4], 5))
            actions = raw['binary_actions'].copy()
            actions[:, np.arange(agents), np.arange(agents)] = 0
            expected = (actions.astype(np.uint32) * (1 << np.arange(agents, dtype=np.uint32))).sum(axis=2)
            np.testing.assert_array_equal(arrays['neighbors'][:-1], expected)
            assert not arrays['neighbors'][-1].any()
            np.testing.assert_array_equal(arrays['phi'], np.round(raw['phi'], 6))
            np.testing.assert_array_equal(arrays['components'], raw['n_comp_r0'])
            ph = pd.Series(raw['phi']); sp = pd.Series(raw['s_ent']); co = pd.Series(raw['n_comp_r0'])
            band = (sp.rolling(100).max() - sp.rolling(100).min()) / sp.rolling(100).mean()
            np.testing.assert_array_equal(arrays['band'], band.values)
            np.testing.assert_array_equal(arrays['conditions'], np.stack([
                (ph.rolling(50).min() > .98).values, (co.rolling(100).max() == 1).values, (band < .05).values], axis=1))
        for key, values in arrays.items():
            coarse = np.array(previous[key], dtype=float)
            np.testing.assert_array_equal(values[previous['steps']], coarse)
        # Changes that the former integer-second sampling could not show.
        subsecond_changes += int(np.any(np.diff(arrays['neighbors'].astype(np.int64), axis=0) != 0, axis=1)[np.arange(1, frames) % 10 != 0].sum())
        hashes = {}
        for key, values in arrays.items():
            if key == 'band': values = np.nan_to_num(values, nan=-1.)
            hashes[key] = sha(values.tobytes(order='C'))
        results[case['id']] = hashes
    proof = dict(all_checks_passed=True, manifest_sha256=sha(manifest), cases=len(results),
                 frames=len(results)*6001, step_seconds=.1,
                 frozen_selection_and_metrics_unchanged=True,
                 raw_positions_headings_neighbors_and_conditions_verified=True,
                 prior_display_frames_unchanged=True, subsecond_neighbor_change_frames=subsecond_changes,
                 decoded_array_sha256=results)
    (OUT / 'DENSE_DISPLAY_VERIFICATION.json').write_text(json.dumps(proof, indent=2))
    print({k: v for k, v in proof.items() if k != 'decoded_array_sha256'})


if __name__ == '__main__':
    main()
