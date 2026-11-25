"""Package native 0.1 s replays without changing the frozen case selection.

TRJ1: 16-byte little-endian header (magic, frames, agents, milliseconds), then
time-delta int32 positions (mm), time-delta int32 headings (1e-5 radians),
uint32 outgoing-neighbor masks, float64 phi, float64 spatial band, uint8
components, and three uint8 condition flags. Each case is independently gzipped
so the standalone HTML only needs to decode the selected episode.
"""
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'artifacts/heuristic_study_20261103'
OUT = ROOT / 'nonfc_trajectory_cases_20261112'
SERIES_FIELDS = {'steps', 'positions', 'headings', 'neighbors', 'phi', 'components', 'band', 'conditions'}


def sha(content):
    return hashlib.sha256(content).hexdigest()


def quantized_deltas(values, decimals):
    values = np.rint(np.round(values, decimals) * 10**decimals).astype(np.int64)
    delta = np.diff(values, axis=0, prepend=np.zeros_like(values[:1]))
    assert np.abs(delta).max() < 2**31 and np.abs(values).max() < 2**31
    return delta.astype('<i4').tobytes()


def main():
    source = (OUT / 'viewer_data.json').read_bytes()
    proof = json.loads((OUT / 'RESULTS_INTEGRITY.json').read_text())
    assert proof['all_checks_passed'] and sha(source) == proof['viewer_sha256']
    data = json.loads(source)
    folder = OUT / 'dense_series'
    folder.mkdir(exist_ok=True)
    total = 0
    for i, case in enumerate(data['cases'], 1):
        raw_bytes = (ROOT / case['raw_path']).read_bytes()
        assert sha(raw_bytes) == case['raw_sha256']
        with np.load(ROOT / case['raw_path'], allow_pickle=False) as raw:
            states = raw['agent_states']
            frames, agents = states.shape[:2]
            assert (frames, agents) == (6001, 20)
            actions = raw['binary_actions'].copy()
            assert actions.shape == (6000, agents, agents)
            actions[:, np.arange(agents), np.arange(agents)] = 0
            masks = np.zeros((frames, agents), dtype='<u4')
            masks[:-1] = (actions.astype(np.uint32) * (1 << np.arange(agents, dtype=np.uint32))).sum(axis=2)
            ph = pd.Series(raw['phi'])
            sp = pd.Series(raw['s_ent'])
            co = pd.Series(raw['n_comp_r0'])
            band = (sp.rolling(100).max() - sp.rolling(100).min()) / sp.rolling(100).mean()
            flags = np.stack([(ph.rolling(50).min() > .98).values,
                              (co.rolling(100).max() == 1).values, (band < .05).values], axis=1)
            content = b''.join([
                struct.pack('<4sIII', b'TRJ1', frames, agents, 100),
                quantized_deltas(states[..., :2], 3),
                quantized_deltas(states[..., 4], 5), masks.tobytes(),
                np.round(raw['phi'], 6).astype('<f8').tobytes(),
                band.to_numpy(dtype='<f8').tobytes(),
                raw['n_comp_r0'].astype('u1').tobytes(), flags.astype('u1').tobytes(),
            ])
        compressed = gzip.compress(content, compresslevel=6, mtime=0)
        target = folder / f"{case['id']}.bin.gz"
        target.write_bytes(compressed)
        for key in SERIES_FIELDS:
            case.pop(key)
        case.update(series_encoding='TRJ1-gzip', frame_count=frames, n_agents=agents,
                    step_seconds=.1, series_path=str(target.relative_to(OUT)),
                    series_sha256=sha(compressed))
        total += len(compressed)
        if i % 15 == 0:
            print(f'Packaged {i}/{len(data["cases"])} episodes', flush=True)
    data['time_resolution_seconds'] = .1
    manifest = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    (OUT / 'dense_viewer_data.json').write_bytes(manifest)
    result = dict(all_checks_passed=True, source_viewer_sha256=sha(source),
                  manifest_sha256=sha(manifest), cases=len(data['cases']),
                  frames=sum(c['frame_count'] for c in data['cases']),
                  step_seconds=.1, compressed_bytes=total,
                  source_metrics_and_selection_preserved=True,
                  raw_sha256_verified=True, terminal_neighbors_empty=True)
    (OUT / 'DENSE_RESULTS_INTEGRITY.json').write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == '__main__':
    main()
