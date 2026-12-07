# What a fresh clone does not carry

Historical checkpoint archives and the ck848 parity reference. Provenance of
every canonical and historical package: `checkpoints/PROVENANCE.md`.

Everything needed to **train and evaluate from scratch** is tracked, and so are
the two canonical policy packages — `checkpoints/dynamic_k_nn_best/` and
`checkpoints/full_pointer_nn_best_260830/`, ~25 MB together — which a fresh
clone can load directly. What a clone does not get is the *historical*
checkpoint archives, which were never committed and are handed over out of band:

| artifact | why it is missing | what breaks without it |
|---|---|---|
| the historical `checkpoints/` packages — π_E, π_R, A it40 and `legacy_distance_pointer_260818/` (~69 MB) | never committed; handed over out of band, not a `.gitignore` rule | nothing in training; you cannot re-measure those policies, and `tools/check_ck848_parity.py` cannot run |
| `test_results/**` | gitignored run artifacts | nothing — this is where your own runs land |

## The ck848 parity reference

`tools/check_ck848_parity.py` diffs a resolved `dknn` config against the
archived `params.json` of the ck848 run. That file is ~2.6 KB but lives inside
the `legacy_distance_pointer_260818/` package, which is not in the repo, so on
a fresh clone the gate exits with `FileNotFoundError`. Restore it by unpacking
the handed-over ck848 directory at the path `PROVENANCE.md` records:

```
checkpoints/legacy_distance_pointer_260818/
  PPO_neighbor_selection_flocking_env_8d07b_00000_0_2026-08-18_06-10-46/
    params.json          <- the only file the parity gate needs
    params.pkl
    checkpoint_0008{48,56}/ checkpoint_0009{52,60,68,77}/   <- for re-measuring
```

`params.json` alone is enough for the gate; the checkpoint directories are only
needed to re-run `eval/` against the policy of record. If you keep the archive
elsewhere, point at it instead of moving it:

```bash
python train_unified.py --profile dknn --dry-run > /tmp/cfg.json
python tools/check_ck848_parity.py --config /tmp/cfg.json --ref <path>/params.json
```
