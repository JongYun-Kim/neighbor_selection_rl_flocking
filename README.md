# Neighbor-Selection RL for Flocking — Dynamic-k NN × Binary Edge Selection

RL for **which neighbors to listen to** in a flocking swarm. The policy never
outputs motion commands: it selects a neighbor subgraph, and the low-level
ACS/Vicsek controller inside the simulator (`NeighborSelectionFlockingEnv`)
turns that subgraph into velocity updates. Two policy families share the
simulator and one Transformer/pointer core:

- **`dynamic_knn` — cutoff-pointer Dynamic-k NN (main line)**: each ego agent
  points at one active *cutoff* agent; that agent and every active agent no
  farther away become directed neighbors, so `k` varies with the observation
  (`action_type="dynamic_k_nn"`). Pointing at the ego itself means `k=0`.
- **`policy` — binary edge selection**: PPO outputs a binary adjacency matrix
  per step (`action_type="binary_vector"`).

The reference points are the nearest-k heuristics in `baselines.py`, with
**ACS FC** (fully connected, `k = N−1`) as the upper end of that sweep.

## Setup

Pinned stack — do not upgrade any of these without a coordinated bump:

| package | pin | note |
|---|---|---|
| Python | 3.9 | |
| `torch` | 1.12.1+cu113 | |
| `ray` | 2.1.0 | RLlib; the old `tune.run` API |
| `gym` | 0.23.1 | **not** Gymnasium; `env.seed()` before `reset()` |
| `pydantic` | 1.10.13 | v1 API (`@validator`, `.dict()`) |
| `numpy` | 1.23.4 | |
| `pandas` | 2.2.2 | |
| `scipy` | 1.13.1 | |
| `wandb` | 0.22.3 | opt-in via `WANDB_ENABLED` |

- pip: `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu113`
- or Docker: see `docker/` (same pins baked in; mounts the repo at `/workspace`)

Repo-root resolution goes through `utils.paths` (`FLOCK_ROOT` overrides), so
the trainer, `eval/` and `tools/` run from any clone path.

## Use

Train (`train_unified.py` — one trainer, three profiles):

```bash
python train_unified.py                    # dknn (default): the original ck848 recipe, 8M steps
python train_unified.py --profile pi_r     # binary edge selection, the confirmed π_R recipe
python train_unified.py --profile dknn_c2  # experimental: Dynamic-k under the C2 training regime
python train_unified.py --smoke            # 2-iteration CPU smoke test
```

Evaluate — the criterion of record is the `eval/` package, run from the repo
root. Without `--ckpt` it evaluates the canonical Dynamic-k checkpoint:

```bash
python -m eval.eval_c2 --seeds 1500-1999 --workers 24
```

The full workflow (checkpoint funnel, population/sensitivity suites,
validation, analysis) uses the unified CLI
(`python -m eval checkpoints|c2|population|sensitivity|validate|radii|heatmaps|control-effort`)
— see [`docs/EVALUATION.md`](docs/EVALUATION.md).

Tests:

```bash
python -m unittest discover -s tests -t . -v
```

GPU selection, seeds, resume, the durable Docker training service, W&B, and
what a fresh clone does not carry: start at the [`docs/` index](docs/README.md)
(`TRAINING_OPS.md`, `DOCKER_TRAINING.md`, `CHECKPOINT_ARCHIVES.md`).

## Results (paper, C2-for-eval)

Official numbers are judged under **C2-for-eval** (spec:
[`docs/C2_FOR_EVAL.md`](docs/C2_FOR_EVAL.md)); the data of record live in
`test_results/evaluation/c2eval-r1/` (see its `INDEX.md`). V1-era numbers in
older documents are not comparable — never mix the two criteria in one table.

The paper proposes two learned selectors, both tracked in `checkpoints/`:
**Dynamic-k NN** (`dynamic_k_nn_best/checkpoint_000592`) and **binary edge
selection** (`full_pointer_nn_best_260830/checkpoint_000100`). On the
confirmation lane (500 fresh seeds, N=20, L=250, deterministic actions), both
converge in all 500 episodes; Dynamic-k NN is the better of the two and beats
the tuned nearest-k=12 baseline (31 failures) and ACS FC on convergence time,
control cost and tail risk.

## Notes

Things the code alone does not tell you:

- **`checkpoints/full_pointer_nn_best_260830` is misnamed**: its `params.json`
  records `action_type: binary_vector`, and no trainer profile reproduces the
  run. `checkpoints/PROVENANCE.md` is the source of truth for both canonical
  packages.
- **`callbacks.py` and `grad_logging_ppo.py` are pinned to the repo root**:
  RLlib 2.1 pickles the custom policy class by module path into every
  checkpoint, so moving them breaks existing checkpoint loads.
- **Historical checkpoint archives are not in the repo** (π_E, π_R, A it40,
  ck848): handed over out of band. `tools/check_ck848_parity.py` needs the
  archived ck848 `params.json` — paths in
  [`docs/CHECKPOINT_ARCHIVES.md`](docs/CHECKPOINT_ARCHIVES.md).
- **The pre-cleanup research record was removed from the tip** in the 2026-12
  cleanup (`studies/`, `docs/DECISION_LOG.md`, legacy trainers); recover any
  of it with `git checkout pre-cleanup-20261206 -- <path>`.
