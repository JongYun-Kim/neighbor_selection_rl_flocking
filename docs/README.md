# docs/ index

One line per document, grouped by purpose; the repo map is at the bottom.
Operational content here was moved out of the top-level README in 2026-12.

## Evaluation

- [`EVALUATION.md`](EVALUATION.md) — the evaluation workflow of record:
  `main_c2_v1` contract, checkpoint funnel, population/sensitivity suites,
  validation, analysis CLIs, one-shot Docker runner.
- [`C2_FOR_EVAL.md`](C2_FOR_EVAL.md) — spec of the C2-for-eval criterion
  (`c2_eval_w100_start`) that all official paper numbers are judged under;
  data index in `test_results/evaluation/c2eval-r1/INDEX.md`.
- [`EVAL_CLI_LEGACY.md`](EVAL_CLI_LEGACY.md) — the older per-module evaluation
  CLIs (`eval.eval_c2`, `eval.run_knn_refs`, `eval.pair_judge`, …), kept for
  reproduction of the round-1 lanes.

## Training & operations

- [`TRAINING_OPS.md`](TRAINING_OPS.md) — `train_unified.py` profiles and
  knobs, GPU selection on shared hosts, seeds, resume, W&B logging.
- [`DOCKER_TRAINING.md`](DOCKER_TRAINING.md) — the durable detached training
  service (`docker/run_train.sh`) and running tests inside the image.
- [`CHECKPOINT_ARCHIVES.md`](CHECKPOINT_ARCHIVES.md) — what a fresh clone does
  not carry: historical checkpoint archives and the ck848 parity reference.

## Baselines & heuristics

- [`BASELINES_README.md`](BASELINES_README.md) — catalog of the heuristic
  baselines.
- [`FOR_HEURISTIC_DEVELOPERS.md`](FOR_HEURISTIC_DEVELOPERS.md) — how to add a
  heuristic baseline (then run `python -m unittest -v tests.test_baselines`).
- [`HEURISTIC_COMPARISON_LOCAL.md`](HEURISTIC_COMPARISON_LOCAL.md) — the local
  heuristic neighbour-selection comparison.
- [`heuristic-guide.html`](heuristic-guide.html) — rendered heuristic guide
  (HTML).

## Repo map

| path | what |
|---|---|
| `envs/env.py` | the entire simulator (`NeighborSelectionFlockingEnv`); serves both action encodings via `action_type` |
| `models/` | the two live policy models — `ppo.py` (ego-centric core, binary edge-selection head) and `ppo_dynamic_k_nn.py` (Dynamic-k cutoff-pointer subclass) |
| `dynamic_k_nn.py` | identifiers for the Dynamic-k method (action type/encoding, model id, experiment names) |
| `train_unified.py` | **the trainer** — all three profiles ([`TRAINING_OPS.md`](TRAINING_OPS.md)) |
| `eval/` | **criterion-of-record and analysis harness** — the unified `python -m eval` CLI covers checkpoint selection, staged C2, population recording, validation, and radius/heatmap/control-effort analysis; the older per-module CLIs remain available for reproduction |
| `tools/check_ck848_parity.py` | config-equivalence gate: the `dknn` profile vs the archived ck848 `params.json` |
| `baselines.py`, `baselines_extra.py` | heuristic baselines + `create_baseline` factory; the nine dormant classes live in `baselines_extra.py` |
| `callbacks.py`, `grad_logging_ppo.py` | shared RLlib callbacks / PPO subclass — pinned at the repo root: RLlib 2.1 pickles the custom policy class by module path into every checkpoint, so moving them would break existing loads |
| `tests/` | all regression suites (baselines, Dynamic-k, canonical evaluation workflow, heuristic comparison) — keep them green |
| `checkpoints/` | canonical policy copies (binaries untracked; `PROVENANCE.md`) |
| `docs/` | this directory — see the index above |
