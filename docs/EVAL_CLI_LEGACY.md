# Legacy per-module evaluation CLIs

The older per-module commands, kept for reproduction of the round-1 lanes.
New workflows should use the unified CLI (`python -m eval …`) documented in
[`EVALUATION.md`](EVALUATION.md); the criterion all official numbers are
judged under is [`C2_FOR_EVAL.md`](C2_FOR_EVAL.md).

Run them **from the repo root**, as modules:

```bash
# canonical training-curve-best checkpoint on the confirmation lane
python -m eval.eval_c2 \
    --seeds 1500-1999 --workers 24
# override the checkpoint and label when evaluating another model
python -m eval.eval_c2 --ckpt <checkpoint dir> --label <label> \
    --seeds 1500-1999 --workers 24
# screen a whole run by its in-training eval metrics first
python -m eval.eval_c2 --rank-runs test_results/<run>/
# fixed-k references
python -m eval.run_knn_refs --k 12,19 --L 250 --seeds 1500-1999 --workers 15
# arm-pair matrix: Wilson CI, exact McNemar, CVaR10, co-success paired dJ
python -m eval.pair_judge --seeds 1500-1999 \
    --arm pol=lp848 --arm k12=knnref:12,250,20
# post-hoc L1/peak/saturation effort of a sensitivity bundle (L2 is not stored)
python -m eval.analysis.sensitivity_effort compute --run <bundle>/sensitivity
```

These legacy commands write to the gitignored `test_results/{eval,knnref}/`;
`--outdir` / `--base` point them at another directory (e.g. a study's archived
lane). The unified CLI instead defaults to versioned bundles under
`test_results/evaluation/<run-id>/`. Method dispatch is automatic: the
checkpoint's `params.json` decides between the pointer and binary policies,
and both the pre- and post-rename Dynamic-k identifiers are accepted. When
`--ckpt`/`--checkpoint` is omitted, maintained evaluation commands use
`checkpoints/dynamic_k_nn_best/checkpoint_000592`; an explicit option always
overrides the default.

`eval/` was promoted from the acs-confirm study and reproduces that lane
exactly (verified seed-by-seed at promotion time); the study copies were
removed in the 2026-12 cleanup (tag `pre-cleanup-20261206`).
