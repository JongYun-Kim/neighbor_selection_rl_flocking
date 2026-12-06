"""Criterion-of-record evaluation harness (C2 protocol).

Run every tool as a module from the repo root, so that this package — not the
builtin ``eval()`` name, which lives in a different namespace and never
collides — is what ``eval.`` resolves to:

    python -m eval.eval_c2      [--ckpt <ckpt>] [--label <label>] [--seeds A-B]
    python -m eval.run_knn_refs --k 12 --L 250 [--seeds A-B]
    python -m eval.pair_judge   --arm pol=<label> --arm k12=knnref:12,250,20
    python -m eval sensitivity run --config eval/sensitivity/configs/oat.yaml

The C2 protocol these tools implement: fixed-horizon rollouts capped at 6000
steps, deterministic (argmax) actions, L = 250 unless --bound says otherwise,
convergence judged offline (phi > 0.98 held over 50 steps, one r0-component
over 300 steps, spatial-entropy band < 5%), J = accumulated control cost up to
the firing step.  That is main C2 (``main_c2_v1``), the criterion episodes are
collected, labelled and validated under; post-hoc analyses report C2-for-eval
(``c2_eval_w100_start``: the same conditions over a 100-step stability window,
convergence time stamped at the start of the qualifying window) by default and
take ``--criterion main_c2_v1`` to reproduce the recorded outputs.

The studies/*/src copies this package was promoted from were removed in the
2026-12 cleanup (tag pre-cleanup-20261206); this package is the version to run.

Checkpoint-based commands default to
``checkpoints/dynamic_k_nn_best/checkpoint_000592``. An explicit
``--checkpoint``/``--ckpt`` still overrides that selection.
"""
