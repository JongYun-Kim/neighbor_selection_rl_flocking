# C2-for-eval: the convergence criterion evaluation reports

Adopted 2026-10-27. Code id `c2_eval_w100_start`; spec `C2_EVAL_W100` and
`judge_episode_c2_eval` in `eval/protocol.py`. Evaluation only: training and
the labels written at collection time keep `main_c2_v1` (see Scope).
The data regenerated under it are indexed in
`test_results/evaluation/c2eval-r1/INDEX.md`.

## Definition (Methods level)

Each episode runs a fixed horizon of 6000 control steps (dt = 0.1 s, 600 s) and
is judged offline on its recorded series; the criterion never ends or alters an
episode. State index t = 0 is the initial state and t = 1..6000 are post-step
states; control step k = 0..5999 produces state k+1. Per state:

- φ(t): polarization;
- c(t): number of connected components of the proximity graph (edge iff
  pair distance < r0 = 60 m);
- s(t): position (spatial) entropy.

With φ* = 0.98, alignment window W_A = 50 samples (5 s), stability window
W = 100 samples (10 s) and band ε = 0.05, all comparisons strict:

- (A) alignment: min of φ over the last W_A samples (t−W_A < τ ≤ t) > φ*;
- (B) cohesion: c(τ) = 1 for every τ in the last W samples;
- (C) spatial stability: (max s − min s) / mean s over the last W samples < ε.

The detection index t_d is the first t at which (A), (B) and (C) hold. The
episode succeeds iff t_d exists within the horizon. The **convergence time** is

  t_c = max(t_d − W + 1, t_φ),

where t_φ is the start of the run of φ > φ* that contains t_d. Every
condition holds from t_c through t_d: φ > φ* at every sample, the graph is
connected at every sample, and s stays inside the 5% band. The qualifying
interval [t_c, t_d] spans between W_A and W samples. t_c = t_d − W + 1 when
alignment preceded the window (`stamp_bound = "window"`), t_c = t_φ when it
began inside the window (`stamp_bound = "phi"`).

Quantities reported for a successful episode (N agents, speed v = 15 m/s,
controls u_i(k)):

| quantity | definition |
|---|---|
| time to convergence | t_c · dt |
| J | −Σ_{t=1..t_c} r(t) (evaluation reward is the unshaped control cost) |
| turning cost `env_l1_cost_to_c2` | v · dt · Σ_{k<t_c} (1/N) Σ_i abs(u_i(k)) |
| control energy `l2_energy_to_c2` | dt · Σ_{k<t_c} (1/N) Σ_i u_i(k)² |
| maintenance rate (auxiliary) | mean over k in [t_c, 6000) of (1/N) Σ_i u_i(k)², and of abs(u) |

Windows anchored at convergence (pre/post 100 samples, the event-aligned
−200..+300 window, post-convergence minimum pair distance) start from t_c.
The part before t = 0 is NaN-padded and aggregated with nan-aware statistics.
Failure handling is unchanged from `main_c2_v1`: success-gated statistics,
undefined J, and the existing `*_or_horizon` variants.

`main_c2_v1`, for comparison: W = 300 and the convergence time is t_d (the
window end). Every reported time and cost therefore includes at least 299
samples (30 s) of verification wait.

## Scope

- Changed: post-hoc evaluation outputs. `eval.rmetrics`, `python -m eval
  control-effort`, `sensitivity effort` / `effort-compare` and the new `python
  -m eval rejudge` (summaries of the confirm/knnref, population and sensitivity
  lanes) take `--criterion` and default to C2-for-eval.
- Unchanged (`main_c2_v1`): env C2 termination and shaping reward, the
  in-training evaluation regime, `C2Callbacks` metrics, checkpoint ranking and
  selection (the official checkpoints are unchanged), and every collection-time
  script and the verdict it writes (npz, `summaries/`).

## Choices and reasons

1. **Window-start stamp, W = 10 s.** The user decided this on 2026-10-27,
   after offline basic-environment results for 5–30 s windows
   (`_sessions/posthoc_fcswitch_c2window/`). The end stamp mixes verification
   wait into arrival time and cost. Training keeps 30 s because it rewards
   sustained flocking.
2. **Only the stability window changes.** It governs both (B) and (C), as in
   V1. W_A = 5 s and ε = 5% are unchanged, per the user's specification.
3. **t_φ bound.** When alignment began inside the window, the onset is where
   alignment began, so that every condition holds from t_c. This is the rule
   of the 2026-10-27 analysis the user reviewed. The repo judge reproduces its
   W = 100 results exactly (success, t_d, t_c, bound, J on 14,750 stored
   episodes).
4. **Offline re-judgment, not re-simulation.** The horizon is fixed and the
   criterion never feeds back into a trajectory, so offline re-judgment is
   exact.
5. **Collection labels stay V1.** Collection code is frozen. Every re-judgment
   first reproduces the stored V1 verdict, which keeps the integrity check
   fatal, and only then applies C2-for-eval.
6. **Old and new outputs cannot be confused.**
   - Column names are kept, so `t_fire` holds t_c in C2-for-eval outputs.
   - Those outputs add `criterion_id`, `t_detect` and `stamp_bound`, and
     their manifests carry a `criterion` block.
   - They are written to separate directories. Consumers refuse mixed
     criteria. V1 outputs are untouched and still reproducible with
     `--criterion main_c2_v1`.
7. **Full NN official version: no FC switch** (deterministic and stochastic;
   confirmed by the user 2026-10-27).
   - In the basic environment with the 10 s window, deterministic Full NN costs
     less than FC.
   - Stochastic Full NN costs more. A C2-triggered switch acts only after
     detection (t_d ≥ t_c), so it cannot change time or cost to convergence.
8. **Sensitivity lane: no L2.** Its npz store only the per-step mean
   abs(u), so L2 and the u² maintenance rate are unavailable there; L1 is
   reported as before. Re-simulation (about 6.6 h) was declined and is listed
   as missing in the data index.
9. **Success set.** C2-for-eval success is not a superset of V1 success in
   principle. On the stored r1 episodes it gained 41 successes and lost none.
