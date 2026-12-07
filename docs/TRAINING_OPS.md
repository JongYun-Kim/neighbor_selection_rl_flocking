# Training operations — `train_unified.py`

The trainer's profiles and knobs, GPU selection on shared hosts, seeds,
resume, and W&B. The detached Docker training service is in
[`DOCKER_TRAINING.md`](DOCKER_TRAINING.md); the archives a fresh clone lacks
are in [`CHECKPOINT_ARCHIVES.md`](CHECKPOINT_ARCHIVES.md).

## Profiles

One trainer, three profiles:

| `--profile` | what | budget |
|---|---|---|
| **`dknn`** (default) | Dynamic-k NN under the **original ck848 recipe**: fixed 1000-step episodes, legacy shaped reward, minibatch 256, 10 SGD iters, lr 2e-5 → 1e-7 anchored at 8M | 8M steps |
| `pi_r` | binary edge selection, the confirmed π_R recipe verbatim (aux 0.3/0.05, bernoulli head, batch 16000) under the C2 training regime | 120 iters ≈ 1.92M |
| `dknn_c2` | **experimental, not the canonical line** — Dynamic-k under the C2 training regime (c2_shaping reward, C2 early termination, cap 2000, L-mix {125,250,500}); D2 probe axes exposed as flags | 2M steps |

```bash
python train_unified.py                                  # dknn, 8M steps
python train_unified.py --profile pi_r --gpu 1
python train_unified.py --profile dknn --seeds 42,1042 --gpu 1,3
python train_unified.py --profile dknn --smoke           # 2-iteration CPU smoke
python train_unified.py --profile dknn --dry-run         # resolved config, no run
python train_unified.py --profile dknn --dry-run | python tools/check_ck848_parity.py
```

## Knobs and behaviours

- **ck848 parity.** `--dry-run` prints the resolved RLlib config as JSON;
  `tools/check_ck848_parity.py` diffs it against the archived `params.json` and
  fails on anything not on its whitelist. Run it after touching a profile. It
  needs the ck848 `params.json`, which a clone does not carry — see
  [`CHECKPOINT_ARCHIVES.md`](CHECKPOINT_ARCHIVES.md).
- **Seeds.** `--seeds a,b,c` makes one Tune trial per seed; the RLlib `seed` of
  each trial follows its `env_config.seed_id`, and worker envs derive
  `seed + 10007*worker_index + 101*vector_index`.
- **In-training evaluation.** Every profile evaluates under the **same C2
  protocol** it will be judged by offline: 8 argmax episodes every 16 iterations
  (`--eval-interval`, `0` = off), c2 termination, L=250, cap 6000
  (`--eval-cap`), on dedicated workers running parallel to training. It is a
  monitoring signal — checkpoint selection is decided offline by `eval/`.
  `--cap` applies to the training env only. With evaluation disabled,
  `progress.csv` has no C2 columns for `python -m eval checkpoints` to rank;
  direct `--checkpoint` evaluation remains available.
- **Checkpoints.** Every 8 iterations, all kept, plus one at the end (848 = 8 ×
  106, so a reproduction run lands on the grid ck848 came from). ~11 MB each,
  under gitignored `test_results/`.
- **GPU.** `--gpu` sets `CUDA_VISIBLE_DEVICES`; `--num-gpus` is the RLlib
  learner request (default 1). **On a CPU-only host pass `--num-gpus 0`** —
  otherwise the trial requests a GPU and Tune leaves it PENDING instead of
  failing. `--smoke` forces both off.
- **Resume.** `--resume`, or `FLOCK_RESUME=1`, restores the same Tune trial
  (`AUTO+ERRORED`) after a process failure, container restart or host reboot.

## Shared multi-GPU hosts

- **A pre-set `CUDA_VISIBLE_DEVICES` wins over `--gpu`.** The trainer uses
  `setdefault`, deliberately, so a scheduler's or container's allocation is
  never overridden — but it means `export CUDA_VISIBLE_DEVICES=0` in your shell
  makes `--gpu 2` a silent no-op. Either export nothing and use `--gpu`, or
  export the allocation and drop `--gpu`. `FLOCK_GPU` is the env-var spelling of
  `--gpu` and follows the same precedence.
- **`--gpu` selects visibility, `--num-gpus` requests the learner's share.**
  `--gpu 2` with the default `--num-gpus 1` gives the trial the one GPU it can
  see. On a CPU-only host pass `--num-gpus 0`, or Tune leaves the trial PENDING
  forever instead of failing.
- **One run per GPU is the simple split**: `--gpu 0`, `--gpu 1`, … as separate
  processes. `--seeds a,b` inside one process makes one Tune *trial* per seed
  sharing whatever that process can see, which is not the same thing.
- **Docker:** `GPU_REQUEST` is passed straight to `docker run --gpus` (default
  `all`); use `GPU_REQUEST='"device=2"'` for a single card. The container
  runtime sets `CUDA_VISIBLE_DEVICES` inside, so `FLOCK_GPU` is ignored there by
  the precedence rule above — select the device with `GPU_REQUEST`. Give each
  concurrent container its own `CONTAINER_NAME` and `--run-id`.

## W&B logging (optional)

`train_unified.py` logs to W&B **only when `WANDB_ENABLED` is truthy** (default:
off). When it is on, a non-empty API key file is required or the run fails
immediately. Store the key in a private file the runner mounts read-only (never
in env vars or argv):

```bash
mkdir -p ~/.config/wandb
chmod 700 ~/.config/wandb
${EDITOR:-vi} ~/.config/wandb/api_key
chmod 600 ~/.config/wandb/api_key
```

`WANDB_API_KEY_FILE` selects the path (default `/run/secrets/wandb_api_key`),
`WANDB_PROJECT` the project (default `nb-selection-dynamic-k-nn`) and
`WANDB_RUN_NAME` the run name (default: the Tune experiment name).
