# Durable background training (Docker)

The detached, auto-resuming training service. Trainer profiles and knobs are
in [`TRAINING_OPS.md`](TRAINING_OPS.md); the one-shot evaluation Docker
runner is in [`EVALUATION.md`](EVALUATION.md).

Build the Python 3.9 / Ray 2.1 / CUDA 11.3 image with `./docker/build.sh`
(host needs Docker, the NVIDIA Container Toolkit, and a compatible driver).
Start a named run in a detached container:

```bash
./docker/run_train.sh start --run-id dknn-n20-seed42
./docker/run_train.sh status | logs | stop
```

The service runs `TRAIN_ENTRY` (default `train_unified.py`) with
`FLOCK_PROFILE` (default `dknn`) and exports `FLOCK_RESUME=1`, so the container's
`restart=unless-stopped` policy and Tune's `AUTO+ERRORED` together resume the
same trial from its latest checkpoint after any unexpected
process/container/host restart. After success the service writes
`.training_complete` and stays idle; a deliberate `stop` is not auto-restarted
(resume with `docker start <container>`). Results land under
`test_results/<run-id>/` on the host. Use a different `CONTAINER_NAME` for
concurrent containers. Example overrides:

```bash
FLOCK_PROFILE=pi_r FLOCK_SEEDS=7 \
CONTAINER_NAME=pir-seed7 \
./docker/run_train.sh start --run-id pir-n20-seed7
```

The profile, seeds and device are selected by `FLOCK_PROFILE` / `FLOCK_SEEDS` /
`FLOCK_GPU`, which `run_train.sh` forwards into the container. Exact-recipe
overrides are forwarded too: `FLOCK_STEPS`, `FLOCK_MINIBATCH`,
`FLOCK_SGD_ITER`, `FLOCK_LR_END`, and `FLOCK_EVAL_INTERVAL` map respectively to
`--steps`, `--minibatch`, `--sgd-iter`, `--lr-end`, and `--eval-interval`;
leaving them unset preserves the selected profile's defaults. `start` echoes
the resolved `profile=… seeds=… gpus=… wandb=…` line, so check it against what
you asked for.

**W&B is off by default here too** (same opt-in policy as `train_unified.py`);
`WANDB_ENABLED=1` turns it on and then a mode-600 key file at
`WANDB_API_KEY_FILE_HOST` is required or `start` refuses.

GPU selection for containers (`GPU_REQUEST`, and why `FLOCK_GPU` is ignored
inside): see *Shared multi-GPU hosts* in
[`TRAINING_OPS.md`](TRAINING_OPS.md).

`TRAIN_ENTRY` can point the service at another trainer script; the retired
env-var-driven `legacy/train_dynamic_knn.py` it used to name was removed in the
2026-12 cleanup. See `docker/train_service.sh`.

## Tests inside the image

```bash
docker run --rm --init --shm-size 4g \
  --workdir /workspace/source \
  --mount type=bind,src="$(pwd)",dst=/workspace/source,readonly \
  uom-neighbor-selection \
  python -m unittest discover -s tests -t . -v
```
