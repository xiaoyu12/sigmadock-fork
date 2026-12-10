#!/bin/bash -l
#
# SigmaDock training job for the CSUSM HPC GPU partition (gpu[001-005]:
# RTX A5500 24GB, 64 cores, ~477 GiB per node; Slurm 21.08).
#
# Each node has 8 GPUs but Slurm hands out at most 7: the cluster's gres.conf
# omits /dev/nvidia7. A --gres=gpu:A5500:8 job gets 7 and its srun step then
# fails with "Invalid generic resource (gres) specification". Default is 4 GPUs
# (2/device, effective batch 40); 7 would not divide the global batch of 8.
#
# Usage:
#   mkdir -p slurm_logs                       # Slurm will NOT create it; job dies silently without it
#   DATA_DIR=/path/to/data sbatch slurm/train.sh
#   # 2 GPUs (4/device -- see conf/training/slurm_a5500.yaml):
#   DATA_DIR=... sbatch --gres=gpu:A5500:2 --ntasks-per-node=2 slurm/train.sh
#   # Continue a run from a previous job:
#   DATA_DIR=... RESUME_CKPT=experiments/sigmadock/<run>/checkpoints/last.ckpt sbatch slurm/train.sh
#   # Extra train.py flags go after the script name:
#   sbatch slurm/train.sh --train_exps pdbbind-refined --val_exps pdbbind-core
#
# Layout: one Slurm task per GPU, launched by srun; Lightning's SLURMEnvironment
# picks up rank/world size from Slurm. --ntasks-per-node MUST equal the GPU count.
#
# Sizing, measured on real PDBbind complexes (2026-12-09, 800 steps, zero OOMs):
# peak GPU memory 5.2 GB of 24 GB at 2/device, and the GPUs sit at 31-39% util --
# CPU-side RDKit conformer generation is the bottleneck, not memory or the GPU.
# Throughput per node saturates with dataloader workers: 7/rank -> 1.10 batches/s,
# 11 -> 1.75, 14 -> 1.82. 15 cores x 4 ranks = 60 of the node's 64 sits at that
# knee. More GPUs per node would not help (same cores feed them), and multi-node
# is not available: train.py reads --num_nodes but never defines it or passes it
# to the Trainer, so the world is always one node.
# Confirmed in production (job 162357, 2026-12-09): 4 consecutive 100-step
# intervals took 256/228/228/252s, i.e. 2.41s per optimizer step (2.07
# micro-batches/s), measured from periodic.ckpt rewrites so validation and
# checkpoint I/O are included, not excluded. The full 336,691 steps is then
# ~9.4 days -- hence the 14-day limit below, which leaves ~4.6 days of slack
# for restarts (the partition allows 30).
# One epoch is 19,158/8/5 = 479 optimizer steps, so max_steps 336,691 is 703
# epochs: comfortably under MAX_EPOCHS=800, which is what makes max_steps the
# binding stop. Raising the dataset size or batch_size changes that arithmetic.
#
# Resilience: a CUDA OOM kills one rank at random steps (docs/TRAINING_NOTES.md).
# srun --kill-on-bad-exit then tears down the other ranks instead of letting them
# deadlock in NCCL, and the loop below resumes from the newest checkpoint this job
# wrote -- the in-job equivalent of scripts/train_resilient.sh.
#
# ------------------------------- SBATCH -------------------------------
#SBATCH --job-name=sigmadock-training
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:A5500:4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=15
#SBATCH --mem=240G
#SBATCH --time=14-00:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -u

# ------------------------------- Configuration -------------------------------
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:?Set DATA_DIR to your data directory (e.g. /path/to/sigmadock/data)}"
CONDA_ENV="${CONDA_ENV:-sigmadock}"
CONFIG="${CONFIG:-conf/training/slurm_a5500.yaml}"
EXPERIMENT="${EXPERIMENT:-sigmadock}"     # must match `experiment:` in CONFIG
RESUME_CKPT="${RESUME_CKPT:-}"            # checkpoint to start from; empty = fresh run
# Stop on steps, not epochs (see scripts/train_resilient.sh): 336,691 matches the
# released checkpoint's schedule; the epoch ceiling is slack so max_steps binds.
MAX_STEPS="${MAX_STEPS:-336691}"
MAX_EPOCHS="${MAX_EPOCHS:-800}"
MAX_RESTARTS="${MAX_RESTARTS:-100}"
MIN_HEALTHY_SECONDS="${MIN_HEALTHY_SECONDS:-600}"  # shorter runs count as fast failures
MAX_FAST_FAILS="${MAX_FAST_FAILS:-3}"

cd "${PROJECT_DIR}" || exit 1

# ------------------------------- Environment -------------------------------
# Non-interactive shells may not have run `conda init`; fall back to miniforge.
if ! command -v conda &>/dev/null && [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniforge3/etc/profile.d/conda.sh"
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}" || { echo "ERROR: failed to activate ${CONDA_ENV}"; exit 1; }

# Compute nodes cannot reach wandb.ai, so logs stay local (--offline_run below).
# Sync afterwards from the login node: wandb sync experiments/<exp>/<run>/wandb_logs/wandb/offline-run-*
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1   # dataloader workers already fill the cores

NGPUS="${SLURM_NTASKS_PER_NODE:-${SLURM_GPUS_ON_NODE:-1}}"
NUM_WORKERS="${NUM_WORKERS:-$(( ${SLURM_CPUS_PER_TASK:-4} - 1 ))}"
[[ "${NUM_WORKERS}" -lt 1 ]] && NUM_WORKERS=1

echo "=== $(date -Is) job ${SLURM_JOB_ID:-local} on $(hostname): ${NGPUS} GPU(s), ${NUM_WORKERS} workers/rank, config ${CONFIG}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Slurm can grant fewer GPUs than requested (see the gres.conf note above);
# srun would then fail with a cryptic gres error, so say what happened.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  GOT=$(tr ',' '\n' <<< "${CUDA_VISIBLE_DEVICES}" | grep -c .)
  if (( GOT != NGPUS )); then
    echo "ERROR: ${NGPUS} tasks per node but Slurm granted ${GOT} GPU(s) (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})."
    echo "       This cluster schedules at most 7 GPUs per node; request <= 7 and keep --ntasks-per-node equal to it."
    exit 1
  fi
fi

# Newest checkpoint written by THIS job (so a fresh run never grabs an old run's).
JOB_START=$(date +%s)
newest_ckpt() {
  local f newest="" newest_t=0 t
  for f in "experiments/${EXPERIMENT}"/*/checkpoints/last.ckpt "experiments/${EXPERIMENT}"/*/checkpoints/periodic*.ckpt; do
    [[ -f "$f" ]] || continue
    t=$(stat -c %Y "$f")
    if (( t >= JOB_START && t > newest_t )); then newest="$f"; newest_t=$t; fi
  done
  echo "$newest"
}

# ------------------------------- Run training -------------------------------
attempt=0; fast_fails=0; ckpt="${RESUME_CKPT}"
while (( attempt <= MAX_RESTARTS )); do
  resume=(); what="fresh start"
  if [[ -n "${ckpt}" ]]; then resume=(--resume_from_checkpoint "${ckpt}"); what="resuming from ${ckpt}"; fi
  echo "=== $(date -Is) attempt ${attempt}: ${what}"

  started=$(date +%s)
  srun --kill-on-bad-exit=1 python scripts/train.py \
    --config "${CONFIG}" \
    --data_dir "${DATA_DIR}" \
    --devices "${NGPUS}" \
    --num_workers "${NUM_WORKERS}" \
    --max_steps "${MAX_STEPS}" --max_epochs "${MAX_EPOCHS}" \
    --offline_run \
    "${resume[@]}" "$@"
  rc=$?
  ran=$(( $(date +%s) - started ))

  if (( rc == 0 )); then
    echo "=== $(date -Is) finished cleanly after ${attempt} restart(s)"; exit 0
  fi
  if (( ran < MIN_HEALTHY_SECONDS )); then
    fast_fails=$(( fast_fails + 1 ))
    if (( fast_fails >= MAX_FAST_FAILS )); then
      echo "=== ${MAX_FAST_FAILS} consecutive failures under ${MIN_HEALTHY_SECONDS}s -- not transient, stopping (rc=${rc})"
      exit 1
    fi
  else
    fast_fails=0
  fi

  latest="$(newest_ckpt)"
  [[ -n "${latest}" ]] && ckpt="${latest}"
  attempt=$(( attempt + 1 ))
  echo "=== $(date -Is) exit rc=${rc} after ${ran}s -> restart ${attempt} in 30s"
  sleep 30
done
echo "=== gave up after ${MAX_RESTARTS} restarts"; exit 1
