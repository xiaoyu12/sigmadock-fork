#!/bin/bash -l
#
# SigmaDock sampling job for the CSUSM HPC GPU partition (RTX A5500 24GB).
#
# Usage:
#   mkdir -p slurm_logs                       # Slurm will NOT create it; job dies silently without it
#   CKPT_DIR=checkpoints/sample_checkpoint_0.ckpt DATA_DIR=/path/to/data EXPERIMENT=posebusters sbatch slurm/sample.sh
#   # One seed per array task (independent, reproducible draws):
#   ... sbatch --array=0-39%8 slurm/sample.sh
#   # Custom inference (no EXPERIMENT): pass Hydra overrides after the script name, e.g.
#   CKPT_DIR=... sbatch slurm/sample.sh inference.inference_datafront=notebooks/dummy_data/inference_datafront.csv
#
# Required: CKPT_DIR (checkpoint file). Optional: PROJECT_DIR, DATA_DIR, OUTPUT_DIR,
# CONDA_ENV, EXPERIMENT (posebusters, astex, ...), SCORING (vinardo|vina|null).
#
# ------------------------------- SBATCH -------------------------------
#SBATCH --job-name=sigmadock-sampling
#SBATCH --partition=GPU
#SBATCH --nodes=1
#SBATCH --gres=gpu:A5500:1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

set -u

# ------------------------------- Configuration -------------------------------
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
CKPT_DIR="${CKPT_DIR:?Set CKPT_DIR to your model checkpoint path}"
DATA_DIR="${DATA_DIR:-${PROJECT_DIR}/data}"
OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_DIR}/sampling_output}"
CONDA_ENV="${CONDA_ENV:-sigmadock}"
EXPERIMENT="${EXPERIMENT:-}"
SCORING="${SCORING:-vinardo}"
TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

cd "${PROJECT_DIR}" || exit 1

# ------------------------------- Environment -------------------------------
if ! command -v conda &>/dev/null && [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniforge3/etc/profile.d/conda.sh"
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}" || { echo "ERROR: failed to activate ${CONDA_ENV}"; exit 1; }
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore

# vina/vinardo rescoring shells out to gnina (installed by slurm/env_setup.sh).
if [[ "${SCORING}" != "null" ]] && ! command -v gnina &>/dev/null; then
  echo "WARNING: gnina not on PATH -- disabling ${SCORING} rescoring (postprocessing.scoring=null)."
  SCORING=null
fi

echo "=== $(date -Is) job ${SLURM_JOB_ID:-local} task ${TASK_ID} on $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# ------------------------------- Run sampling -------------------------------
# num_seeds=1 + seed=array task id: each task is an independent, reproducible draw.
# Values are wrapped in LITERAL quotes (\" inside the string) because Hydra's
# override grammar splits on every '=', not just the first. Lightning's default
# filename is checkpoint-step=173398-val_loss=0.0000.ckpt, so an unquoted
# ckpt=<path> dies with "mismatched input '=' expecting <EOF>" -- after Slurm has
# already allocated the GPU. Quoting makes the whole path a single token.
SAMPLING_ARGS=(
  ckpt="\"${CKPT_DIR}\""
  data_dir="\"${DATA_DIR}\""
  run_tag="sampling"
  graph.sample_conformer=true
  seed="${TASK_ID}"
  output_dir="\"${OUTPUT_DIR}\""
  hardware.devices=auto
  num_seeds=1
  graph.fragmentation_strategy=canonical
  data.num_workers="$(( ${SLURM_CPUS_PER_TASK:-4} - 1 ))"
  postprocessing.scoring="${SCORING}"
  hydra.run.dir="\"${OUTPUT_DIR}/hydra_out\""
)
if [[ -n "${EXPERIMENT}" ]]; then
  # Do NOT pin a regex here: conf/experiments/<name>.yaml carries the right one
  # for each benchmark. Pinning ".*ligands.sdf$" (posebusters' naming) silently
  # matched 0 of 285 pdbbind-core files. Override per-run with SDF_REGEX=... .
  SAMPLING_ARGS+=(experiment="${EXPERIMENT}")
  [[ -n "${SDF_REGEX:-}" ]] && SAMPLING_ARGS+=(experiments.sdf_regex="${SDF_REGEX}")
fi

python scripts/sample.py "${SAMPLING_ARGS[@]}" "$@"
