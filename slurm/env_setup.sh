#!/bin/bash -l
#
# Create conda environment for SigmaDock (training and sampling).
# Run directly: bash slurm/env_setup.sh
# Or submit as job: sbatch slurm/env_setup.sh
#
# Set CONDA_ENV to customize env name (default: sigmadock).
# Set TORCH_CUDA to pick the PyTorch wheel (default: cu126; the GPU nodes' driver
#   580 / CUDA 13.0 runs any cu12x wheel).
# Set INSTALL_GNINA=false to skip gnina (needed for sampling rescoring).
#
# On the CSUSM HPC, running this on the login node is fine (it is pip/conda only).
# Compute nodes reach PyPI and GitHub too, but not wandb.ai.
#
# ------------------------------- SBATCH (optional - for cluster runs) -------------------------------
#SBATCH --job-name=sigmadock-env
#SBATCH --partition=CPU
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-.}}"
CONDA_ENV="${CONDA_ENV:-sigmadock}"
INSTALL_GNINA="${INSTALL_GNINA:-true}"
TORCH_CUDA="${TORCH_CUDA:-cu126}"

cd "${PROJECT_DIR}" || exit 1
mkdir -p slurm_logs

# ------------------------------- Conda env -------------------------------
if ! command -v conda &>/dev/null && [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
  source "${HOME}/miniforge3/etc/profile.d/conda.sh"
fi
if ! command -v conda &>/dev/null; then
  echo "ERROR: conda not found. Install Miniconda/Anaconda first."
  exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | grep -q "^${CONDA_ENV} "; then
  echo "Conda env ${CONDA_ENV} already exists. Activating..."
  conda activate "${CONDA_ENV}" || exit 1
else
  echo "Creating conda env '${CONDA_ENV}'..."
  conda create -y -n "${CONDA_ENV}" python=3.12 || { echo "ERROR: Conda create failed"; exit 1; }
  
  echo "Activating '${CONDA_ENV}'..."
  conda activate "${CONDA_ENV}" || exit 1
  
  echo "Running install.sh to install PyTorch and SigmaDock..."
  bash install.sh "${TORCH_CUDA}" train,test || { echo "ERROR: install.sh failed"; exit 1; }
fi


# ------------------------------- Gnina (for sampling rescoring) -------------------------------
if [[ "${INSTALL_GNINA}" == "true" ]]; then
  echo "Installing gnina for sampling rescoring..."
  GNINA_URL="${GNINA_URL:-https://github.com/gnina/gnina/releases/download/v1.3.2/gnina.1.3.2}"
  wget -q "${GNINA_URL}" -O gnina.download && mv gnina.download gnina && chmod +x gnina
  mkdir -p "${CONDA_PREFIX}/bin"
  cp gnina "${CONDA_PREFIX}/bin/gnina.bin" && rm -f gnina
  chmod +x "${CONDA_PREFIX}/bin/gnina.bin"

  # The release binary is NOT self-contained: it links libcudnn.so.9, libcublas
  # and friends. This cluster has no system CUDA runtime, so a bare `gnina` dies
  # with "error while loading shared libraries: libcudnn.so.9" -- and sample.sh
  # then silently drops rescoring (postprocessing.scoring=null), which costs you
  # roughly 10 points of top-1 PB-validity without ever failing a job.
  # PyTorch's pip wheels already ship every one of those libraries, so point the
  # loader at them rather than installing a second CUDA. Resolved at run time so
  # a torch upgrade that moves the directories does not break it.
  cat > "${CONDA_PREFIX}/bin/gnina" <<'WRAPPER'
#!/bin/bash
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
prefix="$(dirname "${here}")"
nv="$(echo "${prefix}"/lib/python3.*/site-packages/nvidia)"
if [[ -d "${nv}" ]]; then
  extra="$(find "${nv}" -maxdepth 2 -name lib -type d 2>/dev/null | tr '\n' ':')"
  export LD_LIBRARY_PATH="${extra}${LD_LIBRARY_PATH:-}"
fi
exec "${here}/gnina.bin" "$@"
WRAPPER
  chmod +x "${CONDA_PREFIX}/bin/gnina"
  echo "Installed gnina (+ CUDA-path wrapper) to ${CONDA_PREFIX}/bin/"
  "${CONDA_PREFIX}/bin/gnina" --version || echo "WARNING: gnina still not runnable"
fi

echo "Done. Activate with: conda activate ${CONDA_ENV}"
