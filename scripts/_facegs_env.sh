# Shared environment setup for FaceGS slurm wrappers.
#
# Sources the FaceGS conda env, configures shared scratch caches, and
# pins the offline HF flags. Sourced (not executed) by the wrappers so
# variables like FACEGS_PY / PROJECT_ROOT survive into the caller.

set -euo pipefail

PROJECT_ROOT="${FACEGS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
FACEGS_ENV="${FACEGS_ENV_PREFIX:-/scratch/gpfs/JORDANAT/caleb/.conda/envs/facegs}"
FACEGS_PY="${FACEGS_ENV}/bin/python"

if [[ ! -x "${FACEGS_PY}" ]]; then
  echo "Missing facegs python: ${FACEGS_PY}" >&2
  exit 1
fi

export PATH="${FACEGS_ENV}/bin:${PATH}"

FACEGS_SCRATCH_ROOT="${FACEGS_SCRATCH_ROOT:-/scratch/gpfs/JORDANAT/caleb}"
export SCRATCH="${FACEGS_SCRATCH_ROOT}"
export XDG_CACHE_HOME="${FACEGS_SCRATCH_ROOT}/.cache"
export PIP_CACHE_DIR="${XDG_CACHE_HOME}/pip"
export TORCH_HOME="${XDG_CACHE_HOME}/torch"
export TORCH_EXTENSIONS_DIR="${XDG_CACHE_HOME}/torch_extensions"
export TORCHINDUCTOR_CACHE_DIR="${XDG_CACHE_HOME}/torchinductor"
export TRITON_CACHE_DIR="${XDG_CACHE_HOME}/triton"
export MPLCONFIGDIR="${FACEGS_SCRATCH_ROOT}/tmp/mplconfig"
export TMPDIR="${XDG_CACHE_HOME}/tmp"
export HF_HOME="${XDG_CACHE_HOME}/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"
export HF_HUB_CACHE="${HF_HOME}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

mkdir -p \
  "${FACEGS_SCRATCH_ROOT}" \
  "${XDG_CACHE_HOME}" \
  "${PIP_CACHE_DIR}" \
  "${TORCH_HOME}/hub/checkpoints" \
  "${TORCH_EXTENSIONS_DIR}" \
  "${TORCHINDUCTOR_CACHE_DIR}" \
  "${TRITON_CACHE_DIR}" \
  "${TMPDIR}" \
  "${MPLCONFIGDIR}" \
  "${HF_HOME}" \
  "${PROJECT_ROOT}/logs"

if ! command -v nvcc >/dev/null 2>&1; then
  if command -v module >/dev/null 2>&1; then
    module load cudatoolkit/12.6 || true
  fi
fi
