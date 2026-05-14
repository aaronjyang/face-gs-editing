#!/bin/bash
#SBATCH --job-name=facegs-edit-one
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

_FACEGS_HELPER_DIR="${FACEGS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/scripts"
if [[ ! -f "${_FACEGS_HELPER_DIR}/_facegs_env.sh" ]]; then
  _FACEGS_HELPER_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
fi
source "${_FACEGS_HELPER_DIR}/_facegs_env.sh"

: "${FACEGS_SPEC_PATH:?Set FACEGS_SPEC_PATH}"
: "${FACEGS_RUN_LABEL:?Set FACEGS_RUN_LABEL}"

PYTHON_BIN="${FACEGS_JOB_PY:-${FACEGS_PY}}"
TRAIN_TAG="${FACEGS_TRAIN_TAG:-p017_exp2eyes_t000000_cam08_uvmesh_vhap30k_fix8_facegs_only}"
M3_DIR="${FACEGS_CANONICAL_DIR:-${PROJECT_ROOT}/artifacts/nersemble_${TRAIN_TAG}_canonical}"
CONFIG_PATH="${FACEGS_CONFIG_PATH:-${PROJECT_ROOT}/outputs/nersemble/splatfacto/${TRAIN_TAG}/config.yml}"
RUN_TAG="${FACEGS_RUN_TAG:-parallel_facegs_$(date -u +%Y%m%d_%H%M%S)}"
RUNS_ROOT="${FACEGS_RUNS_ROOT:-${PROJECT_ROOT}/runs/final/${RUN_TAG}}"
OUTDIR="${RUNS_ROOT}/${FACEGS_RUN_LABEL}"

mkdir -p "${OUTDIR}"
cd "${PROJECT_ROOT}"

export FACEGS_DEVICE="${FACEGS_DEVICE:-cuda}"
export FACEGS_DTYPE="${FACEGS_DTYPE:-float16}"
export FACEGS_FLUX_PY="${FACEGS_FLUX_PY:-${FACEGS_SCRATCH_ROOT}/.conda/envs/facegs-flux/bin/python}"
export FACEGS_FLUX_CPU_OFFLOAD="${FACEGS_FLUX_CPU_OFFLOAD:-1}"
export FACEGS_FLUX_VAE_SLICING="${FACEGS_FLUX_VAE_SLICING:-1}"
export FACEGS_FLUX_VAE_TILING="${FACEGS_FLUX_VAE_TILING:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:512}"
export FACEGS_TARGET_BANK_MEMBERS="${FACEGS_TARGET_BANK_MEMBERS:-ip2p}"
export FACEGS_FULL_FACE_MASK_CLOSE_PX="${FACEGS_FULL_FACE_MASK_CLOSE_PX:-3}"
export FACEGS_FULL_FACE_MASK_FILL="${FACEGS_FULL_FACE_MASK_FILL:-1}"
export FACEGS_FULL_FACE_BASE_COMPLETION="${FACEGS_FULL_FACE_BASE_COMPLETION:-1}"
export FACEGS_FULL_FACE_BASE_RGB="${FACEGS_FULL_FACE_BASE_RGB:-238,235,228}"
export FACEGS_CN_IP2P_STEPS="${FACEGS_CN_IP2P_STEPS:-40}"
export FACEGS_CN_IP2P_GUIDANCE="${FACEGS_CN_IP2P_GUIDANCE:-9.0}"
export FACEGS_CN_IP2P_STRENGTH="${FACEGS_CN_IP2P_STRENGTH:-0.95}"
export FACEGS_CN_IP2P_COND_SCALE="${FACEGS_CN_IP2P_COND_SCALE:-0.65}"

DEFAULT_FACE_PARSER_WEIGHTS="${PROJECT_ROOT}/data/UVIDM/BFM/parsing_model/79999_iter.pth"
if [[ -z "${FACE_PARSING_BACKEND:-}" && -f "${DEFAULT_FACE_PARSER_WEIGHTS}" ]]; then
  export FACE_PARSING_BACKEND="bisenet_lapa"
  export FACE_PARSING_WEIGHTS="${DEFAULT_FACE_PARSER_WEIGHTS}"
  export FACE_PARSING_DEVICE="${FACE_PARSING_DEVICE:-cuda}"
fi

extra_args=()
if [[ "${FACEGS_DISABLE_REFINER:-0}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--disable-refiner)
fi
if [[ "${FACEGS_ENABLE_REFINER:-0}" =~ ^(1|true|yes|on)$ ]]; then
  extra_args+=(--enable-refiner)
fi
if [[ -n "${FACEGS_REFINER_STEPS_OVERRIDE:-}" ]]; then
  extra_args+=(--refiner-steps "${FACEGS_REFINER_STEPS_OVERRIDE}")
fi

echo "Run root: ${RUNS_ROOT}"
echo "Label: ${FACEGS_RUN_LABEL}"
echo "Spec: ${FACEGS_SPEC_PATH}"

"${PYTHON_BIN}" scripts/run_edit_spec.py \
  --spec "${FACEGS_SPEC_PATH}" \
  --config "${CONFIG_PATH}" \
  --canonical-dir "${M3_DIR}" \
  --outdir "${OUTDIR}" \
  "${extra_args[@]}"
