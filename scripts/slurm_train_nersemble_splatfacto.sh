#!/bin/bash
#SBATCH --job-name=facegs-train-nersemble
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
# Train a Nerfstudio Splatfacto model from one static NeRSemble face capture.
#
# NeRSemble data is access-controlled. Do not commit personal download URLs,
# API keys, or ~/.config/nersemble_data/.env. Request access at:
#   https://tobias-kirschstein.github.io/nersemble/
# The official tooling sends each user a personalized NERSEMBLE_DATA_URL.
#
# Required:
#   export NERSEMBLE_ROOT=/path/to/local/nersemble_download
# Optional:
#   export FACEGS_NERSEMBLE_PARTICIPANT=17
#   export FACEGS_NERSEMBLE_SEQUENCE=EXP-2-eyes
#   export FACEGS_NERSEMBLE_TIMESTEP=0
#   export FACEGS_NERSEMBLE_CAMERAS=222200037,222200038,...
#   export FACEGS_TRAIN_TAG=p017_exp2eyes_t000000_cam08_uvmesh_vhap30k_fix8_facegs_only
#   export FACEGS_MAX_NUM_ITERATIONS=30000

set -euo pipefail

_FACEGS_HELPER_DIR="${FACEGS_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}/scripts"
if [[ ! -f "${_FACEGS_HELPER_DIR}/_facegs_env.sh" ]]; then
  _FACEGS_HELPER_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
fi
# shellcheck source=/dev/null
source "${_FACEGS_HELPER_DIR}/_facegs_env.sh"

: "${NERSEMBLE_ROOT:?Set NERSEMBLE_ROOT to your local NeRSemble download root. Do not put private URLs or keys in this script.}"

PARTICIPANT="${FACEGS_NERSEMBLE_PARTICIPANT:-17}"
SEQUENCE="${FACEGS_NERSEMBLE_SEQUENCE:-EXP-2-eyes}"
TIMESTEP="${FACEGS_NERSEMBLE_TIMESTEP:-0}"
CAMERAS="${FACEGS_NERSEMBLE_CAMERAS:-}"
TRAIN_TAG="${FACEGS_TRAIN_TAG:-p$(printf "%03d" "${PARTICIPANT}")_${SEQUENCE}_t$(printf "%06d" "${TIMESTEP}")_facegs}"
SCENE_DIR="${FACEGS_NERSEMBLE_SCENE_DIR:-${PROJECT_ROOT}/artifacts/nersemble_${TRAIN_TAG}_scene}"
OUTPUT_DIR="${FACEGS_NERSTUDIO_OUTPUT_DIR:-${PROJECT_ROOT}/outputs/nersemble}"
MAX_ITERS="${FACEGS_MAX_NUM_ITERATIONS:-30000}"

if [[ -z "${CAMERAS}" ]]; then
  cat >&2 <<'EOF'
Set FACEGS_NERSEMBLE_CAMERAS to a comma-separated list of camera serials.
You can inspect available cameras with:
  python scripts/prepare_nersemble_scene.py \
    --nersemble-root "$NERSEMBLE_ROOT" \
    --participant "$FACEGS_NERSEMBLE_PARTICIPANT" \
    --sequence "$FACEGS_NERSEMBLE_SEQUENCE" \
    --list-cameras
EOF
  exit 2
fi

cd "${PROJECT_ROOT}"
mkdir -p "${SCENE_DIR}" "${OUTPUT_DIR}" "${PROJECT_ROOT}/logs"

echo "Preparing NeRSemble scene:"
echo "  root: ${NERSEMBLE_ROOT}"
echo "  participant: ${PARTICIPANT}"
echo "  sequence: ${SEQUENCE}"
echo "  timestep: ${TIMESTEP}"
echo "  cameras: ${CAMERAS}"
echo "  scene_dir: ${SCENE_DIR}"

"${FACEGS_PY}" scripts/prepare_nersemble_scene.py \
  --nersemble-root "${NERSEMBLE_ROOT}" \
  --participant "${PARTICIPANT}" \
  --sequence "${SEQUENCE}" \
  --cameras "${CAMERAS}" \
  --timestep "${TIMESTEP}" \
  --outdir "${SCENE_DIR}" \
  --subject-id "participant_$(printf "%03d" "${PARTICIPANT}")" \
  --capture-id "${SEQUENCE}" \
  --notes "Prepared by FaceGS slurm_train_nersemble_splatfacto.sh"

echo "Training Nerfstudio splatfacto:"
echo "  output_dir: ${OUTPUT_DIR}"
echo "  experiment: ${TRAIN_TAG}"
echo "  max iterations: ${MAX_ITERS}"

ns-train splatfacto \
  --output-dir "${OUTPUT_DIR}" \
  --experiment-name "${TRAIN_TAG}" \
  --max-num-iterations "${MAX_ITERS}" \
  nerfstudio-data \
  --data "${SCENE_DIR}"

echo "Done. Expected config:"
echo "  ${OUTPUT_DIR}/splatfacto/${TRAIN_TAG}/config.yml"
