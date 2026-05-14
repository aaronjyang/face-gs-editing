# FaceGS: Anchor-View Face Editing for 3D Gaussian Splatting

FaceGS edits a trained Nerfstudio Splatfacto / 3D Gaussian head model by rendering a small set of anchor views, editing those views with a selected 2D backend, back-projecting the masked edit into a canonical FLAME/VHAP UV atlas, and writing the resulting appearance delta back into each Gaussian's spherical-harmonic color parameters.

The public repository contains only the code and configuration needed to run the pipeline. It intentionally excludes paper drafts, experiment outputs, local specs, test scaffolding, datasets, model checkpoints, and generated artifacts.

## What Is Included

- `src/`: the FaceGS runtime package for edit specs, canonical masks, view-to-UV projection, Gaussian appearance writeback, Nerfstudio loading, and visualization helpers.
- `scripts/run_edit_spec.py`: run one hand-written `EditSpec` against a trained Nerfstudio/Splatfacto checkpoint and canonical bundle.
- `scripts/build_face_bundle.py`: build the canonical face bundle used for masking and UV correspondence.
- `scripts/prepare_nersemble_scene.py`: export a static NeRSemble capture into a Nerfstudio-compatible scene.
- `scripts/slurm_train_nersemble_splatfacto.sh`: train a Nerfstudio Splatfacto model on a prepared NeRSemble face scene.
- `scripts/slurm_run_edit_spec_once.sh`: submit one FaceGS edit job through Slurm.
- `scripts/download_facegs_edit_models.py`: check or download public model assets used by the edit backends.
- `scripts/export_splat_to_inria_ply.py`: export original or edited Gaussian splats to standard INRIA/3DGS PLY.
- `scripts/render_eval_cameras.py`: render before/after/mask views for a saved edit sidecar.

## Setup

Create the lightweight Python environment:

```bash
conda env create -f environment.yml
conda activate facegs
```

The full runtime also requires the GPU stack used by Nerfstudio/Splatfacto and the selected diffusion backend, including PyTorch, Nerfstudio, gsplat, transformers/diffusers, and local model assets. The lightweight files here document the project dependencies that are safe to publish; cluster-specific environments should be configured locally.

Set the project root when running from a clone:

```bash
cd /path/to/face-gs-editing
export FACEGS_PROJECT_ROOT="$PWD"
source scripts/_facegs_env.sh
```

If your conda environment or scratch cache lives somewhere else, override the defaults before sourcing:

```bash
export FACEGS_ENV_PREFIX=/path/to/conda/envs/facegs
export FACEGS_SCRATCH_ROOT=/path/to/scratch
source scripts/_facegs_env.sh
```

## Data And Model Assets

NeRSemble access is user-specific. Request access from the official NeRSemble project page and use your personal `NERSEMBLE_DATA_URL` with the official tooling. Do not commit private URLs, credentials, datasets, trained checkpoints, or generated runs.

Default local paths used by the scripts can be overridden with environment variables:

- `NERSEMBLE_ROOT`: local NeRSemble download root.
- `FACEGS_NERSEMBLE_PARTICIPANT`, `FACEGS_NERSEMBLE_SEQUENCE`, `FACEGS_NERSEMBLE_TIMESTEP`, `FACEGS_NERSEMBLE_CAMERAS`: capture selection.
- `FACEGS_TRAIN_TAG`: experiment name for Splatfacto training and downstream bundle paths.
- `FACEGS_CONFIG_PATH`: trained Nerfstudio config path.
- `FACEGS_CANONICAL_DIR`: canonical face bundle directory.
- `FACEGS_SPEC_PATH`: local edit-spec JSON.

Check public editing assets with:

```bash
python scripts/download_facegs_edit_models.py --dry-run
```

Download assets only into local ignored cache/model directories:

```bash
python scripts/download_facegs_edit_models.py --models all --with-clip --with-arcface
```

## Train A Face Model

Prepare and train one static NeRSemble face scene through Slurm:

```bash
export FACEGS_PROJECT_ROOT="$PWD"
export NERSEMBLE_ROOT=/path/to/local/nersemble_download
export FACEGS_NERSEMBLE_PARTICIPANT=17
export FACEGS_NERSEMBLE_SEQUENCE=EXP-2-eyes
export FACEGS_NERSEMBLE_TIMESTEP=0
export FACEGS_NERSEMBLE_CAMERAS=222200037,222200038,222200039
export FACEGS_TRAIN_TAG=p017_exp2eyes_t000000_facegs
sbatch scripts/slurm_train_nersemble_splatfacto.sh
```

The expected trained config is:

```bash
outputs/nersemble/splatfacto/${FACEGS_TRAIN_TAG}/config.yml
```

## Build The Canonical Bundle

After training, build the canonical face bundle used by FaceGS:

```bash
python scripts/build_face_bundle.py   --config outputs/nersemble/splatfacto/${FACEGS_TRAIN_TAG}/config.yml   --outdir artifacts/nersemble_${FACEGS_TRAIN_TAG}_canonical
```

This produces the UV records, semantic region masks, and correspondence metadata consumed by `run_edit_spec.py`.

## Run An Edit

Create a local ignored spec file:

```bash
mkdir -p specs/local
cat > specs/local/clown_cn_ip2p.json <<'JSON'
{
  "editor_mode": "anchor_view_controlnet_ip2p",
  "region_name": "face_inclusive",
  "prompt": "Turn him into a clown: white face paint covering forehead, cheeks, nose, and chin; red clown nose; red lips; dark eye makeup. Keep hair, hoodie, background, identity, and face shape unchanged.",
  "seed": 42,
  "n_anchors": 3,
  "render_only_target": false,
  "use_face_parser": true,
  "reprojection_filter": "bilinear"
}
JSON
```

Run locally inside a GPU allocation:

```bash
python scripts/run_edit_spec.py   --spec specs/local/clown_cn_ip2p.json   --config outputs/nersemble/splatfacto/${FACEGS_TRAIN_TAG}/config.yml   --canonical-dir artifacts/nersemble_${FACEGS_TRAIN_TAG}_canonical   --outdir runs/manual_cn_ip2p
```

Or submit through Slurm:

```bash
export FACEGS_PROJECT_ROOT="$PWD"
export FACEGS_SPEC_PATH=specs/local/clown_cn_ip2p.json
export FACEGS_RUN_LABEL=cn_ip2p
export FACEGS_TRAIN_TAG=p017_exp2eyes_t000000_facegs
sbatch scripts/slurm_run_edit_spec_once.sh
```

Typical outputs include `edit_spec.json`, `edited_canvas.png`, `uv_delta.png`, `owner_mask.png`, `canonical_target_mask.png`, anchor-view renders, `stats.json`, and optionally `edited_appearance.pt`.

## Export Edited Splats

```bash
python scripts/export_splat_to_inria_ply.py   --config outputs/nersemble/splatfacto/${FACEGS_TRAIN_TAG}/config.yml   --appearance runs/manual_cn_ip2p/edited_appearance.pt   --out edited_facegs.ply
```

## Notes

- `region_name` is an authorization boundary. The backend can only write where the canonical mask allows it.
- `face_inclusive` means skin plus nose, lips, and brows, excluding hair, background, neck, teeth, and inner mouth.
- `render_only_target=false` is the expected setting for final edits because target-only renders tend to create pasted-on edits.
- FLUX Kontext runs should use `FACEGS_DTYPE=bfloat16` or fp32 rather than fp16.
- Keep `specs/`, `artifacts/`, `outputs/`, `runs/`, `data/`, model caches, and logs out of git.
