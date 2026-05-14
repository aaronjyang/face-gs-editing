#!/usr/bin/env python3
"""
Export one static NeRSemble v2 timestep from selected cameras into a Nerfstudio-style
folder: PNG images, `transforms.json`, and `scene_manifest.json` for Milestone 2.

Requires a local NeRSemble download and `pip install nersemble-data` (see project README).

Example:
  python scripts/prepare_nersemble_scene.py \\
    --nersemble-root /path/to/nersemble \\
    --participant 240 \\
    --sequence FREE \\
    --cameras <comma-separated-8-serial-set> \\
    --timestep 0 \\
    --outdir artifacts/nersemble_export_scene
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _parse_cameras(s: str) -> List[str]:
    parts = [p.strip() for p in s.replace(" ", "").split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("at least one camera serial required")
    return parts


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export NeRSemble slice → transforms.json + scene_manifest.json")
    p.add_argument("--nersemble-root", type=str, required=True, help="Local NeRSemble v2 root folder")
    p.add_argument("--participant", type=int, required=True, help="Participant ID (integer)")
    p.add_argument("--sequence", type=str, required=True, help="Sequence name (e.g. FREE, BACKGROUND)")
    p.add_argument(
        "--cameras",
        type=_parse_cameras,
        required=True,
        help="Comma-separated camera serials. For the main cluster protocol, pass the fixed 8-camera set.",
    )
    p.add_argument("--timestep", type=int, default=0, help="Video frame index for static export")
    p.add_argument("--outdir", type=str, required=True, help="Output directory (created if missing)")
    p.add_argument(
        "--no-color-correction",
        action="store_true",
        help="Disable NeRSemble per-camera color correction when saving PNGs",
    )
    p.add_argument("--aabb-scale", type=int, default=16, help="Nerfstudio transforms.json aabb_scale")
    p.add_argument("--subject-id", type=str, default=None, help="Override manifest subject_id string")
    p.add_argument("--capture-id", type=str, default=None, help="Override manifest capture_id string")
    p.add_argument(
        "--mesh-path",
        type=str,
        default=None,
        help=(
            "Optional tracked head mesh with UVs to store in scene_manifest.json. "
            "For FaceGS, prefer a whole-head proxy mesh rather than a face-cropped mesh."
        ),
    )
    p.add_argument("--notes", type=str, default="", help="Optional manifest notes field")
    p.add_argument(
        "--list-participants",
        action="store_true",
        help="Print sorted participant IDs present under --nersemble-root and exit",
    )
    p.add_argument(
        "--list-sequences",
        action="store_true",
        help="Print sorted sequences for --participant and exit",
    )
    p.add_argument(
        "--list-cameras",
        action="store_true",
        help="Print sorted cameras for --participant and --sequence and exit",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    from src.face import nersemble as nersemble_mod

    root = Path(args.nersemble_root)
    if args.list_participants:
        ids = nersemble_mod.list_participants(root)
        print("\n".join(str(i) for i in ids))
        return 0
    if args.list_sequences:
        seqs = nersemble_mod.list_sequences_for_participant(root, args.participant)
        print("\n".join(seqs))
        return 0
    if args.list_cameras:
        cams = nersemble_mod.list_cameras_for_sequence(root, args.participant, args.sequence)
        print("\n".join(cams))
        return 0

    transforms_path, manifest_path = nersemble_mod.prepare_static_scene_slice(
        nersemble_folder=root,
        participant_id=args.participant,
        sequence_name=args.sequence,
        camera_serials=args.cameras,
        timestep=args.timestep,
        outdir=Path(args.outdir),
        apply_color_correction=not args.no_color_correction,
        aabb_scale=args.aabb_scale,
        subject_id=args.subject_id,
        capture_id=args.capture_id,
        mesh_path=args.mesh_path,
        notes=args.notes,
    )
    print(f"Wrote {transforms_path}")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
