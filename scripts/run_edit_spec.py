"""CLI entrypoint for the single-owner sequential UV deposition pipeline.

Hand-write an ``EditSpec`` JSON, point this script at the canonical bundle
and a Nerfstudio config, and you get a self-contained run directory with:

  * ``edit_spec.json``  - the spec exactly as ingested,
  * ``edited_canvas.png``  - canonical UV + uv_delta,
  * ``uv_delta.png``       - per-texel delta magnitude,
  * ``owner_mask.png``     - which anchor wrote which texel,
  * ``canonical_target_mask.png`` - the only writeback gate applied,
  * ``renders/anchor_NNNN_before.png`` and ``..._after.png``,
  * ``edited_appearance.pt`` (optional) - persisted features_dc bundle,
  * ``stats.json`` with backend diagnostics + render L1.

There is no LLM call, no prompt compiler, no -i interactive flow.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    from src.editing.runtime.pipeline import run_edit_spec

    parser = argparse.ArgumentParser(
        description="Run a hand-written EditSpec through the canonical UV pipeline."
    )
    parser.add_argument("--spec", type=Path, required=True, help="Path to EditSpec JSON.")
    parser.add_argument("--config", type=str, required=True, help="Nerfstudio config path.")
    parser.add_argument("--canonical-dir", type=Path, required=True, help="Canonical bundle dir.")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    parser.add_argument(
        "--no-persist",
        action="store_true",
        help="Skip writing edited_appearance.pt; useful for paint-validator runs.",
    )
    parser.add_argument(
        "--region-membership-floor",
        type=float,
        default=0.05,
        help="Structural floor for record.region_membership[region_name].",
    )
    parser.add_argument(
        "--enable-refiner",
        action="store_true",
        help=(
            "Force refiner_enabled=True regardless of the value in the EditSpec. "
            "Use --refiner-steps to override the step count too."
        ),
    )
    parser.add_argument(
        "--disable-refiner",
        action="store_true",
        help="Force refiner_enabled=False regardless of the value in the EditSpec.",
    )
    parser.add_argument(
        "--refiner-steps",
        type=int,
        default=None,
        help="Override EditSpec.refiner_steps when --enable-refiner is set.",
    )
    args = parser.parse_args(argv)

    if args.enable_refiner and args.disable_refiner:
        parser.error("--enable-refiner and --disable-refiner are mutually exclusive.")
    if args.enable_refiner:
        enable_refiner_override = True
    elif args.disable_refiner:
        enable_refiner_override = False
    else:
        enable_refiner_override = None

    stats = run_edit_spec(
        config_path=args.config,
        canonical_dir=args.canonical_dir,
        spec_path=args.spec,
        outdir=args.outdir,
        persist_edits=not args.no_persist,
        region_membership_floor=args.region_membership_floor,
        enable_refiner_override=enable_refiner_override,
        refiner_steps_override=args.refiner_steps,
    )
    print(f"DONE: outdir={args.outdir} elapsed_seconds={stats['elapsed_seconds']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
