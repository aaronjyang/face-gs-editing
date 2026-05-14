"""HGS-style iterative refinement for FaceGS edits.

This package wraps an *optional* post-deposition refinement pass that
seeds itself from the deposited Gaussians produced by Phase 0-2 of the
editing pipeline and uses the same anchor-view editor as a 2D score
function. The implementation borrows the Hierarchical Gaussian
Splatting anchor loss from GaussianEditor §4.2 and adapts it to our
single-owner sequential UV deposition spine.

Public API:

    from src.editing.refine.iterative_refiner import IterativeRefiner
    from src.editing.refine.hgs_anchor_loss import HgsAnchorLoss
"""
from __future__ import annotations
