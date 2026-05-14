"""Origin frame cache for the GE-style iterative refiner.

GaussianEditor's "Iterative Dataset Update" trick (inherited from
Instruct-NeRF2NeRF) supervises the optimisation with a *cached*
edited target image rather than re-invoking the diffusion editor every
training step. The cache is initialised from a clean pre-edit render of
each training camera, and is refreshed by running the editor on a
sampled view at a configurable cadence ``per_editing_step``.

Concretely:

  origin_frames[v] = render(pre_edit_state, cam_v)        # filled at start
  for step in range(N):
      v = sample_view()
      if step % per_editing_step == 0:
          origin_frames[v] = editor(origin_frames[v], prompt)  # refresh
      target = origin_frames[v]                                # fixed target
      loss   = L1(render(gaussian, cam_v), target)
             + LPIPS(render(gaussian, cam_v), target)
             + anchor_terms

The cache stores ``uint8`` RGB so the memory footprint scales with the
number of training cameras (each frame is ``H * W * 3`` bytes). For a
typical 30-camera VHAP capture at 512x512 this is ~24 MB - fine.

This module is GPU-aware but does not require torch at import time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np


@dataclass
class OriginFrameCacheConfig:
    """Tunables for the cache.

    Attributes:
        per_editing_step: Editor refresh cadence. ``per_editing_step=10``
            (the default) means: every 10 refiner steps, the camera that
            was sampled this step gets its cached target replaced by
            ``editor(origin_frames[v], prompt)``. Smaller values track
            the diffusion model more tightly at the cost of GPU time;
            larger values are cheaper but the supervision target ages.
        edit_begin_step: Steps strictly before this index do not refresh
            the cache. Lets the optimiser settle into the edited state
            from the deposition before chasing a new editor target.
        edit_until_step: Beyond this step, no further refreshes happen.
            ``-1`` (default) means "no upper bound".
        max_views: Hard cap on the number of training cameras stored in
            the cache. ``-1`` (default) means "store all". The cap is
            applied by sub-sampling deterministically; useful for
            long-multi-view captures where you don't want to spend RAM
            on every frame.
    """

    per_editing_step: int = 10
    edit_begin_step: int = 0
    edit_until_step: int = -1
    max_views: int = -1


@dataclass
class OriginFrame:
    """A single cached pre-edit render with optional target-mask sidecar."""

    image_idx: int
    rgb_uint8: np.ndarray  # (H, W, 3)
    original_rgb_uint8: Optional[np.ndarray] = None  # immutable pre-edit render
    target_mask: Optional[np.ndarray] = None  # (H, W) bool or None
    refresh_count: int = 0
    last_refreshed_step: int = -1


class OriginFrameCache:
    """In-memory cache of pre-edit training-camera renders.

    Use::

        cache = OriginFrameCache(
            cameras=camera_entries,
            render_fn=render_pre_edit_uint8,
            mask_fn=projected_target_mask,
            config=OriginFrameCacheConfig(per_editing_step=10),
        )
        cache.populate(progress=True)
        for step in range(steps):
            view_idx = cache.sample_view_idx(rng)
            if cache.should_refresh(step):
                cache.refresh(view_idx, editor_fn, step=step)
            target_uint8 = cache.get(view_idx).rgb_uint8
            ...

    Renders, masks and the editor function are all caller-supplied so
    the cache stays test-friendly (no torch / pipeline / rasteriser
    dependency at import time).
    """

    def __init__(
        self,
        *,
        cameras: List[Dict[str, Any]],
        render_fn: Callable[[Any], np.ndarray],
        mask_fn: Optional[Callable[[Any], np.ndarray]] = None,
        config: Optional[OriginFrameCacheConfig] = None,
    ) -> None:
        if not cameras:
            raise ValueError("OriginFrameCache requires a non-empty camera list.")
        self.config = config or OriginFrameCacheConfig()
        self._render_fn = render_fn
        self._mask_fn = mask_fn
        self._cameras = self._maybe_subsample(cameras)
        self._frames: Dict[int, OriginFrame] = {}
        self._populated = False

    def _maybe_subsample(self, cameras: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        cap = int(self.config.max_views)
        if cap <= 0 or cap >= len(cameras):
            return list(cameras)
        # Deterministic uniform subsample to keep coverage.
        idxs = np.linspace(0, len(cameras) - 1, num=cap).astype(int).tolist()
        return [cameras[i] for i in idxs]

    @property
    def cameras(self) -> List[Dict[str, Any]]:
        return self._cameras

    @property
    def view_indices(self) -> List[int]:
        return [int(c["image_idx"]) for c in self._cameras]

    def __len__(self) -> int:
        return len(self._cameras)

    # ------------------------------------------------------------------
    # Population.
    # ------------------------------------------------------------------

    def populate(self, *, progress: bool = False) -> None:
        """Render every (subsampled) training camera once and cache the result.

        Idempotent; calling it twice is a no-op so the host pipeline can
        defensively re-call ``populate`` without paying for a second pass.
        """
        if self._populated:
            return
        for i, entry in enumerate(self._cameras):
            cam = entry["camera"]
            rgb = np.asarray(self._render_fn(cam))
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            mask = None
            if self._mask_fn is not None:
                m = np.asarray(self._mask_fn(cam))
                mask = (m > 0.5).astype(bool)
            self._frames[int(entry["image_idx"])] = OriginFrame(
                image_idx=int(entry["image_idx"]),
                rgb_uint8=rgb,
                original_rgb_uint8=rgb.copy(),
                target_mask=mask,
            )
            if progress:
                print(
                    f"[origin-cache] populated {i + 1}/{len(self._cameras)} "
                    f"image_idx={entry['image_idx']}",
                    flush=True,
                )
        self._populated = True

    # ------------------------------------------------------------------
    # Sampling.
    # ------------------------------------------------------------------

    def sample_view_idx(self, rng: Optional[np.random.Generator] = None) -> int:
        """Sample a cached view uniformly at random.

        Returns the *image_idx* (the camera identifier the host pipeline
        understands), not the position in our internal list.
        """
        if not self._populated:
            raise RuntimeError("OriginFrameCache: call populate() first.")
        rng = rng or np.random.default_rng()
        pick = int(rng.integers(0, len(self._cameras)))
        return int(self._cameras[pick]["image_idx"])

    def cycle_view_idx(self, step: int) -> int:
        """Round-robin sampler used by deterministic tests."""
        if not self._populated:
            raise RuntimeError("OriginFrameCache: call populate() first.")
        return int(self._cameras[int(step) % len(self._cameras)]["image_idx"])

    def get(self, image_idx: int) -> OriginFrame:
        if image_idx not in self._frames:
            raise KeyError(f"image_idx {image_idx} not in OriginFrameCache.")
        return self._frames[image_idx]

    def get_camera(self, image_idx: int) -> Any:
        for entry in self._cameras:
            if int(entry["image_idx"]) == int(image_idx):
                return entry["camera"]
        raise KeyError(f"image_idx {image_idx} not in OriginFrameCache cameras.")

    # ------------------------------------------------------------------
    # Refresh logic.
    # ------------------------------------------------------------------

    def should_refresh(self, step: int) -> bool:
        """Return True iff ``step`` lies in the refresh window AND aligns
        with the configured cadence."""
        cfg = self.config
        if int(cfg.per_editing_step) <= 0:
            return False
        if step < int(cfg.edit_begin_step):
            return False
        if int(cfg.edit_until_step) >= 0 and step > int(cfg.edit_until_step):
            return False
        return (step % int(cfg.per_editing_step)) == 0

    def refresh(
        self,
        image_idx: int,
        editor_fn: Callable[[np.ndarray], np.ndarray],
        *,
        step: int,
    ) -> OriginFrame:
        """Run ``editor_fn`` on the cached frame for ``image_idx`` and store the result.

        The editor receives the *current cached* frame (which is the
        editor's own previous output if a prior refresh happened, or the
        pre-edit render for the very first refresh on that view).
        Returning the new frame is convenient for callers that want to
        log the refresh.
        """
        frame = self.get(image_idx)
        try:
            new_rgb = np.asarray(
                editor_fn(
                    frame.rgb_uint8,
                    target_mask=frame.target_mask,
                    original_rgb=frame.original_rgb_uint8,
                    image_idx=int(image_idx),
                )
            )
        except TypeError:
            new_rgb = np.asarray(editor_fn(frame.rgb_uint8))
        if new_rgb.shape != frame.rgb_uint8.shape:
            raise ValueError(
                "editor_fn must preserve the cached frame shape; "
                f"got {new_rgb.shape} vs cached {frame.rgb_uint8.shape}."
            )
        if new_rgb.dtype != np.uint8:
            new_rgb = np.clip(new_rgb, 0, 255).astype(np.uint8)
        frame.rgb_uint8 = new_rgb
        frame.refresh_count += 1
        frame.last_refreshed_step = int(step)
        return frame

    def diagnostics(self) -> Dict[str, Any]:
        if not self._populated:
            return {"populated": False, "n_views": len(self._cameras)}
        refreshed = [f for f in self._frames.values() if f.refresh_count > 0]
        masks = []
        for frame in self._frames.values():
            if frame.target_mask is None:
                masks.append(
                    {
                        "image_idx": int(frame.image_idx),
                        "shape": None,
                        "pixels": None,
                        "fraction": None,
                    }
                )
                continue
            pixels = int(np.count_nonzero(frame.target_mask))
            denom = max(1, int(frame.target_mask.size))
            masks.append(
                {
                    "image_idx": int(frame.image_idx),
                    "shape": list(frame.target_mask.shape),
                    "pixels": pixels,
                    "fraction": float(pixels) / float(denom),
                }
            )
        return {
            "populated": True,
            "n_views": len(self._cameras),
            "n_refreshed": len(refreshed),
            "max_refresh_count": max((f.refresh_count for f in self._frames.values()), default=0),
            "per_editing_step": int(self.config.per_editing_step),
            "edit_begin_step": int(self.config.edit_begin_step),
            "edit_until_step": int(self.config.edit_until_step),
            "mask_pixels_total": int(sum(m["pixels"] or 0 for m in masks)),
            "mask_pixels_per_view": masks,
        }
