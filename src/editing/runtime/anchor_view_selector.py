"""Pick anchor camera views for the diffusion-based UV editor.

The default ``n_anchors=1`` is the recommended setting and matches the
"single canonical UV mask" project goal: one anchor view, one diffusion
pass, one UV deposition. Higher ``n`` is an escape hatch for regions that
self-occlude badly (e.g. the chin, ears) where a single anchor leaves
gaping holes in the canonical UV. Even with multiple anchors, the
back-projection layer enforces single-owner sequential deposition - no
averaging - so the additional views simply fill in texels the canonical
anchor could not see.

Three selection strategies are exposed:

* :func:`select_anchor_views` - angular spread from the canonical anchor.
* :func:`select_anchor_views_for_region` - target-aware: scores
  candidates by visible projected target-mask pixel count.
* :func:`select_anchor_views_by_editor_disagreement` - LPIPS-based
  (Tier 2b): runs the editor on each candidate's rendered view and
  picks the cameras with the highest LPIPS between rendered and
  edited. Those are the views with the strongest edit signal and the
  bake will be sharpest if those anchors are chosen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.editing.runtime.region_masks import resolve_region_hard_mask


@dataclass(frozen=True)
class AnchorView:
    image_idx: int
    camera: Any
    source_name: Optional[str]
    angular_offset_deg: float


def _camera_to_worlds(camera_entry: Dict[str, Any]) -> Optional[np.ndarray]:
    cam = camera_entry["camera"]
    c2w = getattr(cam, "camera_to_worlds", None)
    if c2w is None:
        return None
    arr = np.asarray(c2w if not hasattr(c2w, "cpu") else c2w.cpu().numpy(), dtype=np.float64)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape[-2:] != (3, 4) and arr.shape[-2:] != (4, 4):
        return None
    return arr


def _camera_center(camera_entry: Dict[str, Any]) -> Optional[np.ndarray]:
    c2w = _camera_to_worlds(camera_entry)
    if c2w is None:
        return None
    return np.asarray(c2w[:3, 3], dtype=np.float64)


def _angular_offset_deg(center_a: np.ndarray, center_b: np.ndarray, scene_center: np.ndarray) -> float:
    a = center_a - scene_center
    b = center_b - scene_center
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    cos = float(np.dot(a, b) / (na * nb))
    cos = max(-1.0, min(1.0, cos))
    return math.degrees(math.acos(cos))


def _scene_center_from_proxy(proxy: Any) -> np.ndarray:
    verts = np.asarray(getattr(proxy, "vertices_xyz"), dtype=np.float64)
    return verts.mean(axis=0)


def _entry_by_image_idx(camera_entries: List[Dict[str, Any]], image_idx: int) -> Optional[Dict[str, Any]]:
    for entry in camera_entries:
        if int(entry["image_idx"]) == int(image_idx):
            return entry
    return None


def select_anchor_views(
    *,
    canonical: Dict[str, Any],
    camera_entries: List[Dict[str, Any]],
    n_anchors: int = 1,
    min_angular_gap_deg: float = 15.0,
    explicit_image_ids: Optional[List[int]] = None,
) -> List[AnchorView]:
    """Return a list of anchor camera entries of length ``n_anchors``.

    When ``explicit_image_ids`` is provided, the function returns exactly
    those cameras (in that order), bypassing all heuristics. The
    ``EditSpec.anchor_image_ids`` override path uses this.

    Otherwise, the first entry is always the bundle's canonical anchor.
    Additional entries are the nearest unused cameras (smallest angular
    offset from the canonical anchor) that respect
    ``min_angular_gap_deg`` between every pair already selected.

    The angular offset is measured at the scene center derived from the
    surface proxy mesh centroid; this is robust to head pose conventions
    and avoids assuming a specific yaw axis.
    """
    if n_anchors < 1:
        raise ValueError(f"n_anchors must be >= 1; got {n_anchors}.")
    if not camera_entries:
        raise ValueError("camera_entries is empty; cannot select anchors.")

    if explicit_image_ids:
        out: List[AnchorView] = []
        for image_idx in explicit_image_ids:
            entry = _entry_by_image_idx(camera_entries, int(image_idx))
            if entry is None:
                raise IndexError(
                    f"explicit anchor image_idx={image_idx} not in camera_entries."
                )
            out.append(
                AnchorView(
                    image_idx=int(entry["image_idx"]),
                    camera=entry["camera"],
                    source_name=entry.get("source_name"),
                    angular_offset_deg=0.0,
                )
            )
        return out

    proxy = canonical.get("surface_proxy")
    if proxy is None:
        raise ValueError("Canonical bundle has no surface_proxy; cannot place anchors.")
    scene_center = _scene_center_from_proxy(proxy)

    anchor_meta = canonical.get("anchor_meta") or {}
    anchor_idx_raw = anchor_meta.get("image_idx") if isinstance(anchor_meta, dict) else None
    if anchor_idx_raw is None:
        # Fallback: pick the camera whose forward axis is most aligned with
        # the mean face normal. For now we pick the median index as a
        # neutral default, matching the historical "spread, take middle"
        # behavior.
        anchor_idx = len(camera_entries) // 2
    else:
        anchor_idx = int(anchor_idx_raw)
    if anchor_idx < 0 or anchor_idx >= len(camera_entries):
        raise IndexError(
            f"Canonical anchor image_idx={anchor_idx} is outside the dataset "
            f"({len(camera_entries)} cameras)."
        )

    canonical_entry = camera_entries[anchor_idx]
    canonical_center = _camera_center(canonical_entry)
    if canonical_center is None:
        raise RuntimeError(
            "Canonical anchor camera does not expose a camera_to_worlds matrix."
        )

    selected: List[AnchorView] = [
        AnchorView(
            image_idx=int(canonical_entry["image_idx"]),
            camera=canonical_entry["camera"],
            source_name=canonical_entry.get("source_name"),
            angular_offset_deg=0.0,
        )
    ]
    if n_anchors == 1:
        return selected

    candidates: List[AnchorView] = []
    for entry in camera_entries:
        if int(entry["image_idx"]) == int(canonical_entry["image_idx"]):
            continue
        center = _camera_center(entry)
        if center is None:
            continue
        offset = _angular_offset_deg(center, canonical_center, scene_center)
        candidates.append(
            AnchorView(
                image_idx=int(entry["image_idx"]),
                camera=entry["camera"],
                source_name=entry.get("source_name"),
                angular_offset_deg=offset,
            )
        )
    candidates.sort(key=lambda v: v.angular_offset_deg)

    selected_centers = [canonical_center]
    for cand in candidates:
        if len(selected) >= n_anchors:
            break
        cand_center = _camera_center(
            {"camera": cand.camera, "image_idx": cand.image_idx, "source_name": cand.source_name}
        )
        if cand_center is None:
            continue
        if any(
            _angular_offset_deg(cand_center, c, scene_center) < min_angular_gap_deg
            for c in selected_centers
        ):
            continue
        selected.append(cand)
        selected_centers.append(cand_center)

    return selected


# ---------------------------------------------------------------------------
# Target-aware selector (Phase 2B).
# ---------------------------------------------------------------------------


def _visible_target_pixel_count(
    *,
    camera: Any,
    proxy: Any,
    canonical_target_mask: np.ndarray,
    view_shape: tuple,
) -> int:
    """Project the canonical target mask onto a candidate view and count
    how many view pixels fall inside the projected mask.

    Larger counts mean the candidate camera sees more of the target,
    which is what makes single-owner sequential deposition work without
    blur (we let the most-visible anchor own the most texels).
    """
    from src.editing.runtime.view_to_uv import project_canonical_mask_to_view  # noqa: PLC0415

    projected = project_canonical_mask_to_view(
        camera=camera,
        proxy=proxy,
        canonical_mask=canonical_target_mask.astype(np.float32),
        view_shape=view_shape,
    )
    return int(np.count_nonzero(projected > 0.5))


def select_anchor_views_for_region(
    *,
    canonical: Dict[str, Any],
    camera_entries: List[Dict[str, Any]],
    pipeline: Any,
    n_anchors: int,
    region_name: str,
    min_angular_gap_deg: float = 15.0,
    visibility_view_shape: tuple = (512, 512),
) -> List[AnchorView]:
    """Pick anchors that maximise visible target area, with angular spread.

    We score candidates by the number of view pixels covered by the
    projected canonical hard mask. The canonical anchor is always seeded
    first because it determines the canonical color, then we pick the next
    ``n_anchors - 1`` candidates by descending visible-target pixels while
    respecting ``min_angular_gap_deg``.
    """
    if n_anchors < 1:
        raise ValueError(f"n_anchors must be >= 1; got {n_anchors}.")
    if not camera_entries:
        raise ValueError("camera_entries is empty; cannot select anchors.")

    proxy = canonical.get("surface_proxy")
    if proxy is None:
        # Without a proxy we cannot project; fall back to the angular
        # selector. This preserves backward compatibility for older
        # bundles that lack the surface_proxy mesh entirely.
        return select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=n_anchors,
            min_angular_gap_deg=min_angular_gap_deg,
        )

    hard = canonical.get("editability_hard") or {}
    target_mask = None
    try:
        target_mask = resolve_region_hard_mask(canonical, region_name)
    except KeyError:
        target_mask = None
    if target_mask is None or int(target_mask.sum()) == 0:
        # No usable target mask: fall back to angular selector.
        return select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=n_anchors,
            min_angular_gap_deg=min_angular_gap_deg,
        )

    scene_center = _scene_center_from_proxy(proxy)
    anchor_meta = canonical.get("anchor_meta") or {}
    anchor_idx_raw = anchor_meta.get("image_idx") if isinstance(anchor_meta, dict) else None
    anchor_idx = int(anchor_idx_raw) if anchor_idx_raw is not None else len(camera_entries) // 2
    if not (0 <= anchor_idx < len(camera_entries)):
        anchor_idx = 0
    canonical_entry = camera_entries[anchor_idx]
    canonical_center = _camera_center(canonical_entry)
    if canonical_center is None:
        canonical_center = scene_center.copy()

    selected: List[AnchorView] = [
        AnchorView(
            image_idx=int(canonical_entry["image_idx"]),
            camera=canonical_entry["camera"],
            source_name=canonical_entry.get("source_name"),
            angular_offset_deg=0.0,
        )
    ]
    if n_anchors == 1:
        return selected

    selected_centers: List[np.ndarray] = [canonical_center]

    # Score candidates by visible-target-pixel count.
    scored: List[tuple] = []
    for entry in camera_entries:
        if int(entry["image_idx"]) == int(canonical_entry["image_idx"]):
            continue
        center = _camera_center(entry)
        if center is None:
            continue
        try:
            visible = _visible_target_pixel_count(
                camera=entry["camera"],
                proxy=proxy,
                canonical_target_mask=target_mask,
                view_shape=visibility_view_shape,
            )
        except Exception:  # noqa: BLE001
            visible = 0
        offset = _angular_offset_deg(center, canonical_center, scene_center)
        scored.append((visible, offset, entry, center))
    scored.sort(key=lambda t: (-t[0], t[1]))

    for visible, offset, entry, center in scored:
        if len(selected) >= n_anchors:
            break
        if visible <= 0:
            continue
        if any(
            _angular_offset_deg(center, c, scene_center) < min_angular_gap_deg
            for c in selected_centers
        ):
            continue
        selected.append(
            AnchorView(
                image_idx=int(entry["image_idx"]),
                camera=entry["camera"],
                source_name=entry.get("source_name"),
                angular_offset_deg=float(offset),
            )
        )
        selected_centers.append(center)

    # Backfill from the angular selector if the target-aware pass came
    # up short (e.g. the region is invisible from most cameras).
    if len(selected) < n_anchors:
        backfill = select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=n_anchors,
            min_angular_gap_deg=min_angular_gap_deg,
        )
        seen = {anchor.image_idx for anchor in selected}
        for anchor in backfill:
            if anchor.image_idx in seen:
                continue
            selected.append(anchor)
            seen.add(anchor.image_idx)
            if len(selected) >= n_anchors:
                break

    return selected


# ---------------------------------------------------------------------------
# LPIPS-disagreement selector (Tier 2b).
# ---------------------------------------------------------------------------


def _lpips_score_render_vs_edited(
    *,
    rendered_uint8: np.ndarray,
    edited_uint8: np.ndarray,
    lpips_loss,
) -> float:
    """LPIPS scalar for a (render, edited) uint8 pair.

    Both arrays must already be the same shape; the caller is
    responsible for resizing the editor output back to the render
    resolution. We upcast through torch internally; the LPIPS wrapper
    handles the [-1, 1] mapping.
    """
    import torch  # noqa: PLC0415

    a = torch.from_numpy(rendered_uint8).float()
    b = torch.from_numpy(edited_uint8).float()
    score = lpips_loss(a, b)
    return float(score.detach().item())


def select_anchor_views_by_editor_disagreement(
    *,
    canonical: Dict[str, Any],
    camera_entries: List[Dict[str, Any]],
    pipeline: Any,
    n_anchors: int,
    region_name: str,
    candidate_pool: Optional[List[int]] = None,
    rendered_provider: Optional[Any] = None,
    editor_provider: Optional[Any] = None,
    min_angular_gap_deg: float = 15.0,
    visibility_view_shape: tuple = (512, 512),
    max_candidates: int = 8,
) -> List[AnchorView]:
    """Pick anchors by maximum LPIPS between current render and editor output.

    Algorithm:
      1. Restrict the search to ``candidate_pool`` if provided, else
         start from the cameras that the target-aware selector ranks
         in its top ``max_candidates`` (so we don't pay diffusion cost
         on every single training cam).
      2. For each candidate, render the current state and run the
         editor. Score = LPIPS(rendered, edited).
      3. Greedy pick by descending score subject to
         ``min_angular_gap_deg``.
      4. Backfill with the angular selector if scoring failed for too
         many candidates.

    The scoring function is supplied by the caller via
    ``rendered_provider`` and ``editor_provider`` so this module stays
    diffusion-agnostic. ``rendered_provider(camera) -> uint8 RGB`` and
    ``editor_provider(rgb_uint8) -> edited_uint8 same shape``.
    """
    from src.editing.refine.lpips_loss import LpipsLoss, LpipsLossConfig  # noqa: PLC0415

    if n_anchors < 1:
        raise ValueError(f"n_anchors must be >= 1; got {n_anchors}.")
    if not camera_entries:
        raise ValueError("camera_entries is empty; cannot select anchors.")
    if rendered_provider is None or editor_provider is None:
        raise ValueError(
            "select_anchor_views_by_editor_disagreement requires both "
            "rendered_provider and editor_provider; cannot fall back."
        )
    if not LpipsLoss.is_available():
        # Without LPIPS we have no score; fall through to target-aware.
        print(
            "[anchor-selector] lpips package unavailable; falling back to "
            "target-aware selector for anchor scoring.",
            flush=True,
        )
        return select_anchor_views_for_region(
            canonical=canonical,
            camera_entries=camera_entries,
            pipeline=pipeline,
            n_anchors=n_anchors,
            region_name=region_name,
            min_angular_gap_deg=min_angular_gap_deg,
            visibility_view_shape=visibility_view_shape,
        )

    # Build the candidate set: top-K from target-aware unless caller pinned one.
    if candidate_pool is not None:
        seen = {int(v) for v in candidate_pool}
        candidates = [e for e in camera_entries if int(e["image_idx"]) in seen]
    else:
        target_aware = select_anchor_views_for_region(
            canonical=canonical,
            camera_entries=camera_entries,
            pipeline=pipeline,
            n_anchors=max(n_anchors, max_candidates),
            region_name=region_name,
            min_angular_gap_deg=0.0,  # let LPIPS prune by signal, not geometry
            visibility_view_shape=visibility_view_shape,
        )
        seen = {anchor.image_idx for anchor in target_aware}
        candidates = [e for e in camera_entries if int(e["image_idx"]) in seen]

    if not candidates:
        return select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=n_anchors,
            min_angular_gap_deg=min_angular_gap_deg,
        )

    proxy = canonical.get("surface_proxy")
    scene_center = (
        _scene_center_from_proxy(proxy) if proxy is not None else np.zeros(3, dtype=np.float64)
    )

    lpips_loss = LpipsLoss(LpipsLossConfig(net="vgg"))

    scored: List[Tuple[float, Dict[str, Any], np.ndarray]] = []
    for entry in candidates:
        try:
            rendered = np.asarray(rendered_provider(entry["camera"]))
            edited = np.asarray(editor_provider(rendered))
            if rendered.shape != edited.shape:
                # Skip rather than mis-resize.
                continue
            score = _lpips_score_render_vs_edited(
                rendered_uint8=rendered,
                edited_uint8=edited,
                lpips_loss=lpips_loss,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[anchor-selector] LPIPS scoring failed for #{entry['image_idx']}: {exc}", flush=True)
            continue
        center = _camera_center(entry)
        if center is None:
            center = scene_center.copy()
        scored.append((score, entry, center))

    scored.sort(key=lambda t: -t[0])

    selected: List[AnchorView] = []
    selected_centers: List[np.ndarray] = []
    for score, entry, center in scored:
        if len(selected) >= n_anchors:
            break
        if any(
            _angular_offset_deg(center, c, scene_center) < min_angular_gap_deg
            for c in selected_centers
        ):
            continue
        selected.append(
            AnchorView(
                image_idx=int(entry["image_idx"]),
                camera=entry["camera"],
                source_name=entry.get("source_name"),
                angular_offset_deg=float(score),  # repurpose for diagnostics
            )
        )
        selected_centers.append(center)

    if len(selected) < n_anchors:
        backfill = select_anchor_views(
            canonical=canonical,
            camera_entries=camera_entries,
            n_anchors=n_anchors,
            min_angular_gap_deg=min_angular_gap_deg,
        )
        existing = {a.image_idx for a in selected}
        for anchor in backfill:
            if anchor.image_idx in existing:
                continue
            selected.append(anchor)
            existing.add(anchor.image_idx)
            if len(selected) >= n_anchors:
                break

    return selected
