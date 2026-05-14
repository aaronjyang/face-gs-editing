"""Runtime composition of the multi-source canonical mask stack.

This is the spine of Phase 0 of the FaceGS editing pipeline: every
backend resolves *one* binary canonical mask before it runs diffusion,
and that mask is composed from:

    L0  FLAME structural support          (mandatory, from the bundle)
    L1  LaPa/BiSeNet parser refinement     (folded into L0 at build time)
    L4a UV-island erode/dilate morphology  (per-spec)
    L4b Color heuristic on the anchor view (per-spec, projected to UV)

The runtime function below returns a uint8 ``[Hu, Wu]`` 0/1 mask plus
diagnostics. Callers can feed the optional ``extra_layers`` to fold in
ad-hoc gates (e.g. a deposition coverage mask).

The color heuristic (L4b) and live parser diagnostic layers require a
rendered anchor image and the surface proxy; those are passed in
explicitly so this module can be used outside of the full pipeline (in
unit tests, for instance) by providing trivial inputs.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.editing.edit_spec import EditSpec
from src.editing.runtime.region_masks import resolve_region_hard_mask
from src.editing.runtime.view_to_uv import project_view_delta_to_uv
from src.face.editability import compose_final_hard_mask


_FACE_SURFACE_PARSER_LABELS = {
    "skin",
    "left_brow",
    "right_brow",
    "nose",
    "upper_lip",
    "lower_lip",
}
_REGION_TO_PARSER_LABELS = {
    "face": _FACE_SURFACE_PARSER_LABELS,
    "full_face": _FACE_SURFACE_PARSER_LABELS,
    "skin": {"skin", "nose"},
    "nose": {"nose"},
    "lips": {"upper_lip", "lower_lip"},
    "mouth": {"upper_lip", "lower_lip"},
    "left_brow": {"left_brow"},
    "right_brow": {"right_brow"},
    "brows": {"left_brow", "right_brow"},
}
_FULL_FACE_REGIONS = {"face", "full_face", "skin", "face_inclusive"}
_FACE_EXCLUSION_PARSER_LABELS = {
    "left_eye",
    "right_eye",
    "eye_g",
    "inner_mouth",
    "teeth",
}


def _is_full_face_region(region_name: str) -> bool:
    return str(region_name).strip().lower() in _FULL_FACE_REGIONS


def _close_and_fill_uv_mask(mask: np.ndarray, *, close_px: int, fill: bool) -> np.ndarray:
    if close_px <= 0 and not fill:
        return mask.astype(np.uint8)
    try:
        import cv2  # noqa: PLC0415

        arr = (np.asarray(mask) > 0).astype(np.uint8)
        if close_px > 0:
            k = max(1, int(close_px))
            kernel = np.ones((2 * k + 1, 2 * k + 1), dtype=np.uint8)
            arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
        if fill:
            h, w = arr.shape
            flood = arr.copy()
            cv2.floodFill(flood, np.zeros((h + 2, w + 2), dtype=np.uint8), (0, 0), 1)
            holes = flood == 0
            arr[holes] = 1
        return arr.astype(np.uint8)
    except Exception:
        return mask.astype(np.uint8)


def _scanline_fill_uv_mask(
    mask: np.ndarray,
    *,
    min_width_px: int = 12,
    smooth_window: int = 5,
) -> np.ndarray:
    """Fill open side-bites in a canonical full-face UV mask.

    Flood-fill only repairs closed holes. The face UV support can instead
    contain cheek notches that are open to the outside of the mask, especially
    on the side of the face with weaker view/parser coverage. For full-face
    makeup this creates unpainted cheek gaps, so fill each sufficiently wide
    occupied row between its left/right support boundaries.
    """
    arr = (np.asarray(mask) > 0).astype(np.uint8)
    if arr.ndim != 2 or not np.any(arr):
        return arr
    out = arr.copy()
    min_width = max(1, int(min_width_px))
    lefts = np.full((out.shape[0],), -1, dtype=np.int32)
    rights = np.full((out.shape[0],), -1, dtype=np.int32)
    for y in range(out.shape[0]):
        xs = np.flatnonzero(arr[y] > 0)
        if xs.size >= 2:
            lefts[y] = int(xs[0])
            rights[y] = int(xs[-1])
    radius = max(0, int(smooth_window) // 2)
    for y in range(out.shape[0]):
        if lefts[y] < 0:
            continue
        lo = max(0, y - radius)
        hi = min(out.shape[0], y + radius + 1)
        neigh_left = lefts[lo:hi]
        neigh_right = rights[lo:hi]
        neigh_left = neigh_left[neigh_left >= 0]
        neigh_right = neigh_right[neigh_right >= 0]
        left = int(np.min(neigh_left)) if neigh_left.size else int(lefts[y])
        right = int(np.max(neigh_right)) if neigh_right.size else int(rights[y])
        left = min(left, int(lefts[y]))
        right = max(right, int(rights[y]))
        if right - left + 1 >= min_width:
            out[y, left : right + 1] = 1
    return out.astype(np.uint8)


def _component_fill_uv_mask(
    mask: np.ndarray,
    *,
    min_component_px: int = 64,
) -> np.ndarray:
    """Keep full-face support contiguous by filling holes in the main island.

    The scanline pass repairs row-wise cheek bites, but small enclosed gaps on
    high-curvature regions such as the nose can survive when the UV island is
    thin. This pass flood-fills only within the largest connected face island
    so it does not bridge unrelated UV islands or leak into hair/background.
    """
    arr = (np.asarray(mask) > 0).astype(np.uint8)
    if arr.ndim != 2 or not np.any(arr):
        return arr
    try:
        import cv2  # noqa: PLC0415

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(arr, 8)
        if n_labels <= 1:
            return arr
        areas = stats[1:, cv2.CC_STAT_AREA]
        largest = 1 + int(np.argmax(areas))
        if int(stats[largest, cv2.CC_STAT_AREA]) < int(min_component_px):
            return arr
        main = (labels == largest).astype(np.uint8)
        h, w = main.shape
        flood = main.copy()
        cv2.floodFill(flood, np.zeros((h + 2, w + 2), dtype=np.uint8), (0, 0), 1)
        holes = flood == 0
        out = arr.copy()
        out[holes] = 1
        return out.astype(np.uint8)
    except Exception:
        return arr


@lru_cache(maxsize=4)
def _load_live_face_parser_cached(
    backend: str,
    weights_path: str,
    device: str,
    softmax_temperature: float,
):
    from src.face.face_parsing import load_face_parser  # noqa: PLC0415

    return load_face_parser(
        backend=backend,
        weights_path=weights_path,
        device=device,
        softmax_temperature=softmax_temperature,
    )


def _project_bool_mask_to_uv(
    *,
    mask: np.ndarray,
    anchor_camera: Any,
    proxy: Any,
    uv_size: Tuple[int, int],
) -> np.ndarray:
    h, w = mask.shape[:2]
    sentinel_delta = np.zeros((h, w, 3), dtype=np.float32)
    sentinel_delta[mask.astype(bool)] = 1.0
    _, uv_coverage = project_view_delta_to_uv(
        camera=anchor_camera,
        proxy=proxy,
        view_delta_rgb=sentinel_delta,
        view_mask=mask.astype(np.float32),
        uv_size=uv_size,
    )
    return uv_coverage.astype(np.uint8)


def _parser_labels_for_region(region_name: str) -> Sequence[str]:
    key = str(region_name).strip().lower()
    if key in _REGION_TO_PARSER_LABELS:
        return tuple(sorted(_REGION_TO_PARSER_LABELS[key]))
    if "lip" in key or "mouth" in key:
        return ("upper_lip", "lower_lip")
    if "brow" in key:
        return ("left_brow", "right_brow")
    if "nose" in key:
        return ("nose",)
    return tuple(sorted(_FACE_SURFACE_PARSER_LABELS))


def _live_face_parser_mask_uv(
    *,
    spec: EditSpec,
    canonical: Dict[str, Any],
    anchor_rgb: np.ndarray,
    anchor_camera: Any,
    proxy: Any,
    uv_size: Tuple[int, int],
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Run the configured face parser on the anchor frame and project a
    face-surface label mask into canonical UV.

    Parser labels are used as a positive precision layer for targeted
    region edits. Full-face edits keep this layer diagnostic-only because
    projecting sparse image-space labels into UV can erase valid face texels.
    If parser weights are not configured, this returns ``None`` and records
    a skip reason.
    """
    diag: Dict[str, Any] = {"layer": "L_live_face_parser"}
    if not spec.use_face_parser:
        diag["skipped"] = "disabled"
        return None, diag

    backend = str(
        os.environ.get(
            "FACE_PARSING_BACKEND",
            canonical.get("face_parsing_backend", "none"),
        )
        or "none"
    )
    if backend.lower() in {"none", "", "off"}:
        diag["skipped"] = "backend_none"
        return None, diag
    weights = str(
        os.environ.get(
            "FACE_PARSING_WEIGHTS",
            canonical.get("face_parsing_weights") or "",
        )
        or ""
    )
    if not weights:
        diag["skipped"] = "missing_weights"
        return None, diag
    device = str(os.environ.get("FACE_PARSING_DEVICE", os.environ.get("FACEGS_DEVICE", "cuda")))
    temp = float(
        os.environ.get(
            "FACE_PARSING_SOFTMAX_TEMPERATURE",
            (canonical.get("parsing_thresholds") or {}).get("softmax_temperature", 1.0),
        )
    )

    try:
        from src.face.face_parsing import LAPA_LABEL_ORDER  # noqa: PLC0415

        parser = _load_live_face_parser_cached(backend, weights, device, temp)
        if parser is None:
            diag["skipped"] = "parser_unavailable"
            return None, diag
        parsed = parser.parse_image(anchor_rgb)
    except Exception as exc:  # noqa: BLE001
        diag["skipped"] = f"parser_failed: {exc}"
        print(f"[mask_stack] live face parser unavailable; skipping: {exc}")
        return None, diag

    label_names = _parser_labels_for_region(spec.region_name)
    label_to_idx = {name: idx for idx, name in enumerate(LAPA_LABEL_ORDER)}
    indices = [label_to_idx[name] for name in label_names if name in label_to_idx]
    if not indices:
        diag["skipped"] = "no_matching_labels"
        return None, diag

    label_map = np.asarray(parsed.label_map)
    mask = np.isin(label_map, np.asarray(indices, dtype=label_map.dtype))
    if not np.any(mask):
        diag["skipped"] = "empty_image_mask"
        return None, diag
    uv = _project_bool_mask_to_uv(
        mask=mask,
        anchor_camera=anchor_camera,
        proxy=proxy,
        uv_size=uv_size,
    )
    diag["labels"] = list(label_names)
    diag["image_pixels"] = int(mask.sum())
    diag["pixels"] = int(uv.sum())
    return uv, diag


def _live_face_parser_exclusion_mask_uv(
    *,
    spec: EditSpec,
    canonical: Dict[str, Any],
    anchor_rgb: np.ndarray,
    anchor_camera: Any,
    proxy: Any,
    uv_size: Tuple[int, int],
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Project parser labels that must stay untouched for full-face edits."""
    diag: Dict[str, Any] = {"layer": "L_live_face_parser_exclude"}
    if not spec.use_face_parser:
        diag["skipped"] = "disabled"
        return None, diag

    backend = str(
        os.environ.get(
            "FACE_PARSING_BACKEND",
            canonical.get("face_parsing_backend", "none"),
        )
        or "none"
    )
    if backend.lower() in {"none", "", "off"}:
        diag["skipped"] = "backend_none"
        return None, diag
    weights = str(
        os.environ.get(
            "FACE_PARSING_WEIGHTS",
            canonical.get("face_parsing_weights") or "",
        )
        or ""
    )
    if not weights:
        diag["skipped"] = "missing_weights"
        return None, diag
    device = str(os.environ.get("FACE_PARSING_DEVICE", os.environ.get("FACEGS_DEVICE", "cuda")))
    temp = float(
        os.environ.get(
            "FACE_PARSING_SOFTMAX_TEMPERATURE",
            (canonical.get("parsing_thresholds") or {}).get("softmax_temperature", 1.0),
        )
    )

    try:
        from src.face.face_parsing import LAPA_LABEL_ORDER  # noqa: PLC0415

        parser = _load_live_face_parser_cached(backend, weights, device, temp)
        if parser is None:
            diag["skipped"] = "parser_unavailable"
            return None, diag
        parsed = parser.parse_image(anchor_rgb)
    except Exception as exc:  # noqa: BLE001
        diag["skipped"] = f"parser_failed: {exc}"
        print(f"[mask_stack] live face parser unavailable; skipping exclusions: {exc}")
        return None, diag

    label_to_idx = {name: idx for idx, name in enumerate(LAPA_LABEL_ORDER)}
    indices = [
        label_to_idx[name]
        for name in sorted(_FACE_EXCLUSION_PARSER_LABELS)
        if name in label_to_idx
    ]
    if not indices:
        diag["skipped"] = "no_matching_labels"
        return None, diag

    label_map = np.asarray(parsed.label_map)
    mask = np.isin(label_map, np.asarray(indices, dtype=label_map.dtype))
    if not np.any(mask):
        diag["skipped"] = "empty_image_mask"
        return None, diag
    uv = _project_bool_mask_to_uv(
        mask=mask,
        anchor_camera=anchor_camera,
        proxy=proxy,
        uv_size=uv_size,
    )
    diag["labels"] = [
        name for name in sorted(_FACE_EXCLUSION_PARSER_LABELS) if name in label_to_idx
    ]
    diag["image_pixels"] = int(mask.sum())
    diag["pixels"] = int(uv.sum())
    return uv, diag


def _landmark_face_oval_mask_uv(
    *,
    canonical: Dict[str, Any],
    uv_size: Tuple[int, int],
) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """Build a broad canonical face-oval mask from persisted landmark UVs.

    This is intentionally broad. It helps full-face makeup stay on the
    facial surface and off hair/background when the canonical FLAME face
    support is permissive, while region-specific masks still come from
    FLAME/parser.
    """
    diag: Dict[str, Any] = {"layer": "L_landmark_face_oval"}
    mapping = canonical.get("mapping") or {}
    landmarks = mapping.get("anchor_landmarks_uv")
    valid = mapping.get("anchor_landmarks_valid")
    if landmarks is None:
        broad = (np.asarray(canonical.get("face_mask", np.zeros(uv_size))) > 0).astype(np.uint8)
        if broad.shape != uv_size or not np.any(broad):
            broad = (np.asarray(canonical["editability_hard"].get("face", np.zeros(uv_size))) > 0).astype(np.uint8)
        if broad.shape == uv_size and np.any(broad):
            diag["fallback"] = "broad_face_support"
            diag["pixels"] = int(broad.sum())
            return broad.astype(np.uint8), diag
        diag["skipped"] = "missing_anchor_landmarks_uv"
        return None, diag

    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        diag["skipped"] = "bad_landmark_shape"
        return None, diag
    if valid is not None:
        valid_arr = np.asarray(valid).astype(bool)
        if valid_arr.shape[0] == pts.shape[0]:
            pts = pts[valid_arr]
    pts = pts[np.isfinite(pts).all(axis=1)]
    if pts.shape[0] < 3:
        diag["skipped"] = "too_few_landmarks"
        return None, diag

    try:
        from src.face.roi import MEDIAPIPE_FACE_OVAL_INDICES  # noqa: PLC0415

        if len(landmarks) > max(MEDIAPIPE_FACE_OVAL_INDICES):
            raw = np.asarray(landmarks, dtype=np.float32)
            valid_arr = (
                np.asarray(valid).astype(bool)
                if valid is not None and len(valid) == len(raw)
                else np.ones((len(raw),), dtype=bool)
            )
            idx = [i for i in MEDIAPIPE_FACE_OVAL_INDICES if valid_arr[i]]
            if len(idx) >= 3:
                pts = raw[idx]
    except Exception:
        pass

    h, w = uv_size
    pts_i = np.round(pts).astype(np.int32)
    pts_i[:, 0] = np.clip(pts_i[:, 0], 0, w - 1)
    pts_i[:, 1] = np.clip(pts_i[:, 1], 0, h - 1)
    try:
        import cv2  # noqa: PLC0415

        hull = cv2.convexHull(pts_i.reshape(-1, 1, 2))
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 1)
    except Exception as exc:  # noqa: BLE001
        diag["skipped"] = f"cv2_failed: {exc}"
        return None, diag

    if not np.any(mask):
        diag["skipped"] = "empty"
        return None, diag
    diag["pixels"] = int(mask.sum())
    return mask.astype(np.uint8), diag


def _color_heuristic_mask_uv(
    *,
    heuristic: str,
    anchor_rgb: np.ndarray,
    anchor_camera: Any,
    proxy: Any,
    uv_size: Tuple[int, int],
) -> Optional[np.ndarray]:
    """Color-prior mask in image space, projected to UV.

    Modes:
      * ``vermilion_red``  - HSV gate around the lipstick / vermilion band
        (red-pink with mid saturation).
      * ``darker_than_skin`` - pixels at least 25% darker than the median
        face luminance (useful for facial hair, eye liner).
      * ``highlight``      - pixels at least 30% brighter than median (eye
        highlights, sclera).
      * ``none``           - no-op.
    """
    if heuristic == "none":
        return None

    rgb = anchor_rgb.astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

    if heuristic == "vermilion_red":
        import cv2  # noqa: PLC0415

        hsv = cv2.cvtColor(anchor_rgb, cv2.COLOR_RGB2HSV)
        h_chan = hsv[..., 0].astype(np.float32)
        s_chan = hsv[..., 1].astype(np.float32) / 255.0
        v_chan = hsv[..., 2].astype(np.float32) / 255.0
        # Hue ~0 or ~170 (red), saturation > 0.25, mid-to-high value.
        red_band = ((h_chan <= 12) | (h_chan >= 168))
        mask = red_band & (s_chan >= 0.25) & (v_chan >= 0.18) & (v_chan <= 0.95)
    elif heuristic == "darker_than_skin":
        median = float(np.median(luma))
        mask = luma <= 0.75 * median
    elif heuristic == "highlight":
        median = float(np.median(luma))
        mask = luma >= 1.30 * median
    else:
        return None

    if not np.any(mask):
        return None

    return _project_bool_mask_to_uv(
        mask=mask,
        anchor_camera=anchor_camera,
        proxy=proxy,
        uv_size=uv_size,
    )


def resolve_canonical_mask(
    *,
    spec: EditSpec,
    canonical: Dict[str, Any],
    anchor_rgb: Optional[np.ndarray] = None,
    anchor_camera: Any = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Resolve the final canonical hard mask for ``spec``.

    When ``anchor_rgb`` and ``anchor_camera`` are provided, live parser
    diagnostics and L4b color heuristic layers are computed; otherwise
    the function returns the static canonical hard mask plus morphology.
    """
    proxy = canonical.get("surface_proxy")
    base_hard = resolve_region_hard_mask(canonical, spec.region_name)
    uv_size = base_hard.shape

    extras: List[np.ndarray] = []
    full_face_support_layers: List[np.ndarray] = []
    diag_extras: List[Dict[str, Any]] = []
    exclude_layers: List[np.ndarray] = []

    if anchor_rgb is not None and anchor_camera is not None and proxy is not None:
        live_parser, parser_diag = _live_face_parser_mask_uv(
            spec=spec,
            canonical=canonical,
            anchor_rgb=anchor_rgb,
            anchor_camera=anchor_camera,
            proxy=proxy,
            uv_size=uv_size,
        )
        diag_extras.append(parser_diag)
        if live_parser is not None and not _is_full_face_region(spec.region_name):
            extras.append(live_parser)
        if _is_full_face_region(spec.region_name):
            _, parser_exclude_diag = _live_face_parser_exclusion_mask_uv(
                spec=spec,
                canonical=canonical,
                anchor_rgb=anchor_rgb,
                anchor_camera=anchor_camera,
                proxy=proxy,
                uv_size=uv_size,
            )
            diag_extras.append(parser_exclude_diag)
        if spec.mask_color_heuristic and spec.mask_color_heuristic != "none":
            l4b = _color_heuristic_mask_uv(
                heuristic=spec.mask_color_heuristic,
                anchor_rgb=anchor_rgb,
                anchor_camera=anchor_camera,
                proxy=proxy,
                uv_size=uv_size,
            )
            if l4b is not None:
                extras.append(l4b)
                diag_extras.append(
                    {"layer": f"L4b_color_{spec.mask_color_heuristic}", "pixels": int(l4b.sum())}
                )
        landmark, landmark_diag = _landmark_face_oval_mask_uv(
            canonical=canonical,
            uv_size=uv_size,
        )
        diag_extras.append(landmark_diag)
        if landmark is not None and str(spec.region_name).lower() in _FULL_FACE_REGIONS:
            full_face_support_layers.append(landmark)

    final, diag = compose_final_hard_mask(
        canonical=canonical,
        region_name=spec.region_name,
        use_face_parser=spec.use_face_parser,
        extra_layers=extras if extras else None,
        erode_px=int(spec.mask_erode_px),
        dilate_px=int(spec.mask_dilate_px),
    )
    diag["L_extras"] = diag_extras
    if _is_full_face_region(spec.region_name):
        if full_face_support_layers:
            support = final.astype(bool)
            for layer in full_face_support_layers:
                if layer.shape == final.shape:
                    support |= layer.astype(bool)
            support &= base_hard.astype(bool)
            before_support = int(final.sum())
            final = support.astype(np.uint8)
            diag["layers"]["L_full_face_support_union"] = int(final.sum())
            diag["full_face_support_union"] = {
                "before": before_support,
                "after": int(final.sum()),
                "n_layers": int(len(full_face_support_layers)),
            }
        close_px = int(os.environ.get("FACEGS_FULL_FACE_MASK_CLOSE_PX", "3"))
        fill_holes = os.environ.get("FACEGS_FULL_FACE_MASK_FILL", "1").lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        before = int(final.sum())
        final = _close_and_fill_uv_mask(final, close_px=close_px, fill=fill_holes)
        diag["layers"]["L4_full_face_close_fill"] = int(final.sum())
        diag["full_face_morphology"] = {
            "before": before,
            "after": int(final.sum()),
            "close_px": close_px,
            "fill_holes": bool(fill_holes),
        }
        scanline_fill = os.environ.get("FACEGS_FULL_FACE_SCANLINE_FILL", "1").lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if scanline_fill:
            before_scanline = int(final.sum())
            min_width = int(os.environ.get("FACEGS_FULL_FACE_SCANLINE_MIN_WIDTH_PX", "12"))
            smooth_window = int(os.environ.get("FACEGS_FULL_FACE_SCANLINE_SMOOTH_WINDOW", "5"))
            final = _scanline_fill_uv_mask(
                final,
                min_width_px=min_width,
                smooth_window=smooth_window,
            )
            diag["layers"]["L4_full_face_scanline_fill"] = int(final.sum())
            diag["full_face_scanline_fill"] = {
                "before": before_scanline,
                "after": int(final.sum()),
                "min_width_px": min_width,
                "smooth_window": smooth_window,
            }
        component_fill = os.environ.get("FACEGS_FULL_FACE_COMPONENT_FILL", "1").lower() not in {
            "0",
            "false",
            "no",
            "off",
        }
        if component_fill:
            before_component = int(final.sum())
            min_component = int(os.environ.get("FACEGS_FULL_FACE_COMPONENT_MIN_PX", "64"))
            final = _component_fill_uv_mask(final, min_component_px=min_component)
            diag["layers"]["L4_full_face_component_fill"] = int(final.sum())
            diag["full_face_component_fill"] = {
                "before": before_component,
                "after": int(final.sum()),
                "min_component_px": min_component,
            }
        if exclude_layers:
            exclude = np.zeros_like(final, dtype=bool)
            for layer in exclude_layers:
                if layer.shape == final.shape:
                    exclude |= layer.astype(bool)
            excluded_pixels = int(exclude.sum())
            final = (final.astype(bool) & ~exclude).astype(np.uint8)
            diag["layers"]["L_live_parser_exclude"] = excluded_pixels
            diag["layers"]["final_after_exclusions"] = int(final.sum())
        else:
            parser_exclude_pixels = 0
            for entry in diag_extras:
                if entry.get("layer") == "L_live_face_parser_exclude":
                    parser_exclude_pixels = int(entry.get("pixels", 0) or 0)
                    if parser_exclude_pixels > 0:
                        entry["hard_subtraction"] = False
                        entry["ignored_reason"] = "projected_parser_exclusions_are_not_uv_safe_for_full_face"
                    break
            if parser_exclude_pixels > 0:
                diag["layers"]["L_live_parser_exclude_ignored"] = parser_exclude_pixels
        diag["layers"]["final"] = int(final.sum())
    if final.sum() == 0:
        # Fail-soft: if the AND collapses to zero, drop back to L0
        # alone. The caller will see this in diagnostics. This guards
        # against over-zealous auxiliary masks that disagree with FLAME.
        diag["fallback"] = "all-layers-empty"
        final = base_hard.copy()
        diag["layers"]["final"] = int(final.sum())
    return final, diag
