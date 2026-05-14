"""Iterative refinement loop (GaussianEditor-aligned) for FaceGS edits.

This is the optional Phase 3 polish that runs **after** Phase 0-2
deposition. It seeds itself from the current pipeline state (which
already contains the deposited edit) and operates as a faithful port
of GaussianEditor's ``EditGuidance.forward``.

Pseudocode::

    cache = OriginFrameCache(training_cameras, render_pre_edit)   # cached pre-edit RGBs
    cache.populate()
    for step in range(N):
        view = cache.sample_view_idx()
        if cache.should_refresh(step):
            cache.refresh(view, editor_fn)                  # iterative dataset update
        target = cache.get(view).rgb_uint8                  # FIXED supervision target
        rgb    = render(gaussian, cam[view])                # current render
        loss   = lambda_l1     * L1(rgb, target)            # GE pixel loss
               + lambda_lpips  * LPIPS(rgb, target)         # GE perceptual loss
               + L_anchor                                   # 4-term anchor on non-edit Gaussians
               + L_sh_suppress                              # keep edit Gaussians' rest-SH near zero
        loss.backward()
        zero_non_edit_grads()                               # restrict optimisation to edit region
        optimizer.step()

Key differences from the previous unmasked variant:

* Loss = L1 + LPIPS, not MSE-in-mask. The mask is implicit in the
  cached supervision target (which only differs from the original
  render inside the edit region after the editor refresh).
* Editor invocation cadence is decoupled from optimisation cadence
  via ``per_editing_step`` (see :class:`OriginFrameCacheConfig`).
* Supervision target is the cached editor output, not a freshly-edited
  per-step image. This stops the optimiser from chasing a moving
  target every step.

"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set

import numpy as np

from src.editing.edit_spec import EditSpec
from src.editing.refine.hgs_anchor_loss import (
    HgsAnchorLoss,
    HgsAnchorLossConfig,
    HgsAnchorSnapshot,
    make_snapshot_from_pipeline,
)
from src.editing.refine.lpips_loss import (
    LpipsLoss,
    LpipsLossConfig,
    diagnostic_summary as _lpips_summary,
    make_default_lpips_loss,
)
from src.editing.refine.origin_frame_cache import (
    OriginFrameCache,
    OriginFrameCacheConfig,
)
from src.editing.refine.region_densify import (
    RegionDensifyConfig,
    RegionDensifyState,
    estimate_scene_extent,
)


def _normalize_render_rgb(rgb: Any):
    """Normalize renderer output to float [H,W,3] for all refiner losses."""
    rgb = rgb.float()
    if rgb.ndim == 4 and rgb.shape[0] == 1:
        rgb = rgb.squeeze(0)
    if rgb.ndim == 3 and rgb.shape[0] == 3 and rgb.shape[-1] != 3:
        rgb = rgb.permute(1, 2, 0)
    if rgb.max().detach().item() > 1.5:
        rgb = rgb / 255.0
    return rgb


# ---------------------------------------------------------------------------
# Config translation.
# ---------------------------------------------------------------------------


@dataclass
class RefinerConfig:
    """All numeric knobs the iterative refiner consumes."""

    steps: int = 400
    lr_xyz: float = 0.0
    lr_color: float = 5e-3
    lr_opacity: float = 5e-3
    lr_scale: float = 0.0
    lr_quat: float = 0.0
    densify_every: int = 100
    n_views: int = 16
    score_mode: str = "lpips_l1"
    quality_preset: str = "none"
    supervision_mode: str = "diffusion_cache"
    masked_loss: bool = False
    ring_loss_weight: float = 0.0
    # GE-style loss weights. Match GE defaults (lambda_l1 = lambda_lpips = 10.0).
    lambda_l1: float = 10.0
    lambda_lpips: float = 10.0
    lambda_smooth: float = 0.0
    smooth_k: int = 6
    smooth_max_points: int = 2048
    residual_densify_threshold: float = 0.035
    # Iterative dataset update cadence (per_editing_step in GE).
    per_editing_step: int = 10
    edit_begin_step: int = 0
    edit_until_step: int = -1
    anchor: HgsAnchorLossConfig = field(default_factory=HgsAnchorLossConfig)
    lpips: LpipsLossConfig = field(default_factory=LpipsLossConfig)
    # Tier 2: region-restricted densify/prune.
    enable_densify: bool = False
    densify: RegionDensifyConfig = field(default_factory=RegionDensifyConfig)


@dataclass
class RefinerHooks:
    """Plug-in points the host pipeline supplies.

    Attributes:
        editor_fn: ``editor_fn(rgb_uint8) -> edited_uint8`` runs the
            anchor-view diffusion editor on a cached pre-edit render
            and returns the edited image. Called only at refresh
            boundaries (every ``per_editing_step`` steps).
        camera_provider: ``camera_provider(image_idx) -> Camera`` yields
            the Nerfstudio Camera object for an ``image_idx`` from the
            cache's view set. The cache itself stores the camera
            entries so the host can leave this as a thin lookup.
        target_mask_provider: ``target_mask_provider(camera) -> [H,W]``
            float-or-bool array. Used by the cache to optionally store
            a projected target mask alongside each origin frame.
        render_pre_edit_uint8: ``render_pre_edit_uint8(camera) -> uint8``
            renders the *pre-edit* state at ``camera``. The host should
            wrap a snapshot/restore around this call so the live
            pipeline state is unaffected.
        render_current_tensor: ``render_current_tensor(camera) ->
            (rgb [H,W,3] tensor, requires_grad=True)`` renders the
            *current* (post-deposit, mid-refinement) state with the
            tensor mode that lets gradients flow back into ``gauss_params``.
        cache_cameras: full list of training camera entries (each a
            dict with at least ``image_idx`` and ``camera``). Used
            verbatim by the cache; the refiner does not interpret it.
        initial_target_provider: optional provider for fixed per-view edited
            targets. Used by atlas distillation to supervise against a
            mesh-projected UV edit after writeback while retaining the
            original render for ring consistency.
        residual_score_provider: optional provider that maps a view-space
            residual image to per-Gaussian residual scores for densification.
    """

    editor_fn: Callable[[np.ndarray], np.ndarray]
    camera_provider: Callable[[int], Any]
    target_mask_provider: Callable[[Any], np.ndarray]
    render_pre_edit_uint8: Callable[[Any], np.ndarray]
    render_current_tensor: Callable[[Any], Any]
    cache_cameras: List[Dict[str, Any]]
    initial_target_provider: Optional[Callable[[Any], np.ndarray]] = None
    residual_score_provider: Optional[Callable[[Any, np.ndarray, np.ndarray], np.ndarray]] = None
    protected_gaussian_ids: Set[int] = field(default_factory=set)


def edit_spec_to_refiner_config(spec: EditSpec) -> RefinerConfig:
    """Materialise a :class:`RefinerConfig` from the spec's ``refiner_*`` knobs."""
    quality_preset = str(getattr(spec, "refiner_quality_preset", "none"))
    face_hq = quality_preset == "face_high_quality"
    supervision_mode = str(getattr(spec, "refiner_supervision_mode", "diffusion_cache"))
    return RefinerConfig(
        steps=int(spec.refiner_steps if not face_hq else max(int(spec.refiner_steps), 800)),
        lr_xyz=float(spec.refiner_lr_xyz if not face_hq else max(float(spec.refiner_lr_xyz), 1e-5)),
        lr_color=float(spec.refiner_lr_color if not face_hq else float(spec.refiner_lr_color or 0.003)),
        lr_opacity=float(spec.refiner_lr_opacity if not face_hq else min(float(spec.refiner_lr_opacity or 0.001), 0.001)),
        lr_scale=float(getattr(spec, "refiner_lr_scale", 0.0) if not face_hq else max(float(getattr(spec, "refiner_lr_scale", 0.0)), 5e-4)),
        lr_quat=float(getattr(spec, "refiner_lr_quat", 0.0) if not face_hq else max(float(getattr(spec, "refiner_lr_quat", 0.0)), 5e-4)),
        densify_every=int(spec.refiner_densify_every),
        n_views=int(spec.refiner_n_views if not face_hq else max(int(spec.refiner_n_views), 16)),
        score_mode=str(spec.refiner_score_mode),
        quality_preset=quality_preset,
        supervision_mode=supervision_mode,
        masked_loss=bool(getattr(spec, "refiner_masked_loss", False) or face_hq),
        ring_loss_weight=float(getattr(spec, "refiner_ring_loss", 0.0) if not face_hq else max(float(getattr(spec, "refiner_ring_loss", 0.0)), 2.0)),
        lambda_l1=float(getattr(spec, "refiner_lambda_l1", 10.0)),
        lambda_lpips=float(getattr(spec, "refiner_lambda_lpips", 10.0)),
        lambda_smooth=(
            float(getattr(spec, "refiner_lambda_smooth", 0.0))
            if not face_hq
            else max(float(getattr(spec, "refiner_lambda_smooth", 0.0)), 0.03)
        ),
        smooth_k=int(getattr(spec, "refiner_smooth_k", 6)),
        smooth_max_points=int(getattr(spec, "refiner_smooth_max_points", 2048)),
        residual_densify_threshold=float(
            getattr(spec, "refiner_residual_densify_threshold", 0.035)
        ),
        per_editing_step=(
            0
            if supervision_mode == "atlas_distill"
            else int(getattr(spec, "refiner_per_editing_step", 10))
        ),
        edit_begin_step=int(getattr(spec, "refiner_edit_begin_step", 0)),
        edit_until_step=int(getattr(spec, "refiner_edit_until_step", -1)),
        anchor=HgsAnchorLossConfig(
            lambda_xyz=float(spec.refiner_anchor_xyz),
            lambda_scale=float(spec.refiner_anchor_scale),
            lambda_rot=float(spec.refiner_anchor_rot),
            lambda_opacity=float(spec.refiner_anchor_opacity),
            lambda_sh=float(spec.refiner_anchor_sh),
        ),
        lpips=LpipsLossConfig(
            net=str(getattr(spec, "refiner_lpips_net", "vgg")),
            weight=float(getattr(spec, "refiner_lambda_lpips", 10.0)),
        ),
        enable_densify=bool(getattr(spec, "refiner_enable_densify", False) or face_hq),
        densify=RegionDensifyConfig(
            opacity_threshold=float(
                min(
                    float(getattr(spec, "refiner_densify_opacity_threshold", 5e-3)),
                    1e-3,
                )
                if face_hq
                else float(getattr(spec, "refiner_densify_opacity_threshold", 5e-3))
            ),
            max_total_added=int(
                max(int(getattr(spec, "refiner_densify_max_count", 5000)), 12000)
                if face_hq
                else int(getattr(spec, "refiner_densify_max_count", 5000))
            ),
            residual_threshold=float(
                getattr(spec, "refiner_residual_densify_threshold", 0.035)
            ),
        ),
    )


def _edit_mask_from_ids(num_gaussians: int, edit_ids: Sequence[int], device):
    import torch  # noqa: PLC0415

    mask = torch.zeros(num_gaussians, dtype=torch.bool, device=device)
    if edit_ids:
        idx = torch.as_tensor(list(edit_ids), dtype=torch.long, device=device)
        mask[idx] = True
    return mask


# ---------------------------------------------------------------------------
# Refiner.
# ---------------------------------------------------------------------------


class IterativeRefiner:
    """Runs the GE-aligned refinement loop and returns diagnostics.

    Usage::

        refiner = IterativeRefiner(spec, edit_gaussian_ids, hooks)
        diagnostics = refiner.run(pipeline)
    """

    def __init__(
        self,
        spec: EditSpec,
        edit_gaussian_ids: Sequence[int],
        hooks: RefinerHooks,
    ) -> None:
        self.spec = spec
        self.config = edit_spec_to_refiner_config(spec)
        self.edit_ids = list(int(v) for v in edit_gaussian_ids)
        self.hooks = hooks
        self._anchor_loss = HgsAnchorLoss(self.config.anchor)
        self._lpips: Optional[LpipsLoss] = None
        self._cache: Optional[OriginFrameCache] = None

    # ------------------------------------------------------------------
    # Optimiser construction.
    # ------------------------------------------------------------------

    def _build_optimizer(self, pipeline: Any):
        import torch  # noqa: PLC0415

        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        params: List[Dict[str, Any]] = []
        if self.config.lr_xyz > 0 or self.config.enable_densify:
            params.append({"params": [gp["means"]], "lr": float(self.config.lr_xyz)})
        if self.config.lr_scale > 0 and gp.get("scales") is not None:
            params.append({"params": [gp["scales"]], "lr": float(self.config.lr_scale)})
        if self.config.lr_quat > 0 and gp.get("quats") is not None:
            params.append({"params": [gp["quats"]], "lr": float(self.config.lr_quat)})
        if self.config.lr_color > 0:
            params.append({"params": [gp["features_dc"]], "lr": float(self.config.lr_color)})
            rest = gp.get("features_rest")
            if rest is not None and rest.shape[0] > 0:
                params.append({"params": [rest], "lr": float(self.config.lr_color) * 0.1})
        if self.config.lr_opacity > 0:
            op = gp.get("opacities", gp.get("opacity"))
            params.append({"params": [op], "lr": float(self.config.lr_opacity)})
        if not params:
            return None
        for entry in params:
            for p in entry["params"]:
                p.requires_grad_(True)
        return torch.optim.Adam(params)

    def _zero_non_edit_grads(self, pipeline: Any, edit_mask) -> None:
        """Zero gradients on rows outside the edit mask so only edit
        Gaussians receive the optimiser update."""
        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        for key in (
            "means",
            "scales",
            "quats",
            "features_dc",
            "features_rest",
            "opacities",
            "opacity",
        ):
            param = gp.get(key)
            if param is None or param.grad is None:
                continue
            keep = edit_mask.to(param.grad.device)
            grad = param.grad
            grad[~keep] = 0.0

    # ------------------------------------------------------------------
    # Loss components.
    # ------------------------------------------------------------------

    def _ensure_lpips(self) -> Optional[LpipsLoss]:
        if self._lpips is not None:
            return self._lpips
        if not LpipsLoss.is_available():
            print(
                "[refiner] WARNING: 'lpips' package unavailable; "
                "falling back to L1-only loss (lambda_lpips ignored).",
                flush=True,
            )
            return None
        self._lpips = make_default_lpips_loss(
            weight=self.config.lambda_lpips,
            net=self.config.lpips.net,
        )
        return self._lpips

    def _resize_mask_like(self, mask01: Any, rgb: Any):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        if mask01 is None:
            return None
        mask = torch.as_tensor(mask01.astype(np.float32), dtype=rgb.dtype, device=rgb.device)
        if mask.shape != rgb.shape[:2]:
            m = mask.unsqueeze(0).unsqueeze(0)
            m = F.interpolate(m, size=rgb.shape[:2], mode="bilinear", align_corners=False)
            mask = m.squeeze(0).squeeze(0)
        return mask.clamp(0.0, 1.0)

    def _ring_mask(self, mask: Any, *, radius: int = 5):
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        if mask is None:
            return None
        m = mask.unsqueeze(0).unsqueeze(0)
        k = max(1, int(radius))
        dil = F.max_pool2d(m, kernel_size=2 * k + 1, stride=1, padding=k)
        ring = (dil - m).clamp(0.0, 1.0).squeeze(0).squeeze(0)
        return ring

    def _masked_mean_abs(self, diff: Any, mask: Any):
        if mask is None:
            return diff.abs().mean()
        weight = mask.unsqueeze(-1)
        return (diff.abs() * weight).sum() / (weight.sum() * diff.shape[-1]).clamp_min(1.0)

    def _residual_image_np(self, rgb: Any, target_uint8: np.ndarray, mask01: Any = None) -> np.ndarray:
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        target = torch.as_tensor(
            target_uint8.astype(np.float32) / 255.0,
            dtype=rgb.dtype,
            device=rgb.device,
        )
        if target.shape != rgb.shape:
            t = target.permute(2, 0, 1).unsqueeze(0)
            t = F.interpolate(t, size=rgb.shape[:2], mode="bilinear", align_corners=False)
            target = t.squeeze(0).permute(1, 2, 0)
        residual = (rgb.detach() - target.detach()).abs().mean(dim=-1)
        mask = self._resize_mask_like(mask01, rgb) if mask01 is not None else None
        if mask is not None:
            residual = residual * mask
        return residual.detach().float().cpu().numpy().astype(np.float32)

    def _local_color_smoothness_loss(self, pipeline: Any, edit_mask: Any):
        """Penalize local DC-color discontinuities among edited Gaussians."""
        import torch  # noqa: PLC0415

        if self.config.lambda_smooth <= 0:
            model = getattr(pipeline, "model", pipeline)
            return model.gauss_params["features_dc"].new_zeros(())
        model = getattr(pipeline, "model", pipeline)
        gp = model.gauss_params
        means = gp["means"]
        colors = gp["features_dc"]
        if colors.dim() > 2:
            colors_flat = colors.reshape(colors.shape[0], -1)
        else:
            colors_flat = colors
        idx = torch.nonzero(edit_mask.to(means.device), as_tuple=False).squeeze(-1)
        if int(idx.numel()) <= 1:
            return colors_flat.new_zeros(())
        max_points = max(2, int(self.config.smooth_max_points))
        if int(idx.numel()) > max_points:
            # Deterministic striding keeps the loss stable for a fixed edit set.
            step = max(1, int(idx.numel()) // max_points)
            idx = idx[::step][:max_points]
        xyz = means[idx].detach()
        col = colors_flat[idx]
        k = min(max(1, int(self.config.smooth_k)), int(idx.numel()) - 1)
        dist = torch.cdist(xyz.float(), xyz.float())
        nn = torch.topk(dist, k=k + 1, largest=False).indices[:, 1:]
        nbr_mean = col[nn].mean(dim=1)
        return (col - nbr_mean.detach()).abs().mean()

    def _l1_lpips_loss(self, rgb: Any, target: Any, mask01: Any = None) -> Dict[str, Any]:
        """Compute ``lambda_l1 * L1 + lambda_lpips * LPIPS`` and return components."""
        import torch  # noqa: PLC0415
        import torch.nn.functional as F  # noqa: PLC0415

        rgb = _normalize_render_rgb(rgb)

        target_tensor = torch.as_tensor(
            target.astype(np.float32) / 255.0,
            dtype=rgb.dtype,
            device=rgb.device,
        )
        if target_tensor.shape != rgb.shape:
            t = target_tensor.permute(2, 0, 1).unsqueeze(0)
            t = F.interpolate(
                t, size=rgb.shape[-3:-1], mode="bilinear", align_corners=False
            )
            target_tensor = t.squeeze(0).permute(1, 2, 0)

        mask = self._resize_mask_like(mask01, rgb) if self.config.masked_loss else None
        if mask is None:
            l_l1 = F.l1_loss(rgb, target_tensor.detach())
            lpips_pred = rgb
            lpips_target = target_tensor.detach()
        else:
            l_l1 = self._masked_mean_abs(rgb - target_tensor.detach(), mask)
            # LPIPS has no native mask in scalar mode. Multiplying both images
            # by the soft projected edit mask keeps perceptual supervision local
            # while still allowing gradients through the rendered image.
            lpips_pred = rgb * mask.unsqueeze(-1)
            lpips_target = target_tensor.detach() * mask.unsqueeze(-1)
        components: Dict[str, Any] = {
            "_torch_l1": l_l1,
            "l_l1": float(l_l1.detach().item()),
            "masked": bool(mask is not None),
            "mask_sum": float(mask.detach().sum().item()) if mask is not None else None,
        }
        lpips = self._ensure_lpips()
        if lpips is None or self.config.lambda_lpips <= 0:
            components["_torch_lpips"] = rgb.new_zeros(())
            components["l_lpips"] = 0.0
            return components
        try:
            l_lp = lpips(lpips_pred, lpips_target)
            components["_torch_lpips"] = l_lp
            components["l_lpips"] = float(l_lp.detach().item())
        except Exception as exc:  # noqa: BLE001
            print(f"[refiner] LPIPS failed once ({exc}); zeroing this step.", flush=True)
            components["_torch_lpips"] = rgb.new_zeros(())
            components["l_lpips"] = 0.0
            self._lpips = None
        return components

    # ------------------------------------------------------------------
    # Per-step.
    # ------------------------------------------------------------------

    def _step(
        self,
        pipeline: Any,
        anchor: HgsAnchorSnapshot,
        view_idx: int,
        generation: int,
        step_idx: int,
    ) -> Dict[str, Any]:
        """Execute one refinement step and return per-step diagnostics.

        Returns a dict with float metrics plus a ``_torch_loss`` entry
        for the caller to backprop. The caller is also responsible for
        zeroing non-edit gradients before ``optimizer.step()``.
        """
        import torch  # noqa: PLC0415

        cache = self._cache
        assert cache is not None
        camera = self.hooks.camera_provider(view_idx)

        if cache.should_refresh(step_idx):
            cache.refresh(view_idx, self.hooks.editor_fn, step=step_idx)

        target_uint8 = cache.get(view_idx).rgb_uint8
        frame = cache.get(view_idx)
        mask01 = frame.target_mask if self.config.masked_loss else None

        outputs = self.hooks.render_current_tensor(camera)
        rgb = outputs["rgb"] if isinstance(outputs, dict) else outputs
        rgb = _normalize_render_rgb(rgb)

        losses = self._l1_lpips_loss(rgb, target_uint8, mask01)
        residual_np = self._residual_image_np(rgb, target_uint8, mask01)

        l_ring = rgb.new_zeros(())
        if self.config.ring_loss_weight > 0 and frame.original_rgb_uint8 is not None:
            mask_t = self._resize_mask_like(frame.target_mask, rgb)
            ring = self._ring_mask(mask_t)
            if ring is not None and bool((ring > 0).any().detach().item()):
                original = torch.as_tensor(
                    frame.original_rgb_uint8.astype(np.float32) / 255.0,
                    dtype=rgb.dtype,
                    device=rgb.device,
                )
                if original.shape != rgb.shape:
                    t = original.permute(2, 0, 1).unsqueeze(0)
                    t = F.interpolate(t, size=rgb.shape[-3:-1], mode="bilinear", align_corners=False)
                    original = t.squeeze(0).permute(1, 2, 0)
                l_ring = self._masked_mean_abs(rgb - original.detach(), ring)

        l_anchor = self._anchor_loss(pipeline, anchor, generation=generation)
        l_sh = self._anchor_loss.sh_suppress(pipeline, anchor)
        edit_mask = getattr(self, "_current_edit_mask", None)
        l_smooth = (
            self._local_color_smoothness_loss(pipeline, edit_mask)
            if edit_mask is not None
            else rgb.new_zeros(())
        )

        torch_total = (
            self.config.lambda_l1 * losses["_torch_l1"]
            + self.config.lambda_lpips * losses["_torch_lpips"]
            + self.config.lambda_smooth * l_smooth
            + self.config.ring_loss_weight * l_ring
            + l_anchor
            + l_sh
        )

        return {
            "loss": float(torch_total.detach().item()),
            "l_l1": float(losses["l_l1"]),
            "l_lpips": float(losses["l_lpips"]),
            "mask_sum": float(losses.get("mask_sum") or 0.0),
            "l_anchor": float(l_anchor.detach().item()),
            "l_sh_suppress": float(l_sh.detach().item()),
            "l_smooth": float(l_smooth.detach().item()),
            "l_ring": float(l_ring.detach().item()),
            "view_idx": int(view_idx),
            "step": int(step_idx),
            "_residual_np": residual_np,
            "_residual_mask_np": frame.target_mask,
            "_torch_loss": torch_total,
        }

    # ------------------------------------------------------------------
    # Setup.
    # ------------------------------------------------------------------

    def _build_cache(self) -> OriginFrameCache:
        cfg = OriginFrameCacheConfig(
            per_editing_step=int(self.config.per_editing_step),
            edit_begin_step=int(self.config.edit_begin_step),
            edit_until_step=int(self.config.edit_until_step),
            max_views=int(self.config.n_views),
        )
        cache = OriginFrameCache(
            cameras=self.hooks.cache_cameras,
            render_fn=self.hooks.render_pre_edit_uint8,
            mask_fn=self.hooks.target_mask_provider,
            config=cfg,
        )
        return cache

    # ------------------------------------------------------------------
    # Runner.
    # ------------------------------------------------------------------

    def run(self, pipeline: Any) -> Dict[str, Any]:
        """Run the refiner end-to-end and return diagnostics.

        The contract is:
          * Caller has already deposited the edit; the refiner
            optimises only the edit-region Gaussians.
          * Caller has provided the full training-camera list via
            ``hooks.cache_cameras`` (anchors are not enough; GE samples
            from all training cams).
        """
        if self.config.steps <= 0 or not self.edit_ids:
            return {"skipped": True, "n_steps": 0, "n_edit_gaussians": len(self.edit_ids)}
        try:
            import torch  # noqa: PLC0415, F401
        except Exception as exc:  # noqa: BLE001
            return {"skipped": True, "reason": f"torch unavailable: {exc}"}

        if not self.hooks.cache_cameras:
            return {"skipped": True, "reason": "no cache_cameras provided"}

        # Build cache and pre-render all training cams.
        print(
            f"[refiner] building origin cache over {len(self.hooks.cache_cameras)} "
            f"cameras (cap={self.config.n_views}) ...",
            flush=True,
        )
        cache = self._build_cache()
        cache.populate(progress=False)
        if self.hooks.initial_target_provider is not None:
            replaced = 0
            for entry in cache.cameras:
                image_idx = int(entry["image_idx"])
                frame = cache.get(image_idx)
                target = np.asarray(self.hooks.initial_target_provider(entry["camera"]))
                if target.shape != frame.rgb_uint8.shape:
                    raise ValueError(
                        "initial_target_provider must preserve frame shape; "
                        f"got {target.shape} vs {frame.rgb_uint8.shape}."
                    )
                if target.dtype != np.uint8:
                    target = np.clip(target, 0, 255).astype(np.uint8)
                frame.rgb_uint8 = target
                replaced += 1
            print(
                f"[refiner] loaded {replaced} fixed atlas-distillation targets",
                flush=True,
            )
        self._cache = cache
        view_indices = cache.view_indices
        if not view_indices:
            return {"skipped": True, "reason": "cache populated zero views"}
        cache_diag = cache.diagnostics()
        if self.config.masked_loss and int(cache_diag.get("mask_pixels_total", 0)) <= 0:
            return {
                "skipped": True,
                "reason": "projected refiner masks are empty",
                "cache_diag": cache_diag,
            }

        model = getattr(pipeline, "model", pipeline)
        n_gaussians = int(model.gauss_params["means"].shape[0])
        edit_mask = _edit_mask_from_ids(
            n_gaussians, self.edit_ids, model.gauss_params["means"].device
        )
        protected_mask = _edit_mask_from_ids(
            n_gaussians,
            list(self.hooks.protected_gaussian_ids),
            model.gauss_params["means"].device,
        )
        anchor = make_snapshot_from_pipeline(pipeline, edit_mask)
        optimizer = self._build_optimizer(pipeline)
        if optimizer is None:
            return {"skipped": True, "reason": "no optimisable parameters"}

        densifier: Optional[RegionDensifyState] = None
        if self.config.enable_densify:
            densify_cfg = RegionDensifyConfig(
                opacity_threshold=self.config.densify.opacity_threshold,
                max_total_added=self.config.densify.max_total_added,
                scale_split_threshold=self.config.densify.scale_split_threshold,
                scene_extent=estimate_scene_extent(pipeline),
                split_jitter=self.config.densify.split_jitter,
                residual_threshold=self.config.residual_densify_threshold,
            )
            densifier = RegionDensifyState(
                pipeline,
                edit_mask,
                densify_cfg,
                protected_mask=protected_mask,
            )
            print(
                f"[refiner] densify enabled: scene_extent={densify_cfg.scene_extent:.4f} "
                f"residual_thr={densify_cfg.residual_threshold:.3f} "
                f"opacity_thr={densify_cfg.opacity_threshold:.2e} "
                f"max_added={densify_cfg.max_total_added} "
                f"protected={int(protected_mask.sum().item())}",
                flush=True,
            )

        rng = np.random.default_rng(int(self.spec.seed))
        history: List[Dict[str, float]] = []
        densify_log: List[Dict[str, Any]] = []
        t0 = time.time()
        generation = 0
        try:
            for step in range(int(self.config.steps)):
                view_idx = cache.sample_view_idx(rng)
                optimizer.zero_grad(set_to_none=True)
                self._current_edit_mask = edit_mask
                metrics = self._step(pipeline, anchor, view_idx, generation, step)
                residual_np = metrics.pop("_residual_np", None)
                residual_mask_np = metrics.pop("_residual_mask_np", None)
                loss = metrics.pop("_torch_loss")
                loss.backward()
                if densifier is not None:
                    densifier.accumulate_gradients(pipeline)
                    if (
                        residual_np is not None
                        and self.hooks.residual_score_provider is not None
                    ):
                        camera = self.hooks.camera_provider(view_idx)
                        residual_scores = self.hooks.residual_score_provider(
                            camera,
                            residual_np,
                            residual_mask_np,
                        )
                        densifier.accumulate_residual_scores(residual_scores)
                self._zero_non_edit_grads(pipeline, edit_mask)
                optimizer.step()
                if step % 20 == 0:
                    print(
                        f"[refiner] step={step:4d} gen={generation:2d} "
                        f"view={view_idx:4d} "
                        f"l_l1={metrics['l_l1']:.5f} "
                        f"l_lpips={metrics['l_lpips']:.5f} "
                        f"mask={metrics.get('mask_sum', 0.0):.0f} "
                        f"l_smooth={metrics['l_smooth']:.5f} "
                        f"l_anchor={metrics['l_anchor']:.5f} "
                        f"l_sh={metrics['l_sh_suppress']:.5f}",
                        flush=True,
                    )
                history.append(metrics)
                # Densify boundary: rebuild optimiser, edit_mask, and snapshot.
                if (
                    densifier is not None
                    and step > 0
                    and step % max(1, int(self.config.densify_every)) == 0
                ):
                    diag = densifier.densify_and_prune(pipeline)
                    diag["step"] = step
                    densify_log.append(diag)
                    print(
                        f"[refiner] densify@{step}: "
                        f"split={diag['n_split']} clone={diag['n_clone']} "
                        f"added={diag['n_added']} pruned={diag['n_pruned']} "
                        f"N_after={diag['n_gaussians_after']}",
                        flush=True,
                    )
                    edit_mask = densifier.edit_mask
                    optimizer = self._build_optimizer(pipeline)
                    if optimizer is None:
                        break
                    # Rebuild the anchor snapshot so non-edit rows match
                    # the current row count after split/prune.
                    anchor = make_snapshot_from_pipeline(pipeline, edit_mask)
                    generation += 1
        except Exception as exc:  # noqa: BLE001 - keep the pipeline alive
            return {
                "skipped": False,
                "n_steps": len(history),
                "n_edit_gaussians": len(self.edit_ids),
                "elapsed_seconds": round(time.time() - t0, 2),
                "history": history,
                "error": str(exc),
                "cache_diag": cache.diagnostics(),
                "lpips_diag": _lpips_summary(self._lpips) if self._lpips else None,
            }

        return {
            "skipped": False,
            "n_steps": len(history),
            "n_edit_gaussians": len(self.edit_ids),
            "n_edit_gaussians_after_densify": int(edit_mask.sum().item()) if densifier else len(self.edit_ids),
            "elapsed_seconds": round(time.time() - t0, 2),
            "history_first": history[:3],
            "history_last": history[-3:],
            "cache_diag": cache.diagnostics(),
            "lpips_diag": _lpips_summary(self._lpips) if self._lpips else None,
            "densify_log": densify_log,
            "loss_recipe": {
                "score_mode": self.config.score_mode,
                "quality_preset": self.config.quality_preset,
                "supervision_mode": self.config.supervision_mode,
                "masked_loss": bool(self.config.masked_loss),
                "ring_loss_weight": float(self.config.ring_loss_weight),
                "lambda_l1": float(self.config.lambda_l1),
                "lambda_lpips": float(self.config.lambda_lpips),
                "lambda_smooth": float(self.config.lambda_smooth),
                "smooth_k": int(self.config.smooth_k),
                "smooth_max_points": int(self.config.smooth_max_points),
                "lr_xyz": float(self.config.lr_xyz),
                "lr_color": float(self.config.lr_color),
                "lr_opacity": float(self.config.lr_opacity),
                "lr_scale": float(self.config.lr_scale),
                "lr_quat": float(self.config.lr_quat),
                "anchor_xyz": float(self.config.anchor.lambda_xyz),
                "anchor_scale": float(self.config.anchor.lambda_scale),
                "anchor_rot": float(self.config.anchor.lambda_rot),
                "anchor_opacity": float(self.config.anchor.lambda_opacity),
                "anchor_sh": float(self.config.anchor.lambda_sh),
                "per_editing_step": int(self.config.per_editing_step),
                "protected_gaussians": int(protected_mask.sum().item()),
            },
        }
