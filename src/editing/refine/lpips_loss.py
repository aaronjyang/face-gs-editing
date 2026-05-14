"""LPIPS perceptual loss wrapper for the GaussianEditor-style refiner.

GaussianEditor (Chen et al., CVPR 2024)'s ``EditGuidance.forward`` combines an
L1 pixel loss with an LPIPS perceptual loss (Zhang et al., CVPR 2018) when
supervising a rendered Gaussian image against an editor-produced target.
Pixel L1 alone underfires on faces because most perceptual quality lives
in higher-frequency bands that L1/L2 crush; LPIPS recovers that signal by
comparing deep-feature activations from a frozen ImageNet-pretrained
backbone (the "unreasonable effectiveness of deep features" result).

This module wraps the upstream ``lpips`` package so the refiner can:

* import lazily (the backbone weights are not on the import path until
  the first call so unit tests that don't exercise refinement do not
  pay for ~14 MB of VGG weights);
* hold a single cached instance per device/dtype combination so each
  refinement step does not rebuild the network;
* accept either ``H, W, 3`` or ``B, H, W, 3`` (ours/Splatfacto's render
  output) or ``B, 3, H, W`` (canonical PyTorch image layout) and
  internally normalize to ``B, 3, H, W`` in ``[-1, 1]`` (the LPIPS
  convention from Zhang et al., 2018).

The wrapper is intentionally small: there is no fall-back implementation
when ``lpips`` is unavailable. The refiner caller is expected to handle
``ImportError`` and skip the LPIPS term gracefully so unit tests and
non-GPU paths keep working.

References (see ``THIRD_PARTY_NOTICES.md``):
- LPIPS (Zhang et al., CVPR 2018) - perceptual metric and ``[-1, 1]`` convention.
- GaussianEditor (Chen et al., CVPR 2024) - L1 + LPIPS edit-supervision recipe.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple


@dataclass(frozen=True)
class LpipsLossConfig:
    """Tunables for the LPIPS perceptual loss.

    Attributes:
        net: Backbone network. ``"vgg"`` matches GaussianEditor and the
            original LPIPS paper's recommended setting; ``"alex"`` is
            faster but less accurate.
        weight: Multiplicative weight applied by the refiner. Stored
            here for diagnostics; the refiner reads :class:`RefinerConfig`
            for the actual weight, so this default is informational.
        spatial: When True the LPIPS module returns a per-pixel map
            instead of a scalar. We keep this False (scalar) for the
            refinement loss; the spatial variant is for visualisation.
    """

    net: str = "vgg"
    weight: float = 10.0
    spatial: bool = False


class LpipsLoss:
    """Lazy, cached LPIPS forward pass with shape adapters.

    The first ``__call__`` materialises the LPIPS network on the
    target image's device. Subsequent calls reuse it; switching device
    rebuilds the network (LPIPS keeps its conv weights as buffers, not
    parameters, so device-pinning is the responsibility of the caller).
    """

    def __init__(self, config: Optional[LpipsLossConfig] = None) -> None:
        self.config = config or LpipsLossConfig()
        self._net: Any = None
        self._device: Optional[str] = None
        self._dtype: Any = None

    @staticmethod
    def is_available() -> bool:
        """Return True if the ``lpips`` package can be imported.

        Safe to call from the refiner's hot path - performs a cheap
        import attempt only the first time and is cached by Python's
        module system afterwards.
        """
        try:
            import lpips as _lpips  # noqa: F401, PLC0415
        except Exception:  # noqa: BLE001
            return False
        return True

    def _build(self, device: str, dtype: Any) -> Any:
        import lpips  # noqa: PLC0415
        import torch  # noqa: PLC0415

        net = lpips.LPIPS(net=self.config.net, spatial=bool(self.config.spatial))
        net = net.to(device=device)
        if dtype is not None and dtype != torch.float32:
            # LPIPS internals assume float32; we keep params in float32
            # and cast inputs at call time. Mixed-precision callers can
            # still feed fp16/bf16 tensors and the wrapper will upcast.
            pass
        for p in net.parameters():
            p.requires_grad_(False)
        net.eval()
        self._net = net
        self._device = device
        self._dtype = dtype
        return net

    def _ensure_built(self, device: str, dtype: Any) -> Any:
        if self._net is None or self._device != device:
            return self._build(device, dtype)
        return self._net

    @staticmethod
    def _to_bchw_minus_one_to_one(img: Any) -> Any:
        """Coerce supported layouts to ``B, 3, H, W`` in ``[-1, 1]`` float32.

        Accepted inputs:
          * ``H, W, 3`` (ours, single render)
          * ``B, H, W, 3``
          * ``B, 3, H, W`` (already canonical)
          * ``3, H, W``

        The function does NOT change the source dtype except to upcast to
        float32 when the source is float16/bfloat16 - LPIPS requires
        float32 for stability.
        """
        import torch  # noqa: PLC0415

        if not torch.is_tensor(img):
            raise TypeError(
                f"LpipsLoss expects a torch tensor; got {type(img)!r}."
            )
        x = img
        if x.dim() == 3 and x.shape[-1] == 3:
            x = x.unsqueeze(0).permute(0, 3, 1, 2)
        elif x.dim() == 3 and x.shape[0] == 3:
            x = x.unsqueeze(0)
        elif x.dim() == 4 and x.shape[-1] == 3 and x.shape[1] != 3:
            x = x.permute(0, 3, 1, 2)
        elif x.dim() == 4 and x.shape[1] == 3:
            pass
        else:
            raise ValueError(
                f"LpipsLoss: unsupported tensor shape {tuple(x.shape)}; "
                "expected (H,W,3), (3,H,W), (B,H,W,3), or (B,3,H,W)."
            )
        if x.dtype not in (torch.float32, torch.float64):
            x = x.float()
        max_val = float(x.detach().abs().max().item()) if x.numel() else 0.0
        if max_val > 1.5:
            x = x / 255.0
        x = x.clamp(0.0, 1.0)
        x = x * 2.0 - 1.0
        return x

    def __call__(self, pred: Any, target: Any) -> Any:
        """Compute LPIPS(pred, target) as a scalar tensor.

        Both inputs must be on the same device. The network is built on
        that device the first time it is called. Gradients flow through
        ``pred``; ``target`` should typically be detached by the caller
        (the LPIPS module itself does not stop gradients into target).
        """
        import torch  # noqa: PLC0415

        a = self._to_bchw_minus_one_to_one(pred)
        b = self._to_bchw_minus_one_to_one(target)
        if a.shape != b.shape:
            raise ValueError(
                f"LpipsLoss: shapes differ pred={tuple(a.shape)} "
                f"target={tuple(b.shape)}; resize before calling."
            )
        if a.device != b.device:
            b = b.to(a.device)
        net = self._ensure_built(str(a.device), a.dtype)
        out = net(a, b)
        if torch.is_tensor(out):
            return out.mean()
        return out


def make_default_lpips_loss(weight: float = 10.0, net: str = "vgg") -> LpipsLoss:
    """Convenience factory used by :class:`IterativeRefiner`."""
    return LpipsLoss(LpipsLossConfig(net=net, weight=float(weight)))


def diagnostic_summary(loss: LpipsLoss) -> Dict[str, Any]:
    """Return a small dict describing whether LPIPS is loaded; for stats.json."""
    return {
        "available": LpipsLoss.is_available(),
        "net": loss.config.net,
        "spatial": bool(loss.config.spatial),
        "loaded": loss._net is not None,
        "device": loss._device,
    }
