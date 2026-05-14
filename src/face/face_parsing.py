from __future__ import annotations
"""External face parsing adapters for UV semantic refinement.

FaceGS uses an external BiSeNet/LaPa-style face parser only as a semantic
refinement layer for lips and brows. The wrappers in this file are original
FaceGS code; parser weights are expected to be supplied separately as
TorchScript or ONNX exports and are not vendored into this repository.

The expected label contracts (``LAPA_LABEL_ORDER`` / ``CELEBAMASKHQ_LABEL_ORDER``)
follow the conventions established by the LaPa dataset (Liu et al., AAAI 2020)
and the CelebAMask-HQ dataset; the segmentation backbone is expected to be
BiSeNet (Yu et al., ECCV 2018) or a compatible architecture.

References (see ``THIRD_PARTY_NOTICES.md``):
- BiSeNet (Yu et al., ECCV 2018) - segmentation backbone family.
- LaPa (Liu et al., AAAI 2020) - label order and face-parsing dataset.
"""

from dataclasses import dataclass
import os
import sys
from pathlib import Path
from typing import Dict, Literal, Mapping, Optional, Sequence

import cv2
import numpy as np


LAPA_LABEL_ORDER = (
    "background",
    "skin",
    "left_brow",
    "right_brow",
    "left_eye",
    "right_eye",
    "nose",
    "upper_lip",
    "lower_lip",
    "inner_mouth",
    "hair",
)
CELEBAMASKHQ_LABEL_ORDER = (
    "background",
    "skin",
    "nose",
    "eye_glass",
    "left_eye",
    "right_eye",
    "left_brow",
    "right_brow",
    "left_ear",
    "right_ear",
    "mouth",
    "upper_lip",
    "lower_lip",
    "hair",
    "hat",
    "earring",
    "necklace",
    "neck",
    "cloth",
)
PARSER_REFINED_CLASSES = ("left_brow", "right_brow", "upper_lip", "lower_lip", "inner_mouth")

# LaPa uses screen-space (viewer) left/right; FLAME/FaceGS uses subject-anatomical
# left/right.  Swapping at the adapter boundary avoids per-site mirrors downstream.
_ANATOMICAL_SWAPS = (
    ("left_brow", "right_brow"),
    ("left_eye", "right_eye"),
)


@dataclass(frozen=True)
class FaceParsingResult:
    label_map: np.ndarray
    confidence_maps: Dict[str, np.ndarray]


class FaceParser:
    def parse_image(self, image_rgb: np.ndarray) -> FaceParsingResult:
        raise NotImplementedError


class _TorchScriptBiSeNet:
    def __init__(self, weights_path: Path, device: str) -> None:
        import torch

        self._torch = torch
        self._device = torch.device(device)
        self._model = torch.jit.load(str(weights_path), map_location=self._device)
        self._model.eval()

    def forward(self, input_nchw: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(input_nchw).to(device=self._device)
            output = self._model(tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            if hasattr(output, "logits"):
                output = output.logits
            logits = output.detach().to("cpu").float().numpy()
        return logits


class _OnnxBiSeNet:
    def __init__(self, weights_path: Path, device: str) -> None:
        self._net = cv2.dnn.readNetFromONNX(str(weights_path))
        if str(device).startswith("cuda"):
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA)
        else:
            self._net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            self._net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def forward(self, input_nchw: np.ndarray) -> np.ndarray:
        self._net.setInput(input_nchw)
        logits = self._net.forward()
        if logits.ndim == 3:
            logits = logits[None, ...]
        return logits.astype(np.float32)


class _StateDictBiSeNet:
    def __init__(self, weights_path: Path, device: str) -> None:
        import torch

        repo_root = Path(
            os.environ.get(
                "FACE_PARSING_REPO",
                str(Path(os.environ.get("FACEGS_SCRATCH_ROOT", "/scratch/gpfs/JORDANAT/caleb")) / "face-parsing"),
            )
        )
        if not repo_root.is_dir():
            raise FileNotFoundError(
                "Raw .pth face parser loading requires the local face-parsing repo. "
                "Set FACE_PARSING_REPO or FACEGS_SCRATCH_ROOT; tried "
                f"{repo_root}."
            )
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        import models.bisenet as bisenet_mod  # type: ignore  # noqa: PLC0415
        import models.resnet as resnet_mod  # type: ignore  # noqa: PLC0415

        bisenet_mod.resnet18 = lambda **kwargs: resnet_mod.resnet18(weights=None, progress=False, **kwargs)
        bisenet_mod.resnet34 = lambda **kwargs: resnet_mod.resnet34(weights=None, progress=False, **kwargs)
        BiSeNet = bisenet_mod.BiSeNet

        state_dict = torch.load(str(weights_path), map_location="cpu", weights_only=False)
        if not isinstance(state_dict, Mapping):
            raise ValueError(f"Expected a state dict in {weights_path}, got {type(state_dict)!r}.")
        out_weight = state_dict.get("conv_out.conv_out.weight")
        if out_weight is None or getattr(out_weight, "ndim", 0) != 4:
            raise KeyError(
                "Could not infer BiSeNet class count from state dict key "
                "'conv_out.conv_out.weight'."
            )
        n_classes = int(out_weight.shape[0])
        self.num_classes = n_classes
        self._torch = torch
        self._device = torch.device(device)
        self._model = BiSeNet(num_classes=n_classes, backbone_name="resnet18")
        remapped = self._remap_state_dict_keys(state_dict)
        missing, unexpected = self._model.load_state_dict(remapped, strict=False)
        allowed_missing = {"fpn.backbone.fc.weight", "fpn.backbone.fc.bias"}
        missing_set = set(missing) - allowed_missing
        if missing_set or unexpected:
            raise RuntimeError(
                "BiSeNet checkpoint remap failed. "
                f"missing={sorted(missing_set)} unexpected={sorted(unexpected)}"
            )
        self._model.to(self._device)
        self._model.eval()

    def forward(self, input_nchw: np.ndarray) -> np.ndarray:
        with self._torch.no_grad():
            tensor = self._torch.from_numpy(input_nchw).to(device=self._device)
            output = self._model(tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            logits = output.detach().to("cpu").float().numpy()
        return logits

    @staticmethod
    def _remap_state_dict_keys(state_dict: Mapping[str, object]) -> Dict[str, object]:
        out: Dict[str, object] = {}
        for key, value in state_dict.items():
            new_key = str(key)
            replacements = [
                ("cp.resnet.", "fpn.backbone."),
                ("cp.arm16.conv.", "fpn.arm16.conv_block."),
                ("cp.arm32.conv.", "fpn.arm32.conv_block."),
                ("cp.arm16.conv_atten.weight", "fpn.arm16.attention.0.weight"),
                ("cp.arm32.conv_atten.weight", "fpn.arm32.attention.0.weight"),
                ("cp.arm16.bn_atten.", "fpn.arm16.attention.1."),
                ("cp.arm32.bn_atten.", "fpn.arm32.attention.1."),
                ("cp.conv_head32.conv.", "fpn.conv_head32.conv."),
                ("cp.conv_head16.conv.", "fpn.conv_head16.conv."),
                ("cp.conv_avg.conv.", "fpn.conv_avg.conv."),
                ("ffm.convblk.conv.", "ffm.conv_block.conv."),
                ("ffm.convblk.bn.", "ffm.conv_block.norm."),
                ("conv_out.conv.conv.", "conv_out.conv_block.conv."),
                ("conv_out.conv.bn.", "conv_out.conv_block.norm."),
                ("conv_out16.conv.conv.", "conv_out16.conv_block.conv."),
                ("conv_out16.conv.bn.", "conv_out16.conv_block.norm."),
                ("conv_out32.conv.conv.", "conv_out32.conv_block.conv."),
                ("conv_out32.conv.bn.", "conv_out32.conv_block.norm."),
                ("conv_out.conv_out.", "conv_out.conv."),
                ("conv_out16.conv_out.", "conv_out16.conv."),
                ("conv_out32.conv_out.", "conv_out32.conv."),
                ("cp.conv_head32.bn.", "fpn.conv_head32.norm."),
                ("cp.conv_head16.bn.", "fpn.conv_head16.norm."),
                ("cp.conv_avg.bn.", "fpn.conv_avg.norm."),
                (".bn.", ".norm."),
            ]
            for old, new in replacements:
                if old in new_key:
                    new_key = new_key.replace(old, new)
            out[new_key] = value
        return out


class BiSeNetLaPaParser(FaceParser):
    """Thin adapter around an external BiSeNet/LaPa parser model.

    The runtime model is expected to be supplied as either:
    - a TorchScript module (`.pt`, `.jit`, `.torchscript`)
    - an ONNX graph (`.onnx`)

    The output channel order must match `LAPA_LABEL_ORDER`.
    """

    def __init__(
        self,
        weights_path: str | Path,
        device: str = "cuda",
        input_size: int = 512,
        label_order: Sequence[str] = LAPA_LABEL_ORDER,
        label_convention: Literal["screen", "anatomical"] = "anatomical",
        softmax_temperature: float = 1.0,
    ) -> None:
        path = Path(weights_path).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Face parsing weights do not exist: {path}")
        self.weights_path = path
        self.device = str(device)
        self.input_size = int(input_size)
        self.label_order = tuple(str(label) for label in label_order)
        self.label_convention = label_convention
        # Temperature applied to logits before softmax. T < 1.0 sharpens the
        # per-class probabilities, raising the peak of thin classes (left_brow,
        # right_brow, upper_lip, lower_lip) before they are projected to UV and
        # averaged across views, which is the only path through which lips/brow
        # editability gets parser support.
        if not float(softmax_temperature) > 0.0:
            raise ValueError(
                f"BiSeNetLaPaParser softmax_temperature must be > 0; got {softmax_temperature}."
            )
        self.softmax_temperature = float(softmax_temperature)
        if not {"left_brow", "right_brow", "upper_lip", "lower_lip"} <= set(self.label_order):
            raise ValueError("BiSeNetLaPaParser label order is missing required face parsing classes.")

        suffix = path.suffix.lower()
        if suffix in {".pt", ".jit", ".torchscript"}:
            self._runtime = _TorchScriptBiSeNet(path, device=device)
        elif suffix == ".onnx":
            self._runtime = _OnnxBiSeNet(path, device=device)
        elif suffix in {".pth", ".ckpt"}:
            self._runtime = _StateDictBiSeNet(path, device=device)
        else:
            raise ValueError(
                f"Unsupported face parsing weights format '{suffix}'. "
                "Provide a TorchScript, ONNX, or raw .pth BiSeNet model."
            )

    def _preprocess(self, image_rgb: np.ndarray) -> np.ndarray:
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
            raise ValueError(f"Expected image shaped [H, W, 3], got {image_rgb.shape}")
        resized = cv2.resize(
            image_rgb.astype(np.uint8),
            (self.input_size, self.input_size),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.float32)
        resized = resized / 255.0
        resized = (resized - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray(
            [0.229, 0.224, 0.225],
            dtype=np.float32,
        )
        return np.transpose(resized, (2, 0, 1))[None, ...].astype(np.float32)

    def parse_image(self, image_rgb: np.ndarray) -> FaceParsingResult:
        input_nchw = self._preprocess(image_rgb)
        logits = self._runtime.forward(input_nchw)
        if logits.ndim != 4:
            raise ValueError(f"Expected parser logits shaped [B, C, H, W], got {logits.shape}")
        logits = logits[0]
        logits, effective_order = self._canonicalize_logits(logits)
        if self.softmax_temperature != 1.0:
            logits = logits / max(self.softmax_temperature, 1e-3)
        logits = logits - np.max(logits, axis=0, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / np.maximum(np.sum(exp_logits, axis=0, keepdims=True), 1e-8)
        probs = np.stack(
            [
                cv2.resize(
                    probs[class_index],
                    (image_rgb.shape[1], image_rgb.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
                for class_index in range(probs.shape[0])
            ],
            axis=0,
        ).astype(np.float32)
        label_map = np.argmax(probs, axis=0).astype(np.uint8)
        confidence_maps = {
            label_name: probs[class_index]
            for class_index, label_name in enumerate(effective_order)
        }

        if self.label_convention == "anatomical":
            label_indices = {name: idx for idx, name in enumerate(self.label_order)}
            for left_name, right_name in _ANATOMICAL_SWAPS:
                if left_name in confidence_maps and right_name in confidence_maps:
                    confidence_maps[left_name], confidence_maps[right_name] = (
                        confidence_maps[right_name],
                        confidence_maps[left_name],
                    )
                    li, ri = label_indices[left_name], label_indices[right_name]
                    is_left = label_map == li
                    is_right = label_map == ri
                    label_map[is_left] = ri
                    label_map[is_right] = li

        return FaceParsingResult(
            label_map=label_map,
            confidence_maps=confidence_maps,
        )

    def _canonicalize_logits(
        self,
        logits: np.ndarray,
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        n_classes = int(logits.shape[0])
        if n_classes == len(self.label_order):
            return logits[: len(self.label_order)], tuple(self.label_order)
        if n_classes == len(CELEBAMASKHQ_LABEL_ORDER):
            return self._map_celebamaskhq_logits(logits), tuple(LAPA_LABEL_ORDER)
        if n_classes < len(self.label_order):
            raise ValueError(
                f"Parser produced {n_classes} channels, expected at least {len(self.label_order)}."
            )
        return logits[: len(self.label_order)], tuple(self.label_order)

    def _map_celebamaskhq_logits(self, logits: np.ndarray) -> np.ndarray:
        src = {name: logits[idx] for idx, name in enumerate(CELEBAMASKHQ_LABEL_ORDER)}
        zeros = np.zeros_like(logits[0], dtype=np.float32)
        bg_terms = [src.get("background"), src.get("hat"), src.get("neck"), src.get("cloth"), src.get("earring"), src.get("necklace")]
        bg_terms = [term for term in bg_terms if term is not None]
        background = np.maximum.reduce(bg_terms) if bg_terms else zeros
        inner_mouth = src.get("mouth", zeros)
        ordered = [
            background,
            src.get("skin", zeros),
            src.get("left_brow", zeros),
            src.get("right_brow", zeros),
            src.get("left_eye", zeros),
            src.get("right_eye", zeros),
            src.get("nose", zeros),
            src.get("upper_lip", zeros),
            src.get("lower_lip", zeros),
            inner_mouth,
            src.get("hair", zeros),
        ]
        return np.stack(ordered, axis=0).astype(np.float32)


def load_face_parser(
    backend: str,
    weights_path: Optional[str | Path],
    device: str = "cuda",
    softmax_temperature: float = 1.0,
) -> Optional[FaceParser]:
    normalized = str(backend).strip().lower()
    if normalized in {"none", "", "off"}:
        return None
    if normalized != "bisenet_lapa":
        raise ValueError(f"Unsupported face parsing backend: {backend}")
    if not weights_path:
        raise ValueError("FACE_PARSING_WEIGHTS / --face-parsing-weights is required for BiSeNetLaPaParser.")
    return BiSeNetLaPaParser(
        weights_path=weights_path,
        device=device,
        softmax_temperature=softmax_temperature,
    )


def parse_face_views(
    parser: FaceParser,
    face_views: Sequence[Mapping[str, object]],
) -> Dict[str, FaceParsingResult]:
    parsed: Dict[str, FaceParsingResult] = {}
    for face_view in face_views:
        camera_id = face_view.get("camera_id")
        view_key = str(camera_id) if camera_id else f"view_{int(face_view['image_idx'])}"
        image_path = Path(str(face_view["raw_image_path"])).expanduser().resolve()
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            raise FileNotFoundError(f"Failed to load face parsing input image: {image_path}")
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        parsed[view_key] = parser.parse_image(image_rgb)
    return parsed
