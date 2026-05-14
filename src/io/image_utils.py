from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _as_numpy(image: Any) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.asarray(image)

    if hasattr(image, "detach") and hasattr(image, "cpu"):
        image = image.detach().cpu()
        if hasattr(image, "numpy"):
            return np.asarray(image.numpy())

    return np.asarray(image)


def _to_uint8(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.uint8:
        return array

    arr = array.astype(np.float32)
    if arr.size == 0:
        return arr.astype(np.uint8)

    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        return np.zeros_like(arr, dtype=np.uint8)

    finite_vals = arr[finite_mask]
    min_v = float(np.min(finite_vals))
    max_v = float(np.max(finite_vals))

    if 0.0 <= min_v and max_v <= 1.0:
        arr = arr * 255.0
    elif min_v == max_v:
        arr = np.zeros_like(arr)
    else:
        arr = (arr - min_v) / (max_v - min_v)
        arr = arr * 255.0

    arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


def save_image(image: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = _as_numpy(image)

    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]

    array = _to_uint8(array)
    Image.fromarray(array).save(output_path)


def save_rgb_image(image: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    array = _as_numpy(image)

    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA image with shape [H, W, 3/4], got {array.shape}")

    array = _to_uint8(array)
    if array.shape[-1] == 4:
        array = array[..., :3]
    Image.fromarray(array).convert("RGB").save(output_path)
