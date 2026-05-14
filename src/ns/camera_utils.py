from pathlib import Path
from typing import Any, Dict, List


def _camera_count(cameras: Any) -> int:
    if cameras is None:
        return 0
    if hasattr(cameras, "camera_to_worlds"):
        return int(getattr(cameras, "camera_to_worlds").shape[0])
    if hasattr(cameras, "shape"):
        shape = getattr(cameras, "shape")
        if len(shape) > 0:
            return int(shape[0])
    if hasattr(cameras, "size"):
        size = getattr(cameras, "size")
        if isinstance(size, int):
            return size
        if callable(size):
            try:
                return int(size(0))
            except Exception:
                pass
    if hasattr(cameras, "__len__"):
        return len(cameras)
    raise RuntimeError("Unable to infer camera count from dataset cameras object.")


def _dataset_camera_count(dataset: Any) -> int:
    if dataset is None:
        return 0
    cameras = getattr(dataset, "cameras", None)
    if cameras is None:
        return 0
    return _camera_count(cameras)


def _slice_camera(cameras: Any, index: int) -> Any:
    try:
        return cameras[index : index + 1]
    except Exception:
        return cameras[index]


def get_dataset_cameras(pipeline: Any) -> List[Dict[str, Any]]:
    """Return dataset cameras in a stable order."""
    datamanager = getattr(pipeline, "datamanager", None)
    if datamanager is None:
        raise RuntimeError("Pipeline has no datamanager attribute.")

    # Prefer the training split for multi-view tooling (M2/M3). Nerfstudio often exposes a
    # tiny eval_dataset (e.g. one holdout frame); using it would collapse face-bundle matching
    # to a single view even when the static export contains many cameras.
    dataset = None
    for name in ("train_dataset", "eval_dataset", "dataset"):
        candidate = getattr(datamanager, name, None)
        if candidate is not None and _dataset_camera_count(candidate) > 0:
            dataset = candidate
            break
    if dataset is None:
        raise RuntimeError("Could not find a dataset on pipeline.datamanager.")

    cameras = getattr(dataset, "cameras", None)
    if cameras is None:
        raise RuntimeError("Dataset has no cameras attribute.")

    image_filenames = getattr(dataset, "image_filenames", None)
    count = _camera_count(cameras)

    entries: List[Dict[str, Any]] = []
    for idx in range(count):
        source_name = None
        if image_filenames is not None and idx < len(image_filenames):
            image_path = Path(str(image_filenames[idx]))
            source_name = image_path.name
        else:
            image_path = None
        entries.append(
            {
                "image_idx": idx,
                "camera": _slice_camera(cameras, idx),
                "source_name": source_name,
                "image_path": str(image_path) if image_path is not None else None,
            }
        )
    return entries


def select_fixed_views(num_total: int, num_requested: int, strategy: str = "spread") -> List[int]:
    """Return deterministic selected indices."""
    if num_total <= 0:
        raise ValueError("num_total must be positive.")
    if num_requested <= 0:
        raise ValueError("num_requested must be positive.")
    if strategy != "spread":
        raise ValueError(f"Unsupported selection strategy '{strategy}'. Only 'spread' is supported.")

    if num_requested >= num_total:
        return list(range(num_total))
    if num_requested == 1:
        return [num_total // 2]

    indices = [(i * (num_total - 1)) // (num_requested - 1) for i in range(num_requested)]
    # Safety check in case future strategy implementations change behavior.
    indices = sorted(set(indices))
    if len(indices) < num_requested:
        for i in range(num_total):
            if i not in indices:
                indices.append(i)
            if len(indices) == num_requested:
                break
        indices.sort()

    return indices
