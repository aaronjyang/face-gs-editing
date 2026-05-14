from typing import Any, Dict

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def render_view_tensor(pipeline: Any, camera: Any) -> Dict[str, Any]:
    """Render a single view and preserve tensor outputs for optimization."""
    if hasattr(pipeline, "get_outputs_for_camera"):
        outputs = pipeline.get_outputs_for_camera(camera)
    elif hasattr(pipeline, "model") and hasattr(pipeline.model, "get_outputs_for_camera"):
        outputs = pipeline.model.get_outputs_for_camera(camera)
    else:
        raise AttributeError("Pipeline does not expose a compatible get_outputs_for_camera method.")
    rgb = outputs["rgb"] if "rgb" in outputs else outputs["image"]
    rendered = {"rgb": rgb}
    for key in ("depth", "accumulation", "alpha"):
        if key in outputs:
            rendered[key] = outputs[key]
    return rendered


def render_view(pipeline: Any, camera: Any) -> Dict[str, Any]:
    """Render a single view and return a dict with rgb and optional aux outputs."""
    outputs = render_view_tensor(pipeline, camera)
    rendered = {"rgb": _to_numpy(outputs["rgb"])}
    for key in ("depth", "accumulation", "alpha"):
        if key in outputs:
            rendered[key] = _to_numpy(outputs[key])
    return rendered
