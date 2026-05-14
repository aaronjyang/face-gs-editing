from typing import Any

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def load_gaussian_centers(model_or_pipeline: Any) -> np.ndarray:
    model = getattr(model_or_pipeline, "model", model_or_pipeline)
    gauss_params = getattr(model, "gauss_params", None)
    if isinstance(gauss_params, dict):
        for key in ("means", "xyz", "positions", "centers"):
            if key in gauss_params:
                return _to_numpy(gauss_params[key]).astype(np.float32)

    for attr_name in ("means", "xyz", "positions", "centers"):
        if hasattr(model, attr_name):
            return _to_numpy(getattr(model, attr_name)).astype(np.float32)

    raise AttributeError("Unable to locate Gaussian centers on the Nerfstudio model.")
