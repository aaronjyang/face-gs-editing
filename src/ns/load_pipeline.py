from pathlib import Path
from typing import Any


def _force_torch_load_weights_only_false() -> None:
    """Restore PyTorch <2.6 default of `weights_only=False` for `torch.load`.

    Nerfstudio's splatfacto checkpoints contain numpy scalars/arrays that are
    not in PyTorch 2.6's default safe-globals allowlist, which causes
    `_pickle.UnpicklingError` during `eval_load_checkpoint`. The checkpoints we
    load here are produced by our own training runs and stored on local
    filesystem, so the trust assumption holds. We patch `torch.load` to opt
    back into the legacy default unless the caller is already explicit.
    """
    import torch

    if getattr(torch.load, "_facegs_weights_only_patched", False):
        return

    original_load = torch.load

    def _patched_load(*args: Any, **kwargs: Any) -> Any:
        if "weights_only" not in kwargs:
            kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    _patched_load._facegs_weights_only_patched = True  # type: ignore[attr-defined]
    torch.load = _patched_load  # type: ignore[assignment]


def load_ns_pipeline(config_path: str) -> Any:
    """Load a trained Nerfstudio pipeline from a config.yml path."""
    config = Path(config_path).expanduser().resolve()
    if not config.exists():
        raise FileNotFoundError(f"Nerfstudio config does not exist: {config}")

    _force_torch_load_weights_only_false()

    from nerfstudio.utils.eval_utils import eval_setup

    try:
        result = eval_setup(config, test_mode="inference")
    except TypeError:
        result = eval_setup(config)

    if isinstance(result, (tuple, list)) and len(result) >= 2:
        return result[1]
    return result.pipeline
