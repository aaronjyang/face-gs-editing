"""Edit-intent dispatcher (Tier 3b).

The user signals the high-level *intent* of an edit through
:attr:`EditSpec.edit_intent`. The dispatcher translates that intent
into a concrete set of EditSpec field overrides so we don't have to
remember the right combination of refiner / densify / backend knobs
for each prompt type.

Three intents are supported:

* ``"recolor"`` (default): single-shot bake. The dispatcher leaves the
  spec essentially unchanged so the production path stays on the
  full-context masked ControlNet-depth/img2img backend instead of the
  sticker-prone IP2P diagnostic path.

* ``"additive"``: prompt asks to add a 3D feature (clown nose, beard,
  glasses). Existing Gaussians on the target region are usually too
  sparse to represent the new geometry by recoloring alone, so the
  dispatcher:
    - bumps ``n_anchors`` (default 4) to give the one-owner deposition
      path enough coverage;
    - does not auto-enable refiner/densify. Additive geometry is gated
      behind a clean 2D-to-3D makeup bake because densifying from a
      sticker-like edit amplifies the failure.

* ``"delete"``: prompt asks to remove a feature ("erase the beard").
  The dispatcher prefers the ControlNet-Inpaint-SD15 backend (GE's
  "Delete" mode equivalent) which is what the IPaint-+ -1 fill recipe
  is designed for.

The dispatcher is **opt-in**: it returns a NEW EditSpec rather than
mutating the input, and only applies overrides that the caller hasn't
already pinned to a non-default value. That way explicit user knobs in
the JSON spec are always respected.
"""
from __future__ import annotations

from dataclasses import fields, replace
from typing import Any, Dict

from src.editing.edit_spec import (
    EditSpec,
    VALID_EDIT_INTENTS,
)


def _is_default(spec: EditSpec, name: str) -> bool:
    """Return True iff ``spec.<name>`` equals the field's declared default."""
    for f in fields(spec):
        if f.name != name:
            continue
        # ``default`` may be ``MISSING`` for required fields; in that
        # case treat the user value as non-default.
        from dataclasses import MISSING  # noqa: PLC0415

        if f.default is MISSING:
            return False
        return getattr(spec, name) == f.default
    raise AttributeError(f"EditSpec has no field {name!r}")


_REFINER_INCOMPATIBLE_BACKENDS = ("ip2p_single_view",)


def _overrides_for_additive(spec: EditSpec) -> Dict[str, Any]:
    """Compute the additive-intent override dict.

    Each entry is only applied when the corresponding spec field is at
    its declared default; user-pinned values are preserved. Additionally,
    we never enable the refiner on top of an editor_mode that EditSpec's
    validator considers incompatible (e.g. ip2p_single_view), so a user
    pin doesn't push us into an invalid state.
    """
    overrides: Dict[str, Any] = {}
    if _is_default(spec, "n_anchors"):
        overrides["n_anchors"] = 4
    return overrides


def _overrides_for_delete(spec: EditSpec) -> Dict[str, Any]:
    """Compute the delete-intent override dict."""
    overrides: Dict[str, Any] = {}
    if _is_default(spec, "editor_mode"):
        overrides["editor_mode"] = "anchor_view_controlnet_inpaint_sd15"
    # Delete prompts often want a softer mask edge; honour user pin.
    if _is_default(spec, "mask_dilate_px"):
        overrides["mask_dilate_px"] = 4
    return overrides


def _overrides_for_recolor(spec: EditSpec) -> Dict[str, Any]:
    """Compute the recolor-intent override dict.

    We deliberately do nothing aggressive here. The current production
    default is the full-context masked ControlNet-depth/img2img path;
    ControlNet-IP2P remains a diagnostic backend because latest runs
    showed it behaves like an overlay.
    """
    return {}


_INTENT_TO_OVERRIDES = {
    "recolor": _overrides_for_recolor,
    "additive": _overrides_for_additive,
    "delete": _overrides_for_delete,
}


def tune_spec_for_intent(spec: EditSpec) -> EditSpec:
    """Return a new EditSpec with intent-driven overrides applied.

    Idempotent: tuning an already-tuned spec is a no-op because the
    second call sees the field values as non-default and skips them.
    """
    if spec.edit_intent not in VALID_EDIT_INTENTS:
        raise ValueError(
            f"Unknown edit_intent {spec.edit_intent!r}; valid: {VALID_EDIT_INTENTS}."
        )
    overrides = _INTENT_TO_OVERRIDES[spec.edit_intent](spec)
    if not overrides:
        return spec
    return replace(spec, **overrides)


def explain_intent_overrides(spec: EditSpec) -> Dict[str, Any]:
    """Return a dict that lists, for each intent, the overrides we WOULD apply.

    Useful for stats.json so the run record shows what the dispatcher
    actually did (or would have done if the user had asked for the
    other intent). Always reports the input spec's intent first.
    """
    out: Dict[str, Any] = {"selected_intent": spec.edit_intent, "overrides": {}}
    for intent_name, fn in _INTENT_TO_OVERRIDES.items():
        # Build a clean spec with this intent so the heuristic functions
        # see fresh defaults; otherwise an upstream override leaks into
        # the explanation.
        synth = replace(spec, edit_intent=intent_name)
        out["overrides"][intent_name] = fn(synth)
    return out
