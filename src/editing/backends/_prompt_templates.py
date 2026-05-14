"""Region-aware prompt amplification.

When ``EditSpec.prompt_amplify`` is True (the default), the diffusion
helpers append a small region-specific positive suffix and a paired
negative suffix to whatever the user wrote. The user's prompt is left
intact; the suffix only adds material that consistently improves
realism for that region/mode.

The IP2P branch additionally rewrites the user's declarative prompt
into the *imperative* form InstructPix2Pix was trained on. This is
required: the IP2P training distribution (Brooks et al., CVPR 2023,
arXiv:2211.09800) consists of instruction pairs like
"Add a red clown nose" rather than declarative captions, so declarative
phrasings underfire the model. See the per-region templates below.

The mapping is intentionally narrow: regions we ship specs for, modes
that benefit from the hint (img2img more than inpaint, because img2img
is more sensitive to fine prompt steering). Unknown ``(region, mode)``
combinations fall back to a generic photorealism suffix that is
neutral for any face edit.

References (see ``THIRD_PARTY_NOTICES.md``):
- InstructPix2Pix (Brooks et al., CVPR 2023) - imperative prompt distribution.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple


_SUFFIXES: Dict[Tuple[str, str], Tuple[str, str]] = {
    # Full face / clown makeup
    ("face", "img2img"): (
        "photorealistic clown makeup, white face paint, red nose, red lips, "
        "defined eye makeup, crisp face-paint edges, natural skin detail under makeup, "
        "highly detailed portrait",
        "blurry, patchy makeup, smeared paint, low contrast, double features, "
        "plastic skin, waxy skin, deformed face",
    ),
    ("face", "inpaint"): (
        "photorealistic clown makeup, clean face paint, vivid but natural texture, "
        "sharp details",
        "blurry, washed out, patchy paint, low contrast, deformed face",
    ),
    # Lips
    ("lips", "img2img"): (
        "photorealistic, glossy lips, pigmented vermilion, sharp lip border, "
        "smooth gradient, highly detailed, natural skin around",
        "matte skin, washed out, blurry, smudged, low contrast, double lips, "
        "deformed mouth",
    ),
    ("lips", "inpaint"): (
        "photorealistic lips, pigmented color, defined cupid's bow, "
        "high detail, natural texture",
        "blurred, smudged, washed out, low contrast",
    ),
    # Nose
    ("nose", "img2img"): (
        "photorealistic, vivid clown nose, glossy red ball, even lighting, "
        "sharp nose tip, natural skin around",
        "blurry, low contrast, washed out, deformed nose, extra nose",
    ),
    ("nose", "inpaint"): (
        "photorealistic nose, vivid color, even illumination",
        "blurry, washed out, low contrast",
    ),
    # Cheeks
    ("cheeks", "img2img"): (
        "photorealistic, soft rosy blush on cheekbones, natural skin texture, "
        "subtle gradient, healthy glow",
        "harsh edges, painted-on look, blotchy, oversaturated, low contrast",
    ),
    ("cheeks", "inpaint"): (
        "soft rosy blush, natural skin, smooth gradient",
        "harsh edges, blotchy, washed out",
    ),
    # Brows
    ("brows", "img2img"): (
        "photorealistic, full bold eyebrows, defined hair strands, "
        "natural arch, sharp brow border",
        "blurry, smudged, sparse hair, washed out, low contrast",
    ),
    ("brows", "inpaint"): (
        "photorealistic eyebrows, defined hair, natural arch",
        "blurry, smudged, sparse",
    ),
    # Iris
    ("iris", "img2img"): (
        "photorealistic, sharp iris, vivid color, detailed limbal ring, "
        "natural pupil",
        "blurry, low contrast, monocoloured, no detail, washed out",
    ),
    # Pupil
    ("pupil", "img2img"): (
        "photorealistic, dark sharp pupil, defined boundary, natural eye",
        "blurry, low contrast, oversized pupil",
    ),
}


# IP2P / ControlNet-IP2P templates.
#
# InstructPix2Pix is *instruction-tuned* (Brooks et al., 2023): training
# pairs use imperative verbs like "Add a clown nose" / "Give him red
# lipstick" / "Apply blush". Declarative prompts ("bright red lipstick
# on the lips") under-fire the model, which is the dominant reason our
# 02_ip2p slot was producing barely-visible edits in the first dozen.
#
# For every region we know, we emit an imperative *prefix* that rewrites
# the user's declarative prompt into a form the model expects. We keep
# the user's words too (joined as "PREFIX. user_prompt") so any
# additional modifiers in the user prompt still apply.
_IP2P_TEMPLATES: Dict[str, Tuple[str, str]] = {
    "face": (
        "Turn him into a clown with white face paint, a red clown nose, red lips, and clear clown eye makeup",
        "blurry, low contrast, washed out, plastic skin, smeared makeup, deformed face",
    ),
    "lips": (
        "Apply bold lipstick to her lips",
        "blurry, smudged, washed out, low contrast",
    ),
    "nose": (
        "Add a shiny clown nose to the tip of his nose",
        "blurry, washed out, low contrast, deformed nose",
    ),
    "cheeks": (
        "Apply soft blush to her cheeks",
        "harsh edges, blotchy, painted-on, washed out",
    ),
    "brows": (
        "Make his eyebrows bold and well-defined",
        "blurry, smudged, sparse",
    ),
    "iris": (
        "Change the iris color",
        "blurry, low contrast, monocoloured",
    ),
    "pupil": (
        "Make the pupil sharp and dark",
        "blurry, oversized pupil",
    ),
}


_IP2P_GENERIC: Tuple[str, str] = (
    "Edit the face accordingly",
    "blurry, low contrast, washed out, plastic skin",
)


_GENERIC_FALLBACK: Tuple[str, str] = (
    "photorealistic, sharp, natural face skin, highly detailed",
    "blurry, low contrast, washed out, plastic skin, waxy skin, smudged",
)

_FACE_HAIR_SUFFIX: Tuple[str, str] = (
    "photorealistic facial hair, natural dark hair strands, realistic skin texture, sharp portrait",
    "clown makeup, white face paint, red nose, red lips, smeared paint, plastic skin, waxy skin",
)


def _is_clown_face_prompt(prompt: str) -> bool:
    text = str(prompt).lower()
    return any(
        phrase in text
        for phrase in (
            "clown",
            "white face paint",
            "face paint",
            "red clown nose",
            "clown makeup",
        )
    )


def _is_facial_hair_prompt(prompt: str) -> bool:
    text = str(prompt).lower()
    return any(
        word in text
        for word in (
            "mustache",
            "moustache",
            "beard",
            "goatee",
            "stubble",
            "facial hair",
        )
    )


def amplify(
    prompt: str,
    *,
    region: str,
    mode: str,
    enable: bool = True,
) -> Tuple[str, str]:
    """Return ``(positive_prompt, negative_suffix)``.

    Args:
        prompt: user-supplied positive prompt (left intact).
        region: e.g. ``"lips"``.
        mode: ``"img2img"`` or ``"inpaint"``.
        enable: when False, returns ``(prompt, "")`` unchanged.

    The negative suffix is *added* on top of the helper's hardcoded
    ``DEFAULT_NEGATIVE_PROMPT``; helpers concatenate them at call site.
    """
    if not enable:
        return prompt, ""
    region = str(region).strip().lower()
    if region in {"face_inclusive", "full_face", "skin"}:
        region = "face"
    if mode == "ip2p":
        # IP2P is instruction-tuned; rewrite to imperative form. We
        # prepend the imperative and keep the user's declarative phrase
        # as a clarifier so any specific modifiers (color, style, etc.)
        # are not lost.
        if region == "face" and _is_facial_hair_prompt(prompt):
            prefix, neg_suffix = (
                "Add realistic dark facial hair only above the upper lip",
                "clown makeup, white face paint, red nose, red lips, blurry, low contrast, plastic skin",
            )
        elif region == "face" and not _is_clown_face_prompt(prompt):
            prefix, neg_suffix = _IP2P_GENERIC
        else:
            prefix, neg_suffix = _IP2P_TEMPLATES.get(region, _IP2P_GENERIC)
        positive = f"{prefix}. {prompt.strip()}"
        return positive, neg_suffix

    if region == "face" and _is_facial_hair_prompt(prompt):
        pos_suffix, neg_suffix = _FACE_HAIR_SUFFIX
    elif region == "face" and not _is_clown_face_prompt(prompt):
        pos_suffix, neg_suffix = _GENERIC_FALLBACK
    else:
        pos_suffix, neg_suffix = _SUFFIXES.get((region, mode), _GENERIC_FALLBACK)
    if pos_suffix:
        positive = f"{prompt.strip()}, {pos_suffix}"
    else:
        positive = prompt
    return positive, neg_suffix


def list_modes() -> Tuple[str, ...]:
    """Stable ordering of supported modes for diagnostics."""
    return ("img2img", "inpaint", "ip2p")
