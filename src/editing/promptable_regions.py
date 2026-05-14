from __future__ import annotations

from typing import Any, List, Mapping, Optional, Sequence


RELAXED_PROMPT_PEAK_FLOOR: float = 0.15


def _coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def select_promptable_regions(
    available_regions: Sequence[str],
    gate_stats: Mapping[str, Any],
) -> List[str]:
    """Return the subset of regions worth surfacing to the prompt compiler.

    Selection is binary-mask first. After the editability hard/soft decoupling,
    ``gate_stats`` carries ``<region>_hard_sum``: the count of texels in the
    binary hard editability mask. A region passes if its hard mask has support
    above the gate's ``area_floor``. This is the same predicate the build-time
    sanity gate uses, so the prompt compiler is no longer disagreeing with the
    builder.

    For back-compat with bundles built before the hard channel existed, fall
    back to the older soft-peak / soft-sum heuristic when ``<region>_hard_sum``
    is absent.
    """
    regions = list(dict.fromkeys(str(region) for region in available_regions))
    if not gate_stats:
        return regions

    area_floor = _coerce_float(gate_stats.get("area_floor")) or 0.0
    relaxed_sum_floor = max(area_floor, 1.0)
    passing: List[str] = []
    for region in regions:
        hard_sum = _coerce_int(gate_stats.get(f"{region}_hard_sum"))
        if hard_sum is not None:
            if float(hard_sum) >= max(area_floor, 1.0):
                passing.append(region)
            continue

        peak = _coerce_float(gate_stats.get(f"{region}_max"))
        count = _coerce_int(gate_stats.get(f"{region}_count_above_0p5"))
        total = _coerce_float(gate_stats.get(f"{region}_sum"))
        if peak is None and count is None and total is None:
            passing.append(region)
            continue

        hard_pass = (peak or 0.0) >= 0.5 and (count or 0) > 0
        soft_pass = (
            (peak or 0.0) >= RELAXED_PROMPT_PEAK_FLOOR
            and (total or 0.0) >= relaxed_sum_floor
        )
        if hard_pass or soft_pass:
            passing.append(region)

    if "preserve" in regions and "preserve" not in passing:
        passing.append("preserve")
    return passing or regions
