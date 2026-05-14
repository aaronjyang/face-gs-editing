"""Aggregate per-view edit metrics into a single run-level summary.

The orchestrator produces three buckets of per-view stats: ``after_writeback``
metrics, ``refined`` metrics, and projected-target ``coverage_stats``.
This module turns those into the small dictionaries the run ``stats.json``
embeds. Splitting the logic out keeps the orchestrator focused on
sequencing and lets the same summary live next to benchmark tooling.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from src.face.evaluation import aggregate_edit_metrics


def aggregate_edit_strength(
    after_writeback_stats: List[Dict[str, Any]],
    refined_stats: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate edit metrics across views before/after refinement."""
    summary: Dict[str, Any] = {}
    if after_writeback_stats:
        summary["after_writeback"] = aggregate_edit_metrics(after_writeback_stats)
    if refined_stats:
        summary["refined"] = aggregate_edit_metrics(refined_stats)
    return summary


def aggregate_target_coverage(
    per_view_payload: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Pull projected-target coverage stats out of per-view payloads.

    Returns mean/min coverage fractions and total pixel counts so the
    summary surfaces both how much of the target survived projection and
    how much of it was trustworthy enough to supervise.
    """
    summary: Dict[str, Any] = {}
    coverage_vals: List[float] = []
    supervision_vals: List[float] = []
    valid_px_vals: List[int] = []
    raw_px_vals: List[int] = []
    for payload in per_view_payload.values():
        stats_entry = payload.get("target_coverage") or {}
        if "valid_target_coverage_frac" in stats_entry:
            coverage_vals.append(float(stats_entry["valid_target_coverage_frac"]))
        if "supervision_face_coverage_frac" in stats_entry:
            supervision_vals.append(float(stats_entry["supervision_face_coverage_frac"]))
        if "valid_target_pixels" in stats_entry:
            valid_px_vals.append(int(stats_entry["valid_target_pixels"]))
        if "raw_target_pixels" in stats_entry:
            raw_px_vals.append(int(stats_entry["raw_target_pixels"]))
    if coverage_vals:
        summary["mean_valid_target_coverage_frac"] = float(np.mean(coverage_vals))
        summary["min_valid_target_coverage_frac"] = float(np.min(coverage_vals))
    if supervision_vals:
        summary["mean_supervision_face_coverage_frac"] = float(np.mean(supervision_vals))
    if valid_px_vals:
        summary["total_valid_target_pixels"] = int(sum(valid_px_vals))
    if raw_px_vals:
        summary["total_raw_target_pixels"] = int(sum(raw_px_vals))
    return summary
