"""Lightweight run/job tracker for face-aware editing experiments.

Each record describes one Slurm job (or local run) and points at the
artifacts it produced. Records live under a central report directory
(``artifacts/uv_run_reports/`` by default) as JSONL plus a tiny
``index.json`` so a one-line ``tail`` shows the most recent runs and so
``summarize_runs`` can produce per-editor rollups without walking the whole
artifact tree.

The tracker is intentionally append-only and tolerates missing summary
files: jobs that died half-way still get an entry that links to their
output directory and, if present, to the partial ``stats.json``.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

DEFAULT_REPORT_ROOT = Path("artifacts/uv_run_reports")
RECORDS_FILENAME = "records.jsonl"
INDEX_FILENAME = "index.json"


@dataclass
class RunRecord:
    """One entry in the run tracker.

    Fields are intentionally permissive so the same shape can describe
    local and cluster edit runs.
    """

    kind: str
    slurm_job_id: str
    instruction: str
    outdir: str
    editor_backend: str
    train_tag: str
    timestamp: float = field(default_factory=time.time)
    summary_path: Optional[str] = None
    summary: Optional[Dict[str, Any]] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _stats_or_summary(outdir: Path) -> tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """Return the most informative JSON we can find inside ``outdir``."""
    candidates = ("stats.json", "summary.json")
    for name in candidates:
        candidate = outdir / name
        if candidate.exists():
            try:
                return candidate, json.loads(candidate.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                return candidate, None
    return None, None


def record_run(
    *,
    kind: str,
    slurm_job_id: str,
    instruction: str,
    outdir: Path,
    editor_backend: str,
    train_tag: str,
    report_root: Path = DEFAULT_REPORT_ROOT,
    extra: Optional[Dict[str, Any]] = None,
) -> RunRecord:
    """Append a record describing one run to the tracker.

    Returns the record so callers can inspect it (e.g. for unit tests).
    Never raises on missing summary files; the record simply omits them.
    """
    outdir = Path(outdir).resolve()
    report_root = Path(report_root)
    report_root.mkdir(parents=True, exist_ok=True)

    summary_path, summary = _stats_or_summary(outdir)
    record = RunRecord(
        kind=kind,
        slurm_job_id=str(slurm_job_id),
        instruction=instruction,
        outdir=str(outdir),
        editor_backend=editor_backend,
        train_tag=train_tag,
        summary_path=str(summary_path) if summary_path else None,
        summary=summary,
        extra=dict(extra or {}),
    )

    records_path = report_root / RECORDS_FILENAME
    payload = json.dumps(asdict(record), sort_keys=True)
    with records_path.open("a", encoding="utf-8") as f:
        f.write(payload + "\n")

    _refresh_index(report_root)
    return record


def _refresh_index(report_root: Path) -> None:
    records = list(load_records(report_root))
    index = {
        "total_runs": len(records),
        "kinds": sorted({r.get("kind", "<unknown>") for r in records}),
        "editor_backends": sorted({r.get("editor_backend", "<unknown>") for r in records}),
        "latest_timestamps": [r.get("timestamp") for r in records[-5:] if r.get("timestamp") is not None],
    }
    (report_root / INDEX_FILENAME).write_text(
        json.dumps(index, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_records(report_root: Path = DEFAULT_REPORT_ROOT) -> List[Dict[str, Any]]:
    records_path = Path(report_root) / RECORDS_FILENAME
    if not records_path.exists():
        return []
    out: List[Dict[str, Any]] = []
    for line in records_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def filter_records(
    records: Iterable[Dict[str, Any]],
    kind: Optional[str] = None,
    editor_backend: Optional[str] = None,
    train_tag: Optional[str] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in records:
        if kind is not None and r.get("kind") != kind:
            continue
        if editor_backend is not None and r.get("editor_backend") != editor_backend:
            continue
        if train_tag is not None and r.get("train_tag") != train_tag:
            continue
        out.append(r)
    return out


def summarize_runs(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Return small per-editor rollup."""
    by_backend: Dict[str, Dict[str, Any]] = {}
    for r in records:
        backend = r.get("editor_backend", "<unknown>")
        bucket = by_backend.setdefault(
            backend,
            {"runs": 0, "kinds": set(), "train_tags": set(), "outdirs": []},
        )
        bucket["runs"] += 1
        bucket["kinds"].add(r.get("kind", "<unknown>"))
        bucket["train_tags"].add(r.get("train_tag", "<unknown>"))
        bucket["outdirs"].append(r.get("outdir"))
    return {
        backend: {
            "runs": bucket["runs"],
            "kinds": sorted(bucket["kinds"]),
            "train_tags": sorted(bucket["train_tags"]),
            "outdirs": list(bucket["outdirs"]),
        }
        for backend, bucket in by_backend.items()
    }
