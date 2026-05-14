"""Single-owner sequential UV deposition runtime.

The public surface is intentionally tiny: one function that runs a
hand-written ``EditSpec`` JSON end-to-end, and a few diagnostics helpers.
All heavy imports (diffusers, torch) are routed through lazy attribute
access so CPU-only callers (tests, dataset tools) can import this
package cheaply.
"""
from src.editing.runtime.run_tracker import (
    DEFAULT_REPORT_ROOT,
    RunRecord,
    filter_records,
    load_records,
    record_run,
    summarize_runs,
)


__all__ = [
    "run_edit_spec",
    "DEFAULT_REPORT_ROOT",
    "RunRecord",
    "filter_records",
    "load_records",
    "record_run",
    "summarize_runs",
]


def __getattr__(name):  # type: ignore[no-untyped-def]
    if name == "run_edit_spec":
        from src.editing.runtime.pipeline import run_edit_spec as _fn

        return _fn
    raise AttributeError(f"module 'src.editing.runtime' has no attribute {name!r}")
