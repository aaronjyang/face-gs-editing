from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional


def _search_int(text: str, key: str) -> Optional[int]:
    match = re.search(rf"^\s*{re.escape(key)}:\s*(\d+)\s*$", text, flags=re.MULTILINE)
    if match is None:
        return None
    return int(match.group(1))


def _search_str(text: str, key: str) -> Optional[str]:
    match = re.search(rf"^\s*{re.escape(key)}:\s*['\"]?([^'\"\n]+)", text, flags=re.MULTILINE)
    if match is None:
        return None
    return match.group(1).strip()


def summarize_training_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    summary: Dict[str, Any] = {
        "config_path": str(path),
        "config_exists": path.exists(),
    }
    if not path.exists():
        return summary

    text = path.read_text(encoding="utf-8", errors="ignore")
    summary.update(
        {
            "train_tag": path.parent.name,
            "method_name": _search_str(text, "method_name"),
            "experiment_name": _search_str(text, "experiment_name"),
            "max_num_iterations": _search_int(text, "max_num_iterations"),
            "steps_per_save": _search_int(text, "steps_per_save"),
            "steps_per_eval_batch": _search_int(text, "steps_per_eval_batch"),
            "config_mtime_unix": int(path.stat().st_mtime),
        }
    )
    return summary
