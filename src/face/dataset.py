import json
from pathlib import Path
from typing import Any, Dict, List

from src.face.types import FaceSceneManifest


SUPPORTED_DATASETS = {"nersemble_v2"}


def _normalize_dataset_name(name: str) -> str:
    normalized = name.strip().lower().replace("-", "_")
    aliases = {
        "nersemble": "nersemble_v2",
        "nersemble_v2": "nersemble_v2",
        "nersemblev2": "nersemble_v2",
    }
    if normalized not in aliases:
        raise ValueError(f"Unsupported dataset '{name}'. Expected one of {sorted(SUPPORTED_DATASETS)}.")
    return aliases[normalized]


def load_face_scene_manifest(path: Path) -> FaceSceneManifest:
    manifest_path = Path(path).expanduser().resolve()
    with manifest_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    dataset = _normalize_dataset_name(raw["dataset"])
    raw_image_root = Path(raw["raw_image_root"]).expanduser()
    if not raw_image_root.is_absolute():
        raw_image_root = (manifest_path.parent / raw_image_root).resolve()

    mesh_path = raw.get("mesh_path")
    if mesh_path:
        mesh_path = Path(mesh_path).expanduser()
        if not mesh_path.is_absolute():
            mesh_path = (manifest_path.parent / mesh_path).resolve()
    else:
        mesh_path = None

    camera_ids = list(raw["camera_ids"])
    image_filenames = list(raw["image_filenames"])
    if len(camera_ids) != len(image_filenames):
        raise ValueError("scene manifest requires camera_ids and image_filenames to have the same length.")

    return FaceSceneManifest(
        dataset=dataset,
        subject_id=str(raw["subject_id"]),
        capture_id=str(raw["capture_id"]),
        frame_id=raw.get("frame_id"),
        camera_ids=camera_ids,
        raw_image_root=raw_image_root,
        image_filenames=image_filenames,
        mesh_path=mesh_path,
        notes=str(raw.get("notes", "")),
    )


def _manifest_records(manifest: FaceSceneManifest) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for idx, image_filename in enumerate(manifest.image_filenames):
        rel_path = Path(image_filename)
        records.append(
            {
                "manifest_idx": idx,
                "basename": rel_path.name,
                "relative_path": rel_path,
                "camera_id": manifest.camera_ids[idx],
            }
        )
    return records


def match_manifest_to_dataset_views(camera_entries: List[Dict[str, Any]], manifest: FaceSceneManifest) -> List[Dict[str, Any]]:
    records = _manifest_records(manifest)
    by_basename = {record["basename"]: record for record in records}
    basename_unique = len(by_basename) == len(records)

    matched: List[Dict[str, Any]] = []
    if basename_unique:
        can_match_by_name = True
        for entry in camera_entries:
            source_name = entry.get("source_name")
            if source_name not in by_basename:
                can_match_by_name = False
                break
        if can_match_by_name:
            for entry in camera_entries:
                record = by_basename[entry["source_name"]]
                matched.append(
                    {
                        **entry,
                        "camera_id": record["camera_id"],
                        "raw_image_path": str((manifest.raw_image_root / record["relative_path"]).resolve()),
                    }
                )
            return matched

    if len(camera_entries) != len(records):
        raise ValueError(
            "Unable to align scene manifest to dataset views. Provide unique image filenames or equal-length ordered lists."
        )

    for entry, record in zip(camera_entries, records):
        matched.append(
            {
                **entry,
                "camera_id": record["camera_id"],
                "raw_image_path": str((manifest.raw_image_root / record["relative_path"]).resolve()),
            }
        )
    return matched
