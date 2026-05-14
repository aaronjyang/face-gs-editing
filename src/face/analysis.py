from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from src.face.roi import build_conservative_face_mask, conservative_face_mask_from_labels, load_sidecar_label_map
from src.face.types import FaceViewResult


def load_image_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


class MediaPipeFaceAnalyzer:
    def __init__(
        self,
        min_face_confidence: float = 0.5,
        mask_mode: str = "union",
        mask_dilation_radius: int = 4,
    ):
        import mediapipe as mp

        self._mp = mp
        self._min_face_confidence = float(min_face_confidence)
        self._mask_mode = str(mask_mode)
        self._mask_dilation_radius = int(mask_dilation_radius)
        self._detector = mp.solutions.face_detection.FaceDetection(
            model_selection=1,
            min_detection_confidence=self._min_face_confidence,
        )
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=self._min_face_confidence,
        )

    def close(self) -> None:
        self._detector.close()
        self._mesh.close()

    def _bbox_from_detection(self, detection: Any, width: int, height: int) -> List[int]:
        rel_box = detection.location_data.relative_bounding_box
        x0 = max(int(rel_box.xmin * width), 0)
        y0 = max(int(rel_box.ymin * height), 0)
        x1 = min(int((rel_box.xmin + rel_box.width) * width), width - 1)
        y1 = min(int((rel_box.ymin + rel_box.height) * height), height - 1)
        return [x0, y0, x1, y1]

    def _landmarks_from_result(self, mesh_result: Any, width: int, height: int) -> List[List[float]]:
        if not mesh_result.multi_face_landmarks:
            return []
        face_landmarks = mesh_result.multi_face_landmarks[0]
        return [[float(lm.x * width), float(lm.y * height)] for lm in face_landmarks.landmark]

    def _mask_source_name(self, has_semantic_mask: bool) -> str:
        if self._mask_mode == "landmarks":
            return "landmarks_dilated" if self._mask_dilation_radius > 0 else "landmarks"
        if self._mask_mode == "semantic_labels":
            if has_semantic_mask:
                return "semantic_labels_dilated" if self._mask_dilation_radius > 0 else "semantic_labels"
            return "landmarks_dilated" if self._mask_dilation_radius > 0 else "landmarks"
        if has_semantic_mask:
            return "labels_union_landmarks_dilated" if self._mask_dilation_radius > 0 else "labels_union_landmarks"
        return "landmarks_dilated" if self._mask_dilation_radius > 0 else "landmarks"

    def analyze(self, image: np.ndarray, image_idx: int, source_name: str, raw_image_path: Path, camera_id: Optional[str]) -> Dict[str, Any]:
        height, width = int(image.shape[0]), int(image.shape[1])
        detection_result = self._detector.process(image)
        detections = detection_result.detections or []
        if len(detections) != 1:
            note = "no_face_detected" if not detections else "multiple_faces_detected"
            return {
                "view_result": FaceViewResult(
                    image_idx=image_idx,
                    source_name=source_name,
                    raw_image_path=raw_image_path,
                    camera_id=camera_id,
                    valid_face_view=False,
                    face_confidence=0.0,
                    bbox_xyxy=None,
                    notes=note,
                ),
                "mask": np.zeros((height, width), dtype=np.uint8),
            }

        detection = detections[0]
        confidence = float(detection.score[0]) if detection.score else 0.0
        mesh_result = self._mesh.process(image)
        landmarks = self._landmarks_from_result(mesh_result, width, height)
        if not landmarks:
            return {
                "view_result": FaceViewResult(
                    image_idx=image_idx,
                    source_name=source_name,
                    raw_image_path=raw_image_path,
                    camera_id=camera_id,
                    valid_face_view=False,
                    face_confidence=confidence,
                    bbox_xyxy=None,
                    notes="missing_face_mesh",
                ),
                "mask": np.zeros((height, width), dtype=np.uint8),
            }

        label_map = load_sidecar_label_map(raw_image_path)
        has_semantic_mask = bool(label_map is not None and int(conservative_face_mask_from_labels(label_map).sum()) > 0)
        mask = build_conservative_face_mask(
            image.shape[:2],
            landmarks,
            label_map=label_map,
            mask_mode=self._mask_mode,
            dilation_radius=self._mask_dilation_radius,
        )
        bbox_xyxy = self._bbox_from_detection(detection, width, height)
        valid_face_view = confidence >= self._min_face_confidence and int(mask.sum()) > 0

        return {
            "view_result": FaceViewResult(
                image_idx=image_idx,
                source_name=source_name,
                raw_image_path=raw_image_path,
                camera_id=camera_id,
                valid_face_view=valid_face_view,
                face_confidence=confidence,
                bbox_xyxy=bbox_xyxy,
                landmarks=landmarks,
                face_pixel_count=int(mask.sum()),
                mask_source=self._mask_source_name(has_semantic_mask),
                notes="" if valid_face_view else "low_confidence_or_empty_mask",
            ),
            "mask": mask,
        }

