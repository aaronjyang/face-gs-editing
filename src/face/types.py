from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


@dataclass(frozen=True)
class FaceSceneManifest:
    dataset: str
    subject_id: str
    capture_id: str
    frame_id: Optional[str]
    camera_ids: List[str]
    raw_image_root: Path
    image_filenames: List[str]
    mesh_path: Optional[Path]
    notes: str = ""


@dataclass
class FaceViewResult:
    image_idx: int
    source_name: str
    raw_image_path: Path
    camera_id: Optional[str]
    valid_face_view: bool
    face_confidence: float
    bbox_xyxy: Optional[List[int]]
    landmarks: List[List[float]] = field(default_factory=list)
    face_pixel_count: int = 0
    mask_source: str = "landmarks"
    gaussian_face_hits: int = 0
    gaussian_visible_hits: int = 0
    notes: str = ""
    mask_path: Optional[str] = None
    landmarks_path: Optional[str] = None
    overlay_path: Optional[str] = None
    crop_path: Optional[str] = None


@dataclass(frozen=True)
class ProjectedGaussian:
    gaussian_id: int
    pixel_xy: List[float]
    depth: float
    reference_depth: Optional[float]
    in_frame: bool
    positive_depth: bool
    depth_consistent: bool


@dataclass(frozen=True)
class GaussianVoteStats:
    gaussian_id: int
    face_hits: int
    visible_hits: int
    face_ratio: float
    selected: bool


@dataclass(frozen=True)
class CanonicalAnchor:
    view_index: int
    image_idx: int
    view_key: str
    camera_id: Optional[str]
    raw_image_path: Path
    bbox_xyxy: Optional[List[int]]
    score: float
    score_terms: Dict[str, float]


@dataclass(frozen=True)
class CanonicalGaussianRecord:
    gaussian_id: int
    position_xyz: List[float]
    canonical_uv: Optional[List[float]]
    canonical_depth: Optional[float]
    canonical_visible: bool
    canonical_color: List[float]
    support_count: int
    support_view_keys: List[str]
    per_view_uv: Dict[str, Optional[List[float]]]
    per_view_visible: Dict[str, bool]
    per_view_inside_mask: Dict[str, bool]
    canonical_backend: str = "unknown"
    canonical_weight: float = 0.0
    canonical_source_views: List[str] = field(default_factory=list)
    canonical_support_confidence: float = 0.0
    region_membership: Dict[str, float] = field(default_factory=dict)
    mesh_face_index: Optional[int] = None
    mesh_barycentric: Optional[List[float]] = None
    canonical_radius_px: Optional[float] = None
    canonical_conic: Optional[List[float]] = None
    canonical_opacity: Optional[float] = None
