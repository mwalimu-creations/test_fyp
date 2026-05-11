from dataclasses import dataclass, field
from typing import Any
import numpy as np

BBox = tuple[int, int, int, int]
Point = tuple[float, float]

@dataclass
class FramePacket:
    camera_id: str
    frame_id: str
    timestamp: str
    frame: np.ndarray

@dataclass
class TrackedObject:
    track_id: int
    class_name: str
    bbox: BBox
    confidence: float

@dataclass
class TrackData:
    track_id: int
    class_name: str
    bbox: BBox
    confidence: float
    points: list[Point] = field(default_factory=list)
    bboxes: list[BBox] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=list)

@dataclass
class ViolationEvent:
    frame_id: int
    timestamp: str
    track_id: int
    violation_type: str
    confidence: float
    bbox: BBox
    evidence: dict[str, Any]