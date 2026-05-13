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
    track_id: str
    class_name: str
    source: str
    bbox: BBox
    confidence: float

@dataclass
class TrackData:
    track_id: str
    class_name: str
    bbox: BBox
    confidence: float
    points: list[Point] = field(default_factory=list)
    bboxes: list[BBox] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)

@dataclass
class ViolationEvent:
    camera_id: str
    frame_id: str
    track_id: int
    violation_type: str
    confidence: float
    timestamp: str 
    bbox: BBox
    evidence: dict[str, Any]