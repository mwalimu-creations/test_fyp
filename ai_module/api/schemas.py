from pydantic import BaseModel
from typing import Any

class ViolationOut(BaseModel):
    camera_id: str
    frame_id: str
    timestamp: str
    track_id: int
    type: str
    confidence: float
    bbox: list[int]
    evidence: dict[str, Any]


class AnomalyResponse(BaseModel):
    anomaly_detected: bool
    violations: list[ViolationOut]