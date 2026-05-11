from dataclasses import dataclass
import json

@dataclass
class CameraConfig:
    camera_id: str
    model_path: str
    confidence_threshold: float
    persistence_frames: int
    max_track_history: int
    lane_polygon: list[list[int]]
    allowed_vector: list[float]
    uturn_zone: list[list[int]]
    uturn_angle_threshold: float
    its_callback_url: str


def load_camera_config(path: str) -> CameraConfig:
    with open(path, 'r') as f:
        data = json.load(f)
    
    return CameraConfig(**data)