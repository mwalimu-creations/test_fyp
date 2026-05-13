from pydantic import BaseModel, Field


class FrameRequest(BaseModel):
    frame_id: str
    image: str = Field(..., description='Base64-encoded JPEG image')


class DetectionOut(BaseModel):
    detection_id: str
    violation_type: str
    confidence: float


class FrameResponse(BaseModel):
    frame_id: str
    detections: list[DetectionOut]
