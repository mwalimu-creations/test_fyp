from ultralytics import YOLO
from core.types import TrackedObject

class ByteTracker:
    def __init__(self, model_path: str, confidence_threshold: float):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
    
    def track(self, frame) -> list[TrackedObject]:
        result = self.model.track(
            frame,
            tracker='bytetrack.yaml',
            persist=True,
            conf=self.confidence_threshold,
            verbose=False
        )[0]
    
        if result.boxes is None or result.boxes.id is None:
            return []
        
        objects: list[TrackedObject] = []

        for box in result.boxes:
            track_id = int(box.id[0].item())
            cls_id = int(box.cls[0].item())
            class_name = result.names[cls_id]
            confidence = float(box.conf[0].item())
            bbox = tuple(map(int, box.xyxy[0].toList()))

            objects.append(
                TrackedObject(
                    track_id=track_id,
                    class_name=class_name,
                    bbox=bbox,
                    confidence=confidence
                )
            )

            return objects