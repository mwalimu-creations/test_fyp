from ultralytics import YOLO
from ai_module.core.types import TrackedObject


class ByteTracker:
    def __init__(self, model_path: str, confidence_threshold: float, source: str, allowed_classes: set[str]):
        self.model = YOLO(model_path)
        self.confidence_threshold = confidence_threshold
        self.source = source
        self.allowed_classes = allowed_classes

    def track(self, frame) -> list[TrackedObject]:
        result = self.model.track(
            frame,
            tracker='botsort.yaml',
            persist=True,
            conf=self.confidence_threshold,
            verbose=False
        )[0]
        

        if result.boxes is None or result.boxes.id is None:
            return []
        
        objects: list[TrackedObject] = []

        for i,box in enumerate(result.boxes):
            track_id = int(box.id[0].item())
            global_track_id = f"{self.source}:{track_id}"
            cls_id = int(box.cls[0].item())
            class_name = result.names[cls_id]

            if class_name not in self.allowed_classes:
                continue

            confidence = float(box.conf[0].item())
            bbox = tuple(map(int, box.xyxy[0].tolist()))

            objects.append(
                TrackedObject(
                    track_id=global_track_id,
                    class_name=class_name,
                    source=self.source,
                    bbox=bbox,
                    confidence=confidence
                )
            )

        return objects
