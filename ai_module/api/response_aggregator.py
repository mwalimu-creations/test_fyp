from core.types import ViolationEvent

class ResponseAggregator:
    def build_response(self, events: list[ViolationEvent]) -> dict:
        return {
            'anomaly_detected' : len(events) > 0,
            'violations' : [
                {
                    'camera_id' : e.camera_id,
                    'frame_id' : e.frame_id,
                    'timestamp' : e.timestamp,
                    'track_id' : e.track_id,
                    'type' : e.type,
                    'confidence' : e.confidence,
                    'bbox' : e.bbox,
                    'evidence' : e.evidence,
                }
                for e in events
            ]
        }