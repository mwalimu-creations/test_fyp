from uuid import uuid4
from ai_module.core.types import ViolationEvent


class ResponseAggregator:
    def build_response(self, frame_id: str,  events: list[ViolationEvent]) -> dict:
        return {
            'frame_id': frame_id,
            'detections': [
                {
                    'detection_id': str(uuid4()),
                    'violation_type': self._normalize_violation_type(e.violation_type),
                    'confidence': round(float(e.confidence), 4)
                }
                for e in events
            ]
        }
    
    def _normalize_violation_type(self, violation_type: str) -> str:
        mapping = {
            'no_helmet': 'NO_HELMET',
            'wrong_lane': 'WRONG_LANE',
            'illegal_uturn': 'ILLEGAL_UTURN',
        }

        return mapping.get(violation_type, violation_type.upper())
