from violations.base import BaseViolationDetector
from core.types import FramePacket, TrackData, ViolationEvent
from utils.geometry import point_inside_polygon, cosine_similarity

VEHICLE_CLASSES = {
    'car',
    'bus',
    'truck',
    'motorcycle_with_rider'
}

class WrongLaneDetector(BaseViolationDetector):
    def __init__(
            self,
            lane_polygon: list[list[int]],
            allowed_vector: list[float],
            persistence_frames: int
            ):
        self.lane_polygon = lane_polygon
        self.allowed_vector = allowed_vector
        self.persistence_frames = persistence_frames

        def check(
                self, 
                packet: FramePacket,
                track: TrackData,
                all_tracks: list[TrackData]
        ) -> ViolationEvent | None:
            if track.class_name not in VEHICLE_CLASSES:
                return None
            
            if len(track.points) < 5:
                return None

            current = track.points[-1]
            previous = track.points[-5]  

            movement_vector = (
                current[0] - previous[0],
                current[1] - previous[1]
            )      

            inside_lane = point_inside_polygon(current, self.lane_polygon)
            direction_score = cosine_similarity(movement_vector, self.allowed_vector)

            is_wrong = not inside_lane and direction_score < -0.3

            state = track.state.setdefault('wrong_lane', {
                'count' : 0,
                'reported' : False
            })

            if is_wrong:
                state['count'] += 1
            else:
                state['count'] = max(0, state['count'] - 1)

            if state['count'] >= self.persistence_frames and not state['reported']:
                state['reported'] = True

                return ViolationEvent(
                    camera_id=packet.camera_id,
                    frame_id=packet.frame_id,
                    timestamp=packet.timestamp,
                    track_id=track.track_id,
                    violation_type='wrong_lane',
                    confidence=min(1.0, state['count'] / self.persistence_frames),
                    bbox=track.bbox,
                    evidence={
                        'inside_line' : inside_lane,
                        'direction_score' : direction_score,
                        'confirmed_frames' : state['count']
                    }
                )
            
            return None