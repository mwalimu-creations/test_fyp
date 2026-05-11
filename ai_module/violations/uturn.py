import numpy as np
from violations.base import BaseViolationDetector
from core.types import FramePacket, TrackData, ViolationEvent
from utils.geometry import angle_between, point_inside_polygon

VEHICLE_CLASSES = {
    'car',
    'bus',
    'truck',
    'motorcycle_with_rider'
}


class UTurnDetector(BaseViolationDetector):
    def __init__(
            self,
            uturn_zone: list[list[int]],
            angle_threshold: float,
            persistence_frames: int
    ):
        self.uturn_zone = uturn_zone
        self.angle_threshold = angle_threshold
        self.persistence_frames = persistence_frames

        def check(
                self,
                packet: FramePacket,
                track: TrackData,
                all_tracks: list[TrackData]
        ) -> ViolationEvent | None:

            if track.class_name not in VEHICLE_CLASSES:
                return None

            if len(track.points) < 15:
                return None

            current_point = track.points[-1]

            if not point_inside_polygon(current_point, self.uturn_zone):
                return None

            initial_vector = np.array(
                np.array(track.points[5]) - np.array(track.points[0]))
            current_vector = np.array(
                np.array(track.points[-1]) - np.array(track.points[-6]))

            angle = angle_between(initial_vector, current_vector)

            is_uturn = angle >= self.angle_threshold

            state = track.state.setdefault('uturn', {
                'count': 0,
                'reported': False
            })

            if is_uturn:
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
                    violation_type='illegal_uturn',
                    confidence=min(1.0, angle / 180.0),
                    bbox=track.bbox,
                    evidence={
                        'angle': angle,
                        'confirmed_frames': state['count']
                    }

                )

            return None
