from ai_module.violations.base import BaseViolationDetector
from ai_module.core.types import FramePacket, TrackData, ViolationEvent
from ai_module.utils.geometry import bbox_center, point_inside_bbox, top_region


class HelmetViolationDetector(BaseViolationDetector):
    def __init__(self, persistence_frames: int):
        self.persistence_frames = persistence_frames

    def check(self,
              packet: FramePacket,
              track: TrackData,
              all_tracks: list[TrackData]) -> ViolationEvent | None:
        
        if track.class_name != 'motorcycle_with_rider':
            return None
        

        head_zone = top_region(track.bbox, ratio=0.4)

        no_helmet_conf = 0.0
        found_no_helmet = False

        for other in all_tracks:
            if other.class_name != 'no_helmet':
                continue

            center = bbox_center(other.bbox)

            if point_inside_bbox(center, head_zone):
                found_no_helmet = True
                no_helmet_conf = max(no_helmet_conf, other.confidence)

        state = track.state.setdefault('helmet', {
            'count' : 0,
            'reported' : False
        })

        if found_no_helmet:
            state['count'] += 1
        else:
            state['count'] = max(0, state['count']-1)

        if state['count'] >= self.persistence_frames and not state['reported']:
            state['reported'] = True

            return ViolationEvent(
                camera_id=packet.camera_id,
                frame_id=packet.frame_id,
                timestamp=packet.timestamp,
                track_id=track.track_id,
                violation_type='no_helmet',
                confidence=no_helmet_conf,
                bbox=track.bbox,
                evidence={
                    'confirmed_frames': state['count']
                }
            )
        if state['count'] == 0:
            state['reported'] = False
        
        return None
