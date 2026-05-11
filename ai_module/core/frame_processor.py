import queue
from core.types import FramePacket, ViolationEvent
from core.tracker import ByteTracker
from core.track_store import TrackStore
from violations.helmet import HelmetViolationDetector
from violations.wrong_lane import WrongLaneDetector
from violations.uturn import UTurnDetector
from api.response_aggregator import ResponseAggregator

class FrameProcessor:
    def __init__(self, config):
        self.config = config

        self.tracker = ByteTracker(
            model_path=config.model_path,
            confidence_threshold=config.confidence_threshold
        )

        self.store = TrackStore(
            max_history=config.max_track_history
        )

        self.detectors = [
            HelmetViolationDetector(
                persistence_frames=config.persistence_frames
            ),
            WrongLaneDetector(
                lane_polygon=config.lane_polygon,
                allowed_vector=config.allowed_vector,
                persistence_frames=config.persistence_frames
            ),
            UTurnDetector(
                uturn_zone=config.uturn_zone,
                angle_threshold=config.uturn_angle_threshold,
                persistence_frames=config.persistence_frames
            )
        ]

        self.aggregator = ResponseAggregator()
        self.frame_queue: queue.Queue[FramePacket] = queue.Queue(maxsize=64)

        def push_frames(self, packets: list[FramePacket]) -> None:
            for packet in packets:
                if self.frame_queue.full():
                    self.frame_queue.get_nowait()
                
                self.frame_queue.put_nowait(packet)

        def pull_frame(self) -> FramePacket | None:
            try:
                return self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                return None
            
        def process_packet(self, packet: FramePacket) -> dict:
            tracked_objects = self.tracker.track(packet.frame)
            active_tracks = self.store.update(tracked_objects)

            events: list[ViolationEvent] = []

            for track in active_tracks:
                for detector in self.detectors:
                    event = detector.check(packet, track, active_tracks)

                    if event:
                        events.append(event)
                    
            return self.aggregator.build_response(events)           
            
        