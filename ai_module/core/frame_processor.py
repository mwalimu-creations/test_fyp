import queue
from ai_module.api.schemas import FrameResponse
from ai_module.core.types import FramePacket, ViolationEvent
from ai_module.core.tracker import ByteTracker
from ai_module.core.track_store import TrackStore
from ai_module.violations.helmet import HelmetViolationDetector
from ai_module.violations.wrong_lane import WrongLaneDetector
from ai_module.violations.uturn import UTurnDetector
from ai_module.api.response_aggregator import ResponseAggregator


class FrameProcessor:
    def __init__(self, config):
        self.config = config

        self.vehicle_tracker = ByteTracker(
            model_path=config.vehicle_model_path,
            confidence_threshold=config.vehicle_confidence_threshold,
            source="vehicle",
            allowed_classes={"car", "bus", "truck"}
        )

        self.rider_tracker = ByteTracker(
            model_path=config.rider_model_path,
            confidence_threshold=config.rider_confidence_threshold,
            source="rider",
            allowed_classes={
                "motorcycle_with_rider",
                "helmet",
                "no_helmet"
            }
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

    def process_packet(self, packet: FramePacket) -> FrameResponse:
            vehicle_objects = self.vehicle_tracker.track(packet.frame)
            rider_objects = self.rider_tracker.track(packet.frame)
            tracked_objects = vehicle_objects + rider_objects
            active_tracks = self.store.update(tracked_objects)
            events: list[ViolationEvent] = []

            for track in active_tracks:
                for detector in self.detectors:
                    event = detector.check(packet, track, active_tracks)

                    if event:
                        events.append(event)

            return self.aggregator.build_response(
                frame_id=packet.frame_id,
                events=events
            )
