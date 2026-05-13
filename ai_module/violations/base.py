from abc import ABC, abstractmethod
from ai_module.core.types import TrackData, ViolationEvent, FramePacket

class BaseViolationDetector(ABC):
    @abstractmethod
    def check(
        self, 
        packet: FramePacket,
        track: TrackData,
        all_tracks: list[TrackData]
    ) -> ViolationEvent | None: pass