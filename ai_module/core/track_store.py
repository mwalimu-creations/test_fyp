from core.types import TrackedObject, TrackData


class TrackStore:
    def __init__(self, max_history: int = 30):
        self.tracks: dict[int, TrackData] = {}
        self.max_history = max_history

    def update(self, objects: list[TrackedObject]) -> list[TrackData]:
        active_tracks: list[TrackData] = []

        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            bottom_center = ((x1 + x2) / 2, y2)

            if obj.track_id not in self.tracks:
                self.tracks[obj.track_id] = TrackData(
                    track_id=obj.track_id,
                    class_name=obj.class_name,
                    bbox=obj.bbox,
                    confidence=obj.confidence
                )

            track = self.tracks[obj.track_id]
            track.class_name = obj.class_name
            track.bbox = obj.bbox
            track.confidence = obj.confidence

            track.points.append(bottom_center)
            track.bboxes.append(obj.bbox)

            track.points = track.points[-self.max_history:]
            track.bboxes = track.bboxes[-self.max_history:]

            active_tracks.append(track)

        return active_tracks