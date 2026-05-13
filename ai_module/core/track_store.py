import math
from ai_module.core.types import TrackedObject, TrackData


def _centroid_dist(b1, b2) -> float:
    cx1, cy1 = (b1[0] + b1[2]) / 2, (b1[1] + b1[3]) / 2
    cx2, cy2 = (b2[0] + b2[2]) / 2, (b2[1] + b2[3]) / 2
    return math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)


class TrackStore:
    def __init__(
        self,
        max_history: int = 30,
        lost_ttl: int = 45,
        relink_distance: int = 200,
    ):
        self.tracks: dict[str, TrackData] = {}
        self.lost_tracks: dict[str, dict] = {}   # track_id -> {data, age}
        self.max_history = max_history
        self.lost_ttl = lost_ttl
        self.relink_distance = relink_distance

    def _best_lost_match(self, obj: TrackedObject) -> str | None:
        best_id, best_dist = None, self.relink_distance
        for lost_id, entry in self.lost_tracks.items():
            lost_data: TrackData = entry["data"]
            if lost_data.class_name != obj.class_name:
                continue
            dist = _centroid_dist(lost_data.bbox, obj.bbox)
            if dist < best_dist:
                best_dist = dist
                best_id = lost_id
        return best_id

    def update(self, objects: list[TrackedObject]) -> list[TrackData]:
        active_ids = {obj.track_id for obj in objects}

        # Move stale active tracks into the lost buffer
        for tid in [t for t in self.tracks if t not in active_ids]:
            self.lost_tracks[tid] = {"data": self.tracks.pop(tid), "age": 0}

        # Age lost tracks; evict those that have exceeded TTL
        for tid in [t for t, e in self.lost_tracks.items() if e["age"] >= self.lost_ttl]:
            del self.lost_tracks[tid]
        for entry in self.lost_tracks.values():
            entry["age"] += 1

        active_tracks: list[TrackData] = []

        for obj in objects:
            x1, y1, x2, y2 = obj.bbox
            bottom_center = ((x1 + x2) / 2, y2)

            if obj.track_id not in self.tracks:
                lost_id = self._best_lost_match(obj)
                if lost_id:
                    # Relink: restore history and violation state from the lost track
                    restored = self.lost_tracks.pop(lost_id)["data"]
                    restored.track_id = obj.track_id
                    self.tracks[obj.track_id] = restored
                else:
                    self.tracks[obj.track_id] = TrackData(
                        track_id=obj.track_id,
                        class_name=obj.class_name,
                        bbox=obj.bbox,
                        confidence=obj.confidence,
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