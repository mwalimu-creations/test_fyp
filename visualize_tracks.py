"""
visualize_tracks.py
-------------------
Runs the vehicle model (yolo26n.pt) and the rider model (models/best.pt)
on videos/demo.mp4, draws bounding boxes + track IDs for every tracked
object, and writes the result to videos/output_tracked.mp4.

Run from the project root:
    python visualize_tracks.py

Requirements: ultralytics, opencv-python (both already in requirements.txt)
"""

import cv2
import sys
from pathlib import Path
from ultralytics import YOLO

# ── paths ────────────────────────────────────────────────────────────────────
ROOT          = Path(__file__).resolve().parent
INPUT_VIDEO   = ROOT / "videos" / "demo.mp4"
OUTPUT_VIDEO  = ROOT / "videos" / "output_tracked.mp4"
VEHICLE_MODEL = ROOT / "yolo26n.pt"
RIDER_MODEL   = ROOT / "models" / "best.pt"

# ── colour palette (BGR) — one stable colour per source+class combo ──────────
PALETTE = [
    (235,  64,  52), (52, 235,  82), (52, 152, 235), (235, 188,  52),
    (152,  52, 235), (52, 235, 211), (235,  52, 152), (180, 235,  52),
    (235, 128,  52), ( 52,  52, 235),
]

def colour_for(label: str) -> tuple[int, int, int]:
    return PALETTE[hash(label) % len(PALETTE)]

# ── per-source tracker config ────────────────────────────────────────────────
SOURCES = [
    dict(
        name="vehicle",
        model_path=str(VEHICLE_MODEL),
        conf=0.35,
        allowed={"car", "bus", "truck"},
    ),
    dict(
        name="rider",
        model_path=str(RIDER_MODEL),
        conf=0.35,
        allowed={"motorcycle_with_rider", "helmet", "no_helmet"},
    ),
]

def load_models(sources: list[dict]) -> list[dict]:
    loaded = []
    for src in sources:
        path = src["model_path"]
        if not Path(path).exists():
            print(f"[WARN] model not found, skipping: {path}")
            continue
        print(f"[INFO] loading model: {path}")
        loaded.append({**src, "model": YOLO(path)})
    return loaded

def draw_box(
    frame,
    x1: int, y1: int, x2: int, y2: int,
    label: str,
    colour: tuple[int, int, int],
) -> None:
    """Draw a filled-header bounding box with label."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)

    # label background
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    top = max(y1 - th - baseline - 4, 0)
    cv2.rectangle(frame, (x1, top), (x1 + tw + 6, y1), colour, -1)

    # label text (white for readability on any colour)
    cv2.putText(
        frame, label,
        (x1 + 3, y1 - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
        (255, 255, 255), 1, cv2.LINE_AA,
    )

def process_video(sources: list[dict]) -> None:
    if not INPUT_VIDEO.exists():
        sys.exit(f"[ERROR] input video not found: {INPUT_VIDEO}")

    cap = cv2.VideoCapture(str(INPUT_VIDEO))
    if not cap.isOpened():
        sys.exit(f"[ERROR] could not open video: {INPUT_VIDEO}")

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

    models = load_models(sources)
    if not models:
        cap.release()
        sys.exit("[ERROR] no models could be loaded — check paths above.")

    print(f"[INFO] processing {total} frames  ({width}×{height} @ {fps:.1f} fps)")
    print(f"[INFO] output → {OUTPUT_VIDEO}")

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        for src in models:
            result = src["model"].track(
                frame,
                tracker="bytetrack.yaml",
                persist=True,
                conf=src["conf"],
                verbose=False,
            )[0]

            if result.boxes is None or result.boxes.id is None:
                continue

            for box in result.boxes:
                cls_id     = int(box.cls[0].item())
                class_name = result.names[cls_id]
                if class_name not in src["allowed"]:
                    continue

                track_id   = int(box.id[0].item())
                confidence = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                global_id = f"{src['name']}:{track_id}"
                label     = f"{class_name} #{track_id} ({confidence:.2f})"
                colour    = colour_for(f"{src['name']}:{class_name}")

                draw_box(frame, x1, y1, x2, y2, label, colour)

        # frame counter overlay (bottom-left)
        cv2.putText(
            frame, f"frame {frame_idx}",
            (10, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
            (200, 200, 200), 1, cv2.LINE_AA,
        )

        out.write(frame)
        frame_idx += 1

        if frame_idx % 50 == 0:
            pct = frame_idx / max(total, 1) * 100
            print(f"  {frame_idx}/{total}  ({pct:.0f}%)")

    cap.release()
    out.release()
    print(f"[DONE] wrote {frame_idx} frames → {OUTPUT_VIDEO}")

if __name__ == "__main__":
    process_video(SOURCES)