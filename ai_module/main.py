import cv2
from datetime import datetime

from core.types import FramePacket
from core.frame_processor import FrameProcessor
from utils.config_loader import load_camera_config


def main():
    config = load_camera_config("config/camera_001.json")
    processor = FrameProcessor(config)

    cap = cv2.VideoCapture("videos/demo.mp4")
    frame_id = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        packet = FramePacket(
            camera_id=config.camera_id,
            frame_id=frame_id,
            timestamp=datetime.utcnow().isoformat(),
            frame=frame
        )

        response = processor.process_packet(packet)

        if response["anomaly_detected"]:
            print(response)

        frame_id += 1

    cap.release()


if __name__ == "__main__":
    main()