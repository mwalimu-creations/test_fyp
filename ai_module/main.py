import cv2
from datetime import datetime, timezone

from config.settings import Config
from ai_module.core.types import FramePacket
from ai_module.core.frame_processor import FrameProcessor
#TODO: from utils.config_loader import load_camera_config


def main():
    config = Config()
    processor = FrameProcessor(config)

    cap = cv2.VideoCapture("videos/demo.mp4")
    frame_id = 0

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        packet = FramePacket(
            camera_id=config.camera_id,
            frame_id=str(frame_id),
            timestamp=datetime.now(timezone.utc).isoformat(),
            frame=frame
        )

        response = processor.process_packet(packet)

        print(response)

        frame_id += 1

    cap.release()


if __name__ == "__main__":
    main()