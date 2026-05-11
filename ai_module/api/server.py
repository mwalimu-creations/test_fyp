from fastapi import FastAPI, UploadFile, File, Form
import cv2
import numpy as np
from datetime import datetime

from core.types import FramePacket
from core.frame_processor import FrameProcessor
from utils.config_loader import load_camera_config


config = load_camera_config("config/camera_001.json")
processor = FrameProcessor(config)

app = FastAPI()


@app.post("/process-frame")
async def process_frame(
    camera_id: str = Form(...),
    frame_id: int = Form(...),
    image: UploadFile = File(...)
):
    image_bytes = await image.read()

    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    packet = FramePacket(
        camera_id=camera_id,
        frame_id=frame_id,
        timestamp=datetime.utcnow().isoformat(),
        frame=frame
    )

    response = processor.process_packet(packet)

    return response