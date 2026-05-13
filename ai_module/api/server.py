from fastapi import FastAPI, HTTPException
import base64
import cv2
import numpy as np
from datetime import datetime, timezone

from ai_module.core.types import FramePacket
from ai_module.core.frame_processor import FrameProcessor
#TODO: from ai_module.utils.config_loader import load_camera_config
from ai_module.api.schemas import FrameRequest, FrameResponse
from config.settings import Config


config = Config()
processor = FrameProcessor(config)

app = FastAPI()


@app.post("/process-frame", response_model=FrameResponse)
async def process_frame(
    request: FrameRequest
):
    frame = decode_base64_jpeg(request.image)

    packet = FramePacket(
        camera_id=config.camera_id,
        frame_id=request.frame_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        frame=frame
    )

    response = processor.process_packet(packet)
    return response


def decode_base64_jpeg(image_base64: str):
    try:
        image_bytes = base64.b64decode(image_base64)
        np_array = np.frombuffer(image_bytes, np.uint8)
        frame = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

        if frame is None:
            raise ValueError('Decoded image is empty or invalid')
        
        return frame
    
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f'Invalid base64 JPEG image: {e}'
        )
    





                    