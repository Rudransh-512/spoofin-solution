from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np
import io
from PIL import Image
import torch
import base64
from typing import Dict, Any
import json
from dinov2_liveness_detector_single_click_comprehensive import DINOv2LivenessDetector

app = FastAPI(
    title="DINOv2 Liveness Detection API",
    description="An API for facial liveness detection using DINOv2 model",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

try:
    detector = DINOv2LivenessDetector()
except Exception as e:
    print(f"Error initializing detector: {e}")
    raise

@app.get("/")
async def root():
    return {"message": "DINOv2 Liveness Detection API is running"}

@app.post("/liveness-detection/")
async def detect_liveness(
    file: UploadFile = File(None),
    image_base64: str = Form(None)
):
    try:
        frame = None

        if file is not None:
            content_type = getattr(file, 'content_type', 'application/octet-stream')
            contents = await file.read()
            await file.seek(0)

            if content_type == "application/octet-stream":
                if len(contents) >= 4:
                    if (contents[0] == 255 and contents[1] == 216) or \
                       (contents[0] == 137 and contents[1] == 80 and \
                        contents[2] == 78 and contents[3] == 71):
                        pass
                    else:
                        raise HTTPException(
                            status_code=400,
                            detail="Invalid file type. Please upload an image (JPEG, JPG, PNG)."
                        )
                else:
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid file type. Please upload an image (JPEG, JPG, PNG)."
                    )
            elif content_type not in ["image/jpeg", "image/jpg", "image/png"]:
                filename = getattr(file, 'filename', '')
                if not any(ext in filename.lower() for ext in ['.jpg', '.jpeg', '.png']):
                    raise HTTPException(
                        status_code=400,
                        detail="Invalid file type. Please upload an image (JPEG, JPG, PNG)."
                    )

            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        elif image_base64 is not None:
            if image_base64.startswith('data:image'):
                image_base64 = image_base64.split(',')[1]

            image_bytes = base64.b64decode(image_base64)
            nparr = np.frombuffer(image_bytes, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        else:
            raise HTTPException(
                status_code=400,
                detail="No image provided. Please provide either 'file' or 'image_base64' parameter."
            )

        if frame is None:
            raise HTTPException(
                status_code=400,
                detail="Invalid image file. Could not decode the image."
            )

        result = detector.predict_liveness(frame)

        response_data = {
            "success": result['error_code'] is None and result['final_prediction'] != -1,
            "final_prediction": result['final_prediction'],
            "final_confidence": result['final_confidence'],
            "prob_real": result['prob_real'],
            "prob_spoof": result['prob_spoof'],
            "predicted_label": result['predicted_label'],
            "predicted_class_idx": result['predicted_class_idx'],
            "error_code": result['error_code'],
            "error_message": result['error_message'],
            "guidance": result['guidance'],
            "face_detected": result['face_detected']
        }

        if result['error_code'] is not None or result['final_prediction'] == -1:
            status_code = 422
        else:
            status_code = 200

        return JSONResponse(content=response_data, status_code=status_code)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": hasattr(detector, 'model'),
        "device": detector.device
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
