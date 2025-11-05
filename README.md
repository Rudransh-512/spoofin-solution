# DINOv2 Liveness Detector

This package contains a comprehensive single-click liveness detection system using the DINOv2 model for anti-spoofing purposes, with an API wrapper for easy integration.

## Files

- `dinov2_liveness_detector_single_click_comprehensive.py`: Main implementation of the liveness detector
- `api_server.py`: FastAPI server to expose liveness detection as an API endpoint
- `requirements.txt`: Python dependencies
- `Dockerfile`: Configuration for Docker container
- `.dockerignore`: Files to exclude from Docker build
- `start_api.bat`: Windows script to start the API server
- `start_api.sh`: Linux/Mac script to start the API server
- `README.md`: This file

## Features

- Face detection with position calibration
- Support for multiple error detection:
  - Face not found
  - Too many faces
  - Face too small/large
  - Face near border
  - Face too close to camera
  - Face occlusion detection
  - Eye closure detection
  - Face angle detection
- Automatic GPU/CPU detection for model inference
- Visual guidance system
- Single-click capture mode
- RESTful API endpoint for remote access
- Automatic API documentation (Swagger UI)

## API Usage

### Running the API Server

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Start the API server:
   - On Windows: `start_api.bat` or `python -m uvicorn api_server:app --host 0.0.0.0 --port 8000`
   - On Linux/Mac: `chmod +x start_api.sh && ./start_api.sh` or `uvicorn api_server:app --host 0.0.0.0 --port 8000`

3. Access the API at `http://localhost:8000`
4. API documentation is available at `http://localhost:8000/docs`

### API Endpoints

- `GET /` - Check if API is running
- `POST /liveness-detection/` - Upload an image for liveness detection
- `GET /health` - Health check endpoint
- `GET /docs` - Interactive API documentation (Swagger UI)
- `GET /redoc` - Alternative API documentation (ReDoc)

### Testing with Postman

1. Open Postman
2. Create a new POST request to `http://localhost:8000/liveness-detection/`
3. Set the request body to `form-data`
4. Add a key named `file` as File type
5. Select an image file with a face
6. Send the request

### Testing with cURL

```bash
curl -X POST "http://localhost:8000/liveness-detection/" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@your_image.jpg"
```

## Docker Usage

Build the Docker image:
```bash
docker build -t liveness-detector .
```

Run the container:
```bash
docker run -p 8000:8000 liveness-detector
```

Access the API at `http://localhost:8000` and documentation at `http://localhost:8000/docs`