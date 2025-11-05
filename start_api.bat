@echo off
echo Starting DINOv2 Liveness Detection API...
echo.

REM Check if running in a virtual environment
if not defined VIRTUAL_ENV (
    echo Warning: Not running in a virtual environment
    echo Consider activating your virtual environment first
    echo.
)

REM Start the FastAPI server
python -m uvicorn api_server:app --host 0.0.0.0 --port 8000 --reload

pause