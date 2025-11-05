#!/bin/bash

echo "Starting DINOv2 Liveness Detection API..."
echo

# Check if running in a virtual environment
if [ -z "$VIRTUAL_ENV" ]; then
    echo "Warning: Not running in a virtual environment"
    echo "Consider activating your virtual environment first"
    echo
fi

# Start the FastAPI server
uvicorn api_server:app --host 0.0.0.0 --port 8000