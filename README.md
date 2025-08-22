# Running Detection with YOLO

This project uses YOLO (You Only Look Once) to detect and track people in video, calculating their speed and identifying potential violations based on a dynamic threshold.

## Features

- **Person Detection**: Uses YOLOv8s model for accurate person detection
- **Speed Tracking**: Calculates real-time speed of detected persons
- **Dynamic Threshold**: Automatically calibrates speed threshold based on first 5 seconds of video
- **Violation Detection**: Identifies speed violations based on configurable parameters
- **Visual Overlay**: Shows bounding boxes, speed, and violation status on video

## Setup

### 1. Virtual Environment
```bash
# Create virtual environment
python3 -m venv myenv

# Activate virtual environment
source myenv/bin/activate  # On macOS/Linux
# or
myenv\Scripts\activate     # On Windows
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download YOLO Model
The code expects `yolov8s.pt` in the project directory. If you don't have it:
```bash
# The model will be automatically downloaded on first run
# Or manually download from: https://github.com/ultralytics/assets/releases
```

## Usage

### 1. Update Video Path
Edit `app.py` and update the `video_path` variable:
```python
video_path = "path/to/your/video.mp4"
```

### 2. Run the Detection
```bash
source myenv/bin/activate  # Activate virtual environment
python app.py
```

### 3. Controls
- Press `q` to quit the application
- The video will display with real-time annotations

## Configuration

You can adjust these parameters in `app.py`:

```python
PEOPLE_TO_TRACK = 5                    # Number of people for threshold calculation
SPEED_WINDOW_SEC = 5.0                 # Time window for speed calculation
VIOLATION_FRAME_WINDOW = 10            # Frames to look back for violations
VIOLATION_MIN_COUNT = 4                # Minimum violation frames to trigger alert
```

## How It Works

1. **Calibration Phase** (First 5 seconds):
   - Collects speed data from first 5 unique persons
   - Calculates baseline speed threshold (1.8x mean speed)

2. **Detection Phase**:
   - Tracks each person's movement over time
   - Calculates average speed over 5-second windows
   - Identifies violations when speed exceeds threshold

3. **Visual Output**:
   - Green boxes: Normal speed
   - Red boxes: Speed violation
   - Speed display in pixels/second
   - Threshold information in top-left corner

## Requirements

- Python 3.8+
- OpenCV
- PyTorch
- Ultralytics
- NumPy
- Other dependencies listed in `requirements.txt`

## Troubleshooting

### Common Issues

1. **ModuleNotFoundError**: Make sure virtual environment is activated and dependencies are installed
2. **Video not found**: Update the `video_path` variable to point to your video file
3. **CUDA errors**: The code will automatically use CPU if GPU is not available

### Performance Tips

- Use smaller video files for testing
- Adjust `SPEED_WINDOW_SEC` for different analysis granularity
- Modify `VIOLATION_MIN_COUNT` to adjust sensitivity

