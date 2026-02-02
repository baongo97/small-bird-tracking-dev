# Flask Video Stream Viewer

A Flask-based web application for real-time YOLOv8 object detection and tracking visualization.

## Features

- 🎥 Real-time video streaming with object detection and tracking
- 🎯 YOLOv8 object detection
- 🔄 OC-SORT multi-object tracking
- 📈 Trajectory visualization
- 🎛️ Live configuration controls
- 🌐 Web-based interface accessible from any browser

## Installation

Make sure you have all the dependencies installed:

```bash
pip install flask
```

All other dependencies should already be installed from the main project requirements.

## Project Structure

```
flask/
├── stream_viewer.py      # Main Flask application
├── templates/
│   └── index.html        # Web interface
└── README.md             # This file
```

## Usage

### 1. Start the Flask server

```bash
cd flask
python stream_viewer.py
```

### 2. Access the web interface

Open your browser and navigate to:
- Local: http://localhost:5000
- Network: http://YOUR_IP:5000

### 3. Configure settings

Use the web interface controls to adjust:
- Display options (tracks, detections, trajectories)
- Trajectory window length
- Track threshold
- IOU threshold

## Configuration

Edit the configuration in `stream_viewer.py`:

```python
config = {
    'video_path': './data/small_bird.mp4',  # Path to video file
    'device': 'cpu',  # 'cuda' or 'cpu'
    'track_thresh': 0.25,  # Detection confidence threshold
    'iou_thresh': 0.25,  # IOU threshold for matching
    'trajectory_window': 30,  # Frames to show in trajectory
    # ... more options
}
```

## API Endpoints

- `GET /` - Main web interface
- `GET /video` - Video stream endpoint (multipart JPEG)
- `GET /config` - Get current configuration
- `POST /config` - Update configuration dynamically

## Architecture

```
stream_viewer.py (Flask app)
├── Initialize models (YOLOv8 + OC-SORT)
├── Video capture and processing
├── Frame generation (detection + tracking)
└── HTTP streaming endpoints

templates/
└── index.html (Web interface)
```

## Performance Tips

1. **Use GPU**: Set `device='cuda'` for faster processing
2. **Adjust resolution**: The config auto-adjusts based on video size
3. **Network streaming**: Access from other devices on your network using your IP address

## Troubleshooting

### Video not loading
- Check that the video path is correct
- Ensure the checkpoint file exists at `checkpoint/yolov8_s.pth`

### Slow performance
- Use GPU if available (`device='cuda'`)
- Reduce video resolution
- Increase confidence thresholds to detect fewer objects

### Port already in use
Change the port in `stream_viewer.py`:
```python
app.run(host='0.0.0.0', port=5001)  # Use different port
```

## Credits

Based on YOLOv8-SMOT project for object detection and tracking.
