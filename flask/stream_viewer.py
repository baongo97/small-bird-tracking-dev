import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import os.path as osp
import sys
from pathlib import Path
import time
import numpy as np
import cv2
from flask import Flask, Response, render_template, request, jsonify

# Add the project root to sys.path
_CURRENT_FILE_DIR = osp.dirname(osp.abspath(__file__))
_PROJECT_ROOT = osp.dirname(_CURRENT_FILE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from loguru import logger
from mmengine.config import Config

# Import from tools directory
sys.path.insert(0, osp.join(_PROJECT_ROOT, 'tools'))
from yolov8_predictor import YOLOV8Predictor
from frame_utils import adjust_frame_dimensions

# Import from trackers directory
sys.path.insert(0, osp.join(_PROJECT_ROOT, 'trackers'))
from ocsort_tracker.ocsort import OCSort
from tracking_utils.timer import Timer

# Color palette for different track IDs
COLORS = [
    (187, 151, 39),   # Gold
    (199, 109, 162),  # Pink-Purple
    (36, 85, 164),    # Blue
    (255, 229, 136),  # Light Yellow
    (50, 184, 151),   # Cyan-Green
    (255, 149, 0),    # Orange
    (246, 202, 229),  # Light Pink
    (0, 157, 255),    # Sky Blue
    (178, 136, 255),  # Purple
    (34, 255, 0),     # Green
    (242, 121, 112),  # Coral Red
]

app = Flask(__name__)

# Global variables
predictor = None
tracker = None
timer = None
trajectories = {}
frame_id = 0
video_capture = None
config = {
    'video_path': './data/small_bird.mp4',
    'config_file': osp.join(_PROJECT_ROOT, "mmyolo/configs/yolov8/yolov8_s.py"),
    'checkpoint_file': osp.join(_PROJECT_ROOT, "checkpoint/yolov8_s.pth"),
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'fp16': False,
    'tta': False,
    'conf': 0.1,
    'track_thresh': 0.25,
    'track_thresh_low': 0.1,
    'iou_thresh': 0.25,
    'iou_thresh_decrease': 0.08,
    'min_hits': 1,
    'deltat': 1,
    'min_box_area': 10,
    'asso': 'diou_expand',
    'use_byte': True,
    'show_detections': False,
    'show_tracks': True,
    'show_trajectories': True,
    'trajectory_window': 30
}


def draw_boxes(frame, detections, tracks, trajectories=None, frame_id=0, trajectory_window=30, 
               show_detections=True, show_tracks=True, show_trajectories=True):
    """Draw bounding boxes, track IDs, and trajectories on the frame."""
    # Draw trajectories first (so they appear behind boxes)
    if show_trajectories and trajectories is not None:
        for track_id, trajectory in trajectories.items():
            if len(trajectory) > 1:
                # Filter trajectory to only include points within the window
                recent_trajectory = [
                    (int(x), int(y)) for fid, x, y in trajectory 
                    if frame_id - trajectory_window <= fid <= frame_id
                ]
                
                if len(recent_trajectory) > 1:
                    # Get color for this track ID
                    color = COLORS[(track_id - 1) % len(COLORS)]
                    # Draw the trajectory line
                    cv2.polylines(frame, [np.array(recent_trajectory)], False, color, 2)
    
    if show_detections and detections is not None and len(detections) > 0:
        for det in detections:
            x1, y1, x2, y2, conf = det[:5]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            # Draw detection boxes in gray
            cv2.rectangle(frame, (x1, y1), (x2, y2), (128, 128, 128), 2)
            label = f'{conf:.2f}'
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.5, (128, 128, 128), 1)
    
    if show_tracks and tracks is not None and len(tracks) > 0:
        for track in tracks:
            x1, y1, x2, y2, track_id = track[:5]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            track_id = int(track_id)
            
            # Get color for this track ID
            color = COLORS[(track_id - 1) % len(COLORS)]
            
            # Draw tracking box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Draw track ID
            label = f'ID:{track_id}'
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            label_y = max(y1 - 10, label_size[1])
            cv2.rectangle(frame, (x1, label_y - label_size[1] - 5), 
                         (x1 + label_size[0], label_y + 5), color, -1)
            cv2.putText(frame, label, (x1, label_y), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
    
    return frame


def initialize_models():
    """Initialize the predictor and tracker models."""
    global predictor, tracker, timer
    
    logger.info("Initializing models...")
    
    # Get frame dimensions from video to adjust config
    cap = cv2.VideoCapture(config['video_path'])
    if not cap.isOpened():
        logger.error(f"Could not open video file: {config['video_path']}")
        return False
    
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    
    # Adjust config based on frame size
    try:
        target_width, target_height = adjust_frame_dimensions(frame_width, frame_height)
        img_scale = (target_width, target_height)
        cfg = Config.fromfile(config['config_file'])
        
        if hasattr(cfg, 'test_dataloader') and 'pipeline' in cfg.test_dataloader.dataset:
            for transform in cfg.test_dataloader.dataset.pipeline:
                if transform.get('type') in ['YOLOv5KeepRatioResize', 'LetterResize']:
                    transform['scale'] = img_scale
        
        if hasattr(cfg, 'model') and 'data_preprocessor' in cfg.model and cfg.model.data_preprocessor and 'batch_augments' in cfg.model.data_preprocessor:
            for aug in cfg.model.data_preprocessor.batch_augments:
                if aug.get('type') == 'BatchFixedSizePad':
                    aug['size'] = img_scale
        
        config_to_use = cfg
        logger.info(f"Adjusted config to target size: {img_scale}")
    except Exception as e:
        logger.warning(f"Error adjusting config: {e}. Using base config.")
        config_to_use = config['config_file']
    
    # Initialize predictor
    predictor = YOLOV8Predictor(
        config=config_to_use,
        checkpoint_file=config['checkpoint_file'],
        device=config['device'],
        fp16=config['fp16'],
        tta=config['tta']
    )
    
    # Initialize tracker
    tracker = OCSort(
        det_thresh=config['track_thresh'],
        iou_threshold=config['iou_thresh'],
        use_byte=config['use_byte'],
        delta_t=config['deltat'],
        min_hits=config['min_hits'],
        asso_func=config['asso'],
        iou_thresh_decrease=config['iou_thresh_decrease'],
        track_thresh_low=config['track_thresh_low']
    )
    
    timer = Timer()
    
    logger.info("Models initialized successfully")
    return True


def generate_frames():
    """Generate processed video frames."""
    global frame_id, trajectories, video_capture
    
    # Initialize models if not done
    if predictor is None or tracker is None:
        if not initialize_models():
            logger.error("Failed to initialize models")
            return
    
    # Open video
    video_capture = cv2.VideoCapture(config['video_path'])
    if not video_capture.isOpened():
        logger.error(f"Could not open video file: {config['video_path']}")
        return
    
    frame_id = 0
    trajectories = {}
    
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    logger.info(f"Starting video stream processing. Total frames: {total_frames}")
    
    while True:
        ret, frame = video_capture.read()
        if not ret:
            # Loop video
            video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_id = 0
            trajectories = {}
            continue
        
        frame_id += 1
        timer.tic()
        
        # Run detection
        outputs, _ = predictor.inference(frame, timer)
        
        detections = None
        tracks = None
        
        if outputs[0] is not None:
            detections = outputs[0]
            
            # Run tracking
            tracks = tracker.update(detections)
            
            # Update trajectories
            if tracks is not None and len(tracks) > 0:
                for t in tracks:
                    x1, y1, x2, y2, track_id = t[:5]
                    tlwh = [x1, y1, x2 - x1, y2 - y1]
                    if tlwh[2] * tlwh[3] > config['min_box_area']:
                        # Update trajectory with center point
                        track_id_int = int(track_id)
                        if track_id_int not in trajectories:
                            trajectories[track_id_int] = []
                        center_x = x1 + (x2 - x1) / 2
                        center_y = y1 + (y2 - y1) / 2
                        trajectories[track_id_int].append((frame_id, center_x, center_y))
        
        # Draw visualization
        vis_frame = frame.copy()
        vis_frame = draw_boxes(vis_frame, detections, tracks, 
                              trajectories=trajectories,
                              frame_id=frame_id,
                              trajectory_window=config['trajectory_window'],
                              show_detections=config['show_detections'], 
                              show_tracks=config['show_tracks'],
                              show_trajectories=config['show_trajectories'])
        
        # Add info text
        timer.toc()
        fps_text = f'FPS: {1. / max(1e-5, timer.average_time):.1f}'
        frame_text = f'Frame: {frame_id}/{total_frames}'
        cv2.putText(vis_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0), 2)
        cv2.putText(vis_frame, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0), 2)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', vis_frame)
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        
        # Yield frame in multipart format
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/')
def index():
    """Render the main page."""
    return render_template('index.html')


@app.route('/video')
def video():
    """Video streaming route."""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/config', methods=['GET', 'POST'])
def update_config():
    """Get or update configuration."""
    global config
    
    if request.method == 'POST':
        data = request.get_json()
        for key, value in data.items():
            if key in config:
                config[key] = value
        return jsonify({'status': 'success', 'config': config})
    else:
        return jsonify(config)


if __name__ == '__main__':
    logger.info("Starting Flask video streaming server...")
    logger.info(f"Video path: {config['video_path']}")
    logger.info(f"Device: {config['device']}")
    logger.info("Server will be available at http://100.81.70.37:5000")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
