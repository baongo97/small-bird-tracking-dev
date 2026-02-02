import os
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import os.path as osp
import sys
import argparse
from pathlib import Path
import time
import numpy as np
import cv2

# Add the project root to sys.path
_CURRENT_FILE_DIR = osp.dirname(osp.abspath(__file__))
_PROJECT_ROOT = osp.dirname(_CURRENT_FILE_DIR)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import torch
from loguru import logger
from mmengine.config import Config
import mmyolo

from yolov8_predictor import YOLOV8Predictor
from trackers.ocsort_tracker.ocsort import OCSort
from trackers.tracking_utils.timer import Timer
from tools.frame_utils import adjust_frame_dimensions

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

class Args:
    def __init__(self):
        self.device = "cuda"
        self.fp16 = False
        self.tta = False
        self.track_thresh = 0.25
        self.iou_thresh = 0.25
        self.use_byte = True
        self.deltat = 1
        self.min_hits = 1
        self.asso = "diou_expand"
        self.iou_thresh_decrease = 0.08
        self.track_thresh_low = 0.1
        self.min_box_area = 10
        self.show_detections = False
        self.show_tracks = True
        self.conf = 0.1
        self.show_visualization = True
        self.show_trajectories = True
        self.trajectory_window = 30

def draw_boxes(frame, detections, tracks, trajectories=None, frame_id=0, trajectory_window=30, show_detections=True, show_tracks=True, show_trajectories=True):
    """
    Draw bounding boxes, track IDs, and trajectories on the frame.
    
    Args:
        frame: numpy array of the image
        detections: list of detection results [x1, y1, x2, y2, conf]
        tracks: list of tracking results [x1, y1, x2, y2, track_id, conf]
        trajectories: dict of track_id -> [(frame_id, x, y), ...]
        frame_id: current frame ID
        trajectory_window: number of frames to show in trajectory
        show_detections: whether to show detection boxes
        show_tracks: whether to show tracking boxes with IDs
        show_trajectories: whether to show trajectory paths
    
    Returns:
        frame with drawn boxes and trajectories
    """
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


def process_video(video_path, output_folder, config_file, checkpoint_file, args):
    """
    Process a video file with object detection and tracking.
    
    Args:
        video_path: path to input video file
        output_folder: folder to save results
        config_file: path to YOLO config file
        checkpoint_file: path to model checkpoint
        args: arguments
    """
    # Setup output folders
    video_name = Path(video_path).stem
    timestamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    
    result_folder = osp.join(output_folder, video_name, timestamp)
    tracks_folder = osp.join(result_folder, "tracks")
    dets_folder = osp.join(result_folder, "dets")
    os.makedirs(tracks_folder, exist_ok=True)
    os.makedirs(dets_folder, exist_ok=True)
    
    logger.info(f"Processing video: {video_path}")
    logger.info(f"Results will be saved to: {result_folder}")
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Could not open video file: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    logger.info(f"Video info - FPS: {fps}, Size: {frame_width}x{frame_height}, Frames: {total_frames}")
    
    # Adjust config based on frame size
    try:
        target_width, target_height = adjust_frame_dimensions(frame_width, frame_height)
        img_scale = (target_width, target_height)
        cfg = Config.fromfile(config_file)
        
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
        config_to_use = config_file
    
    # Initialize predictor and tracker
    predictor = YOLOV8Predictor(
        config=config_to_use,
        checkpoint_file=checkpoint_file,
        device=args.device,
        fp16=args.fp16,
        tta=args.tta
    )
    
    tracker = OCSort(
        det_thresh=args.track_thresh,
        iou_threshold=args.iou_thresh,
        use_byte=args.use_byte,
        delta_t=args.deltat,
        min_hits=args.min_hits,
        asso_func=args.asso,
        iou_thresh_decrease=args.iou_thresh_decrease,
        track_thresh_low=args.track_thresh_low
    )
    
    timer = Timer()
    track_results = []
    det_results = []
    trajectories = {}  # track_id -> [(frame_id, x, y), ...]
    
    frame_id = 0
    
    # Check if GUI is available
    gui_available = True
    if args.show_visualization:
        try:
            cv2.namedWindow('Tracking', cv2.WINDOW_NORMAL)
            cv2.resizeWindow('Tracking', 1280, 720)
            logger.info("Processing video... Press 'q' to quit, 'p' to pause/resume")
        except cv2.error:
            gui_available = False
            logger.warning("OpenCV GUI not available. Running in headless mode.")
            logger.info("To enable visualization, install: pip install opencv-python")
    else:
        gui_available = False
        logger.info("Running in headless mode (no visualization)")
    
    paused = False
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_id += 1
            timer.tic()
            
            # Run detection
            outputs, _ = predictor.inference(frame, timer)
            
            detections = None
            tracks = None
            
            if outputs[0] is not None:
                detections = outputs[0]
                
                # Save detection results
                for det_item in detections:
                    x1, y1, x2, y2, conf = det_item[:5]
                    det_results.append(f"{frame_id},{x1},{y1},{x2},{y2},{conf}\n")
                
                # Run tracking
                tracks = tracker.update(detections)
                
                # Save tracking results and update trajectories
                if tracks is not None and len(tracks) > 0:
                    for t in tracks:
                        x1, y1, x2, y2, track_id = t[:5]
                        tlwh = [x1, y1, x2 - x1, y2 - y1]
                        if tlwh[2] * tlwh[3] > args.min_box_area:
                            track_results.append(
                                f"{frame_id},{int(track_id)},{tlwh[0]:.2f},{tlwh[1]:.2f},"
                                f"{tlwh[2]:.2f},{tlwh[3]:.2f},1,1,1\n"
                            )
                            
                            # Update trajectory with center point
                            track_id_int = int(track_id)
                            if track_id_int not in trajectories:
                                trajectories[track_id_int] = []
                            center_x = x1 + (x2 - x1) / 2
                            center_y = y1 + (y2 - y1) / 2
                            trajectories[track_id_int].append((frame_id, center_x, center_y))
            
            # Draw visualization only if GUI is available
            if gui_available and args.show_visualization:
                vis_frame = frame.copy()
                vis_frame = draw_boxes(vis_frame, detections, tracks, 
                                      trajectories=trajectories,
                                      frame_id=frame_id,
                                      trajectory_window=args.trajectory_window,
                                      show_detections=args.show_detections, 
                                      show_tracks=True,
                                      show_trajectories=args.show_trajectories)
                
                # Add info text
                timer.toc()
                fps_text = f'FPS: {1. / max(1e-5, timer.average_time):.1f}'
                frame_text = f'Frame: {frame_id}/{total_frames}'
                cv2.putText(vis_frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 0), 2)
                cv2.putText(vis_frame, frame_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 
                           1, (0, 255, 0), 2)
                
                # Display frame
                cv2.imshow('Tracking', vis_frame)
            
            # Log progress
            if frame_id % 30 == 0:
                timer.toc()
                logger.info(f'Processing frame {frame_id}/{total_frames} ({1. / max(1e-5, timer.average_time):.1f} fps)')
        
        # Handle keyboard input only if GUI is available
        if gui_available and args.show_visualization:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("User requested quit")
                break
            elif key == ord('p'):
                paused = not paused
                logger.info(f"Playback {'paused' if paused else 'resumed'}")
        elif not paused:
            # In headless mode, just continue processing
            pass
    
    # Cleanup
    cap.release()
    if gui_available and args.show_visualization:
        cv2.destroyAllWindows()
    
    # Save results to files
    track_file = osp.join(tracks_folder, f"{video_name}.txt")
    with open(track_file, 'w') as f:
        f.writelines(track_results)
    logger.info(f"Saved tracking results to {track_file}")
    
    det_file = osp.join(dets_folder, f"{video_name}.txt")
    with open(det_file, 'w') as f:
        f.writelines(det_results)
    logger.info(f"Saved detection results to {det_file}")
    
    logger.info(f"Processing complete! Total frames: {frame_id}")
    logger.info(f"Results saved to: {result_folder}")


def main():
    # ==================== CONFIGURATION - EDIT THESE VALUES ====================
    args = Args()
    # Input/Output
    video_path = "./data/small_bird.mp4"  # Path to input video file
    output_folder = "results/predictions"  # Output folder for results
    
    # Model
    config_file = osp.join(_PROJECT_ROOT, "mmyolo/configs/yolov8/yolov8_s.py")  # Path to YOLO config file
    checkpoint_file = osp.join(_PROJECT_ROOT, "checkpoint/yolov8_s.pth")  # Path to model checkpoint
    args.device = "cpu"  # Device to run on: "cuda" or "cpu"
    args.fp16 = False  # Use FP16 inference
    args.tta = False  # Use test time augmentation
    
    # Detection parameters
    args.conf = 0.1  # Detection confidence threshold
    
    # Tracking parameters
    args.track_thresh = 0.25  # Detection confidence threshold for tracking
    args.track_thresh_low = 0.1  # Low detection confidence threshold
    args.iou_thresh = 0.25  # IOU threshold for matching
    args.iou_thresh_decrease = 0.08  # IOU threshold decrease
    args.min_hits = 1  # Minimum hits to create track
    args.deltat = 1  # Time step difference
    args.min_box_area = 10  # Minimum box area to filter tiny boxes
    args.asso = "diou_expand"  # Association function: iou/giou/diou/ciou/diou_expand
    args.use_byte = True  # Use ByteTrack algorithm
    
    # Visualization
    args.show_visualization = True  # Show real-time visualization (set to False for headless mode)
    args.show_detections = False  # Show detection boxes (gray) in addition to tracks
    args.show_tracks = True  # Show tracking boxes with IDs
    args.show_trajectories = True  # Show trajectory paths for tracked objects
    args.trajectory_window = 30  # Number of frames to show in trajectory (higher = longer trails)

    # ============================================================================
    
    logger.info(f"Running on device: {args.device}")
    logger.info(f"Input video: {video_path}")
    logger.info(f"Output folder: {output_folder}")
    
    # Check if video exists
    if not osp.exists(video_path):
        logger.error(f"Video file not found: {video_path}")
        return
    
    # Check if checkpoint exists
    if not osp.exists(checkpoint_file):
        logger.error(f"Checkpoint file not found: {checkpoint_file}")
        return
    
    # Create output folder
    os.makedirs(output_folder, exist_ok=True)
    
    # Process video
    process_video(video_path, output_folder, config_file, checkpoint_file, args)


if __name__ == "__main__":
    main()