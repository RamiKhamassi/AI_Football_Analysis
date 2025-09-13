import sys
from typing import List, Dict, Optional

import numpy as np
import pandas as pd
from ultralytics import YOLO
import supervision as sv  # Uses ByteTrack for tracking

from utils.stubs_utils import save_stub, read_stub

sys.path.append("..")


class BallTracker:
    def __init__(self, model_path: str):
        """
        Initializes the YOLO-based football ball tracker.

        Args:
            model_path (str): Path to the trained YOLO model for football ball detection.
        """
        self.model = YOLO(model_path)
        self.ball_smoothing_window = 5  # Frames to smooth ball position
        # Lower confidence threshold a bit to avoid missed detections (football is small object)
        self.ball_confidence_threshold = 0.3
        self.interpolation_max_gap = 10  # Maximum frames to interpolate ball position

    def detect_frames(self, frames: List, conf: float = 0.5, batch_size: int = 20):
        """
        Detects objects in video frames using YOLO in batches.
        
        Args:
            frames (List): List of video frames as NumPy arrays.
            conf (float): Confidence threshold for detections.
            batch_size (int): Number of frames to process in each batch.
            
        Returns:
            List of detection results.
        """
        detections = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            preds = self.model.predict(batch, conf=conf)
            detections.extend(preds)
        return detections
        
    def get_object_tracks(
        self,
        frames: List,
        read_from_stub: bool = False,
        stub_path: Optional[str] = None
    ) -> List[Dict[int, Dict[str, List[float]]]]:
        """
        Detects and tracks the football ball across frames using YOLO + ByteTrack.
        
        Args:
            frames (List): List of video frames as NumPy arrays.
            read_from_stub (bool): Whether to read cached results from file.
            stub_path (str): Path to the cached results file.
            
        Returns:
            List of dictionaries containing ball positions for each frame.
        """
        # Try to read from stub if enabled
        if read_from_stub and stub_path:
            cached_tracks = read_stub(read_from_stub, stub_path)
            if cached_tracks:
                print(f"[BallTracker] Read tracks from stub: {stub_path}")
                return cached_tracks
                
        print("[BallTracker] Detecting football ball...")
        detections = self.detect_frames(frames)
        
        # Class ID mapping - in football we're looking for the ball specifically
        class_id_map = {"Ball": 1}  # Assuming 1 is the class ID for football ball
        
        # Initialize tracks with empty dictionaries for each frame
        tracks = [{} for _ in range(len(frames))]
        
        # Process detections for each frame
        for frame_num, detection in enumerate(detections):
            detection_result = detection.boxes.data.cpu().numpy()
            
            # Choose the ball detection with highest confidence
            max_confidence = -1
            chosen_bbox = None
            
            for i in range(len(detection_result)):
                bbox = detection_result[i][:4]
                confidence = detection_result[i][4]
                cls_id = int(detection_result[i][5])
                
                # Only consider ball detections
                if cls_id == class_id_map.get("Ball"):
                    if confidence > max_confidence:
                        max_confidence = confidence
                        chosen_bbox = bbox
            
            if chosen_bbox is not None:
                tracks[frame_num][1] = {'bbox': chosen_bbox}
        
        if stub_path:
            save_stub(stub_path, tracks)
            
        return tracks
        
    def remove_wrong_detections(
        self, 
        ball_positions: List[Dict[int, Dict[str, List[float]]]], 
        max_dist_per_frame: float = 25
    ) -> List[Dict[int, Dict[str, List[float]]]]:
        """
        Removes implausible ball detections based on motion constraints.
        
        Args:
            ball_positions (List): List of dictionaries with ball positions.
            max_dist_per_frame (float): Maximum allowed distance for ball movement between frames.
            
        Returns:
            Filtered list of ball positions.
        """
        filtered_positions = []
        last_valid_pos = None
        
        for frame_idx, frame_detections in enumerate(ball_positions):
            filtered_positions.append({})
            
            # If no ball detected in this frame, keep empty
            if 1 not in frame_detections or frame_detections[1]['bbox'] is None:
                continue
                
            current_pos = frame_detections[1]['bbox']
            
            # If this is the first valid detection, accept it
            if last_valid_pos is None:
                filtered_positions[frame_idx][1] = {'bbox': current_pos}
                last_valid_pos = current_pos
                continue
                
            # Calculate distance between current detection and last valid position
            last_center_x = (last_valid_pos[0] + last_valid_pos[2]) / 2
            last_center_y = (last_valid_pos[1] + last_valid_pos[3]) / 2
            current_center_x = (current_pos[0] + current_pos[2]) / 2
            current_center_y = (current_pos[1] + current_pos[3]) / 2
            
            dist = np.sqrt((current_center_x - last_center_x)**2 + 
                           (current_center_y - last_center_y)**2)
                           
            # Accept detection if distance is plausible
            if dist <= max_dist_per_frame:
                filtered_positions[frame_idx][1] = {'bbox': current_pos}
                last_valid_pos = current_pos
                
        return filtered_positions
        
    def interpolate_ball_positions(
        self, 
        ball_positions: List[Dict[int, Dict[str, List[float]]]]
    ) -> List[Dict[int, Dict[str, List[float]]]]:
        """
        Interpolates missing ball positions between valid detections.
        
        Args:
            ball_positions (List): List of dictionaries with ball positions.
            
        Returns:
            List with interpolated ball positions.
        """
        interpolated_positions = ball_positions.copy()
        
        # Create frame indices and corresponding ball centers
        valid_frames = []
        valid_centers = []
        
        for i, frame_detection in enumerate(ball_positions):
            if 1 in frame_detection and frame_detection[1]['bbox'] is not None:
                bbox = frame_detection[1]['bbox']
                center_x = (bbox[0] + bbox[2]) / 2
                center_y = (bbox[1] + bbox[3]) / 2
                valid_frames.append(i)
                valid_centers.append([center_x, center_y, bbox[2] - bbox[0], bbox[3] - bbox[1]])
                
        if not valid_centers:
            return interpolated_positions
            
        valid_centers = np.array(valid_centers)
        
        # For each frame without a ball detection, interpolate
        for i in range(len(ball_positions)):
            if 1 not in interpolated_positions[i] or interpolated_positions[i][1]['bbox'] is None:
                # Find nearest valid frames before and after current frame
                prev_frames = [f for f in valid_frames if f < i]
                next_frames = [f for f in valid_frames if f > i]
                
                if prev_frames and next_frames:
                    # Interpolate between closest valid frames
                    prev_idx = valid_frames.index(max(prev_frames))
                    next_idx = valid_frames.index(min(next_frames))
                    
                    prev_frame = valid_frames[prev_idx]
                    next_frame = valid_frames[next_idx]
                    
                    weight = (i - prev_frame) / (next_frame - prev_frame)
                    
                    # Interpolate center and dimensions
                    interp_center_x = valid_centers[prev_idx][0] * (1 - weight) + valid_centers[next_idx][0] * weight
                    interp_center_y = valid_centers[prev_idx][1] * (1 - weight) + valid_centers[next_idx][1] * weight
                    interp_width = valid_centers[prev_idx][2] * (1 - weight) + valid_centers[next_idx][2] * weight
                    interp_height = valid_centers[prev_idx][3] * (1 - weight) + valid_centers[next_idx][3] * weight
                    
                    # Convert back to bbox format
                    x1 = interp_center_x - interp_width / 2
                    y1 = interp_center_y - interp_height / 2
                    x2 = interp_center_x + interp_width / 2
                    y2 = interp_center_y + interp_height / 2
                    
                    interpolated_positions[i][1] = {'bbox': np.array([x1, y1, x2, y2])}
                    
                elif prev_frames:
                    # If only previous frames are available, use the last valid one
                    prev_idx = valid_frames.index(max(prev_frames))
                    bbox = ball_positions[valid_frames[prev_idx]][1]['bbox']
                    interpolated_positions[i][1] = {'bbox': bbox}
                    
                elif next_frames:
                    # If only next frames are available, use the first valid one
                    next_idx = valid_frames.index(min(next_frames))
                    bbox = ball_positions[valid_frames[next_idx]][1]['bbox']
                    interpolated_positions[i][1] = {'bbox': bbox}
                    
        return interpolated_positions
        
    def track_frame(self, frame):
        """
        Tracks the football ball in a single frame.
        
        Args:
            frame: A single video frame as NumPy array.
            
        Returns:
            Tuple of (detection, tracks) where:
                - detection is the raw YOLO detection result
                - tracks is a dictionary of tracked ball objects {track_id: bbox}
        """
        # Detect ball in the frame
        detection = self.model.predict(frame, conf=self.ball_confidence_threshold)[0]
        
        frame_tracks = {}

        # Class ID mapping (COCO sports ball = 32)
        BALL_CLASS_ID = 32
        
        # Find highest confidence ball detection
        highest_conf_ball = None
        highest_conf = 0
        
        for i, (bbox, conf, cls_id) in enumerate(zip(
            detection.boxes.xyxy.cpu().numpy(),
            detection.boxes.conf.cpu().numpy(),
            detection.boxes.cls.cpu().numpy()
        )):
            if cls_id == BALL_CLASS_ID and conf >= self.ball_confidence_threshold:
                if conf > highest_conf:
                    highest_conf_ball = bbox
                    highest_conf = conf
        
        # If ball detected with sufficient confidence
        if highest_conf_ball is not None:
            frame_tracks[1] = {"bbox": highest_conf_ball, "conf": float(highest_conf)}
        
        return detection, frame_tracks