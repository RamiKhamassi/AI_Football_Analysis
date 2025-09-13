import sys
import numpy as np
from typing import List, Dict, Optional

from ultralytics import YOLO
import supervision as sv  # Uses ByteTrack for tracking

from utils.stubs_utils import save_stub, read_stub

sys.path.append("..")


class PlayerTracker:
    def __init__(self, model_path: str):
        """
        Initializes the PlayerTracker with a YOLO model and ByteTrack tracker.
        
        Args:
            model_path (str): Path to the trained YOLO model for football player detection.
        """
        self.model = YOLO(model_path)
        
    def detect_frames(self, frames: List, conf: float = 0.5, batch_size: int = 20):
        """
        Detects players in video frames using YOLO in batches.
        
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
        Tracks football player objects across video frames using ByteTrack.
        
        Args:
            frames (List): List of video frames as NumPy arrays.
            read_from_stub (bool): Whether to read cached results from file.
            stub_path (str): Path to the cached results file.
            
        Returns:
            List of dictionaries containing tracked player positions for each frame.
        """
        # Try to read from stub if enabled
        if read_from_stub and stub_path:
            cached_tracks = read_stub(read_from_stub, stub_path)
            if cached_tracks:
                print(f"[PlayerTracker] Read tracks from stub: {stub_path}")
                return cached_tracks
                
        print("[PlayerTracker] Detecting players...")
        detections = self.detect_frames(frames)
        
        print("[PlayerTracker] Tracking players...")
        # Tune ByteTrack for football: allow longer occlusions and slightly lower activation threshold
        byte_tracker = sv.ByteTrack(
            track_activation_threshold=0.15,      # allow lower-conf detections to initiate tracks
            lost_track_buffer=60,                 # tolerate ~2s at 30fps of occlusion
            minimum_matching_threshold=0.75,      # a bit lower to keep continuity
            frame_rate=30,
            minimum_consecutive_frames=2          # require 2 frames before confirming a track
        )
        tracks = []
        
        # Class ID mapping
        class_id_map = {"player": 0}  # Assuming 0 is the class ID for football players
        
        for frame_idx, detection in enumerate(detections):
            frame_tracks = {}
            
            # Get detections from the YOLO model
            detection_result = detection.boxes.data.cpu().numpy()
            
            # Update tracker
            detections_as_sv = sv.Detections.from_ultralytics(detection)
            detections_tracked = byte_tracker.update_with_detections(detections_as_sv)
            
            # Convert tracked detections to our format
            for i, (track_id, bbox, conf, cls_id) in enumerate(zip(
                detections_tracked.tracker_id,
                detections_tracked.xyxy,
                detections_tracked.confidence,
                detections_tracked.class_id
            )):
                if cls_id == class_id_map.get("player"):
                    frame_tracks[track_id] = {"bbox": bbox}
            
            tracks.append(frame_tracks)
            
        # Save to stub
        if stub_path:
            save_stub(stub_path, tracks)
            
        return tracks
        
    def track_frame(self, frame):
        """
        Enhanced track players in a single frame with better filtering.
        
        Args:
            frame: Video frame as a NumPy array.
            
        Returns:
            Tuple of (detections, tracks).
        """
        # Run detection on the frame with higher confidence threshold
        detection = self.model.predict(frame, conf=0.4)[0]  # Increased from 0.5
        
        # Initialize ByteTrack if not already initialized
        if not hasattr(self, 'byte_tracker'):
            self.byte_tracker = sv.ByteTrack(
                track_activation_threshold=0.15,
                lost_track_buffer=60,
                minimum_matching_threshold=0.75,
                frame_rate=30,
                minimum_consecutive_frames=2
            )
            
        # Convert detection to supervision format
        detection_sv = sv.Detections.from_ultralytics(detection)
        
        # Simple filtering to max 22 players without complex re-indexing
        if len(detection_sv.xyxy) > 22:
            # Sort by confidence and keep top 22
            if detection_sv.confidence is not None:
                sorted_indices = np.argsort(detection_sv.confidence)[::-1][:22]
                detection_sv = sv.Detections(
                    xyxy=detection_sv.xyxy[sorted_indices],
                    confidence=detection_sv.confidence[sorted_indices],
                    class_id=detection_sv.class_id[sorted_indices] if detection_sv.class_id is not None else None,
                    tracker_id=detection_sv.tracker_id[sorted_indices] if detection_sv.tracker_id is not None else None,
                    data={}
                )
        
        # Update tracker with filtered detections
        detections_tracked = self.byte_tracker.update_with_detections(detection_sv)
        
        # Convert tracked detections to dictionary format
        tracks = {}
        
        # Class ID for players (0 is person in default YOLO model)
        player_class_id = 0
        
        # Process each tracked detection
        for i, (track_id, bbox, conf, cls_id) in enumerate(zip(
            detections_tracked.tracker_id,
            detections_tracked.xyxy,
            detections_tracked.confidence,
            detections_tracked.class_id
        )):
            if cls_id == player_class_id:
                tracks[int(track_id)] = bbox.tolist()
        
        return detection, tracks