import os
import pickle
import sys

import cv2
import numpy as np
import pandas as pd
import supervision as sv
from ultralytics import YOLO

sys.path.append('../')
from utils.bbox_utils import get_center_of_bbox, get_bbox_width, get_foot_position
from utils.stubs_utils import read_stub, save_stub


class FootballTracker:
    """
    A unified tracker for players, referees, and the ball in a football match.
    Combines detection, tracking, and post-processing steps.
    """
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.tracker = sv.ByteTrack()
        # Class names from a typical football model might be:
        # {0: 'Player', 1: 'Ball', 2: 'Goalkeeper', 3: 'Referee'}
        # We will handle this dynamically from the model's names.

    def detect_frames(self, frames, batch_size=20, conf=0.1):
        """Run batched detection on a list of frames."""
        detections = []
        for i in range(0, len(frames), batch_size):
            detections_batch = self.model.predict(frames[i:i+batch_size], conf=conf)
            detections += detections_batch
        return detections

    def get_object_tracks(self, frames, read_from_stub=False, stub_path=None):
        """
        Get tracks for all objects (players, referees, ball) from video frames.
        """
        if read_from_stub and stub_path and os.path.exists(stub_path):
            with open(stub_path, 'rb') as f:
                tracks = pickle.load(f)
            print(f"Loaded tracks from stub: {stub_path}")
            return tracks

        detections = self.detect_frames(frames)

        tracks = {
            "players": [{} for _ in frames],
            "referees": [{} for _ in frames],
            "ball": [{} for _ in frames]
        }

        for frame_num, detection in enumerate(detections):
            cls_names = detection.names
            cls_names_inv = {v: k for k, v in cls_names.items()}

            detection_supervision = sv.Detections.from_ultralytics(detection)

            # Handle goalkeepers by mapping them to players
            if 'goalkeeper' in cls_names_inv:
                goalkeeper_cls_id = cls_names_inv['goalkeeper']
                player_cls_id = cls_names_inv.get('player', 0) # Default to 0 if 'player' not found
                for i, class_id in enumerate(detection_supervision.class_id):
                    if class_id == goalkeeper_cls_id:
                        detection_supervision.class_id[i] = player_cls_id
            
            # Track objects
            detection_with_tracks = self.tracker.update_with_detections(detection_supervision)

            # Populate our tracks structure
            player_cls_id = cls_names_inv.get('player', 0)
            referee_cls_id = cls_names_inv.get('referee', -1) # Use -1 if not present
            ball_cls_id = cls_names_inv.get('ball', -1)

            for frame_detection in detection_with_tracks:
                bbox = frame_detection[0].tolist()
                track_id = frame_detection[4]
                class_id = frame_detection[3]

                if class_id == player_cls_id:
                    tracks["players"][frame_num][track_id] = {"bbox": bbox}
                elif class_id == referee_cls_id:
                    tracks["referees"][frame_num][track_id] = {"bbox": bbox}

            # For ball, we don't use tracker ID, just take highest confidence detection
            if ball_cls_id != -1:
                max_conf = -1
                chosen_ball_bbox = None
                for i in range(len(detection.boxes)):
                    if detection.boxes.cls[i] == ball_cls_id:
                        if detection.boxes.conf[i] > max_conf:
                            max_conf = detection.boxes.conf[i]
                            chosen_ball_bbox = detection.boxes.xyxy[i].tolist()
                if chosen_ball_bbox:
                    tracks["ball"][frame_num][1] = {"bbox": chosen_ball_bbox}


        if stub_path:
            with open(stub_path, 'wb') as f:
                pickle.dump(tracks, f)
            print(f"Saved tracks to stub: {stub_path}")

        return tracks

    def interpolate_ball_positions(self, ball_tracks):
        """
        Interpolate missing ball positions using pandas.
        """
        ball_positions = [x.get(1, {}).get('bbox', []) for x in ball_tracks]
        df_ball = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        df_ball = df_ball.interpolate(limit_direction='both')
        df_ball = df_ball.bfill()

        # Reform the tracks structure
        interpolated_tracks = [{1: {"bbox": x}} if not np.isnan(x).any() else {} for x in df_ball.to_numpy().tolist()]
        return interpolated_tracks
