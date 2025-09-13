import os
import cv2
import numpy as np
import supervision as sv
from typing import Dict, List, Optional

try:
    # Lazy import to avoid circular issues if any
    from utils.video_utils import VideoUtils
except Exception:
    VideoUtils = None

class SpeedDistanceCalculator:
    """
    Calculates speed and distance metrics for players in a football match.
    """
    
    def __init__(self, field_dimensions=(105, 68), fps=30, pixel_ratio=None):
        """
        Initialize the SpeedDistanceCalculator with field dimensions and video parameters.
        
        Args:
            field_dimensions (tuple): Standard football field dimensions in meters (length, width).
            fps (int): Frames per second of the video.
            pixel_ratio (float): Ratio of pixels to meters (calculated automatically if None).
        """
        self.field_length = field_dimensions[0]  # Standard football field length in meters
        self.field_width = field_dimensions[1]   # Standard football field width in meters
        self.fps = fps
        self.pixel_ratio = pixel_ratio  # legacy fallback when no homography
        self.use_homography = True  # toggle: if False reverts to pixel_ratio path
        self.last_homography = None
        self.last_homography_inv = None
        
        # For storing calculated metrics
        self.player_distances = []  # List of dictionaries (player_id -> distance in meters)
        self.player_speeds = []     # List of dictionaries (player_id -> speed in km/h)
        self.total_distances = {}   # Cumulative distance per player (player_id -> total distance)
        
        # For smoothing calculations
        self.position_history = {}  # Last known positions (player_id -> position)
        self.speed_history = {}     # For smoothing speed calculations (player_id -> list of speeds)
        self.smoothing_window = 5   # Number of frames to use for smoothing speeds
    
    def calculate_pixel_ratio(self, frame_shape, field_keypoints=None):
        """
        Calculate the ratio of pixels to meters based on field dimensions.
        
        Args:
            frame_shape (tuple): Shape of the video frame (height, width).
            field_keypoints (dict): Optional keypoints of field for more accurate calculation.
            
        Returns:
            float: Ratio of pixels to meters.
        """
        if field_keypoints is not None:
            # Use field keypoints for more accurate calculation
            # Example: calculate the diagonal distance in pixels between opposite corners
            # and compare to the actual diagonal in meters
            # This would require field keypoints to be detected
            pass
        else:
            # Simple approximation based on frame dimensions
            frame_height, frame_width = frame_shape[:2]
            
            # Assume the field occupies most of the frame
            # Allow for some margin (90% of frame)
            visible_field_width = frame_width * 0.9
            
            # Calculate pixels per meter
            self.pixel_ratio = visible_field_width / self.field_width
            
        return self.pixel_ratio
    
    def reset(self):
        """
        Reset all calculated metrics.
        """
        self.player_distances = []
        self.player_speeds = []
        self.total_distances = {}
        self.position_history = {}
        self.speed_history = {}
    
    def process_frame(self, player_tracks: Dict[int, List[float]], frame_idx: int, frame_shape=None, homography: Optional[np.ndarray] = None):
        """
        Process a single frame to calculate player speeds and distances.
        
        Args:
            player_tracks (dict): Dictionary mapping player IDs to bounding boxes.
            frame_idx (int): Index of the current frame.
            frame_shape (tuple): Shape of the video frame (height, width).
            
        Returns:
            tuple: (distances_dict, speeds_dict) for the current frame.
        """
        # Update homography if provided
        if homography is not None:
            self.last_homography = homography
            try:
                self.last_homography_inv = np.linalg.inv(homography)
            except Exception:
                self.last_homography_inv = None

        # Calculate pixel ratio if homography not used
        if (not self.use_homography or self.last_homography is None) and self.pixel_ratio is None and frame_shape is not None:
            self.calculate_pixel_ratio(frame_shape)
            
        # Initialize metrics dictionaries for this frame
        frame_distances = {}
        frame_speeds = {}
        
        # Process each player in the current frame
        # Collect centers for batch projection if homography available
        centers = []
        player_ids = []
        for player_id, bbox in player_tracks.items():
            center_x = (bbox[0] + bbox[2]) / 2.0
            center_y = (bbox[1] + bbox[3]) / 2.0
            centers.append((center_x, center_y))
            player_ids.append(player_id)

        projected_centers = None
        if self.use_homography and self.last_homography is not None and centers:
            if VideoUtils is not None:
                projected_centers = VideoUtils.image_points_to_field(centers, self.last_homography)
            else:
                pts = np.array(centers, dtype=np.float32).reshape(-1,1,2)
                projected_centers = cv2.perspectiveTransform(pts, self.last_homography).reshape(-1,2)

        for idx, player_id in enumerate(player_ids):
            if projected_centers is not None:
                current_pos = tuple(projected_centers[idx])  # in meters already
            else:
                # fallback pixel coordinate center (will use pixel_ratio conversion)
                current_pos = centers[idx]
            
            # If player was seen in previous frame, calculate distance and speed
            if player_id in self.position_history:
                prev_pos = self.position_history[player_id]
                
                # Distance in meters directly if using homography; else convert via pixel_ratio
                if projected_centers is not None:
                    meter_distance = float(np.linalg.norm(np.array(current_pos) - np.array(prev_pos)))
                else:
                    pixel_distance = np.sqrt(
                        (current_pos[0] - prev_pos[0])**2 + 
                        (current_pos[1] - prev_pos[1])**2
                    )
                    meter_distance = pixel_distance / self.pixel_ratio if self.pixel_ratio else 0.0
                
                # Calculate speed in meters per second
                meters_per_second = meter_distance * self.fps
                
                # Convert to km/h
                km_per_hour = meters_per_second * 3.6
                # Clamp implausible sprint outliers (likely tracking jitter) to 45 km/h
                if km_per_hour > 45:
                    km_per_hour = 45.0
                
                # Apply smoothing to speed calculation
                if player_id not in self.speed_history:
                    self.speed_history[player_id] = []
                
                # Add current speed to history
                self.speed_history[player_id].append(km_per_hour)
                
                # Keep only the last N values
                if len(self.speed_history[player_id]) > self.smoothing_window:
                    self.speed_history[player_id].pop(0)
                
                # Calculate smoothed speed
                smoothed_speed = sum(self.speed_history[player_id]) / len(self.speed_history[player_id])
                
                # Update cumulative distance
                if player_id not in self.total_distances:
                    self.total_distances[player_id] = 0
                self.total_distances[player_id] += meter_distance
                
                # Store results for this frame
                frame_distances[player_id] = self.total_distances[player_id]
                frame_speeds[player_id] = smoothed_speed
            
            # Update position history
            self.position_history[player_id] = current_pos
        
        # Store frame results
        self.player_distances.append(frame_distances)
        self.player_speeds.append(frame_speeds)
        
        return frame_distances, frame_speeds
    
    def process_video(self, player_tracks_list, video_shape, homographies_per_frame: Optional[List[np.ndarray]] = None):
        """
        Process all frames in a video to calculate player speeds and distances.
        
        Args:
            player_tracks_list (list): List of dictionaries with player tracking information.
            video_shape (tuple): Shape of the video frames (height, width).
            
        Returns:
            tuple: (player_distances, player_speeds) lists for all frames.
        """
        # Reset metrics
        self.reset()
        
        # Calculate pixel ratio once if homography not provided
        if not self.use_homography:
            self.calculate_pixel_ratio(video_shape)
        
        # Process each frame
        for frame_idx, player_tracks in enumerate(player_tracks_list):
            H = None
            if homographies_per_frame is not None and frame_idx < len(homographies_per_frame):
                H = homographies_per_frame[frame_idx]
            self.process_frame(player_tracks, frame_idx, video_shape, homography=H)
        
        return self.player_distances, self.player_speeds
    
    def get_player_stats(self):
        """
        Get summary statistics for all players.
        
        Returns:
            dict: Dictionary with player statistics.
        """
        stats = {}
        
        # Calculate stats for each player
        for player_id in self.total_distances:
            # Get max speed for player
            max_speed = 0
            for frame_speeds in self.player_speeds:
                if player_id in frame_speeds:
                    max_speed = max(max_speed, frame_speeds[player_id])
            
            # Calculate average speed
            speed_values = []
            for frame_speeds in self.player_speeds:
                if player_id in frame_speeds:
                    speed_values.append(frame_speeds[player_id])
            
            avg_speed = sum(speed_values) / len(speed_values) if speed_values else 0
            
            # Store player stats
            stats[player_id] = {
                'total_distance': self.total_distances[player_id],
                'max_speed': max_speed,
                'avg_speed': avg_speed
            }
            
        return stats