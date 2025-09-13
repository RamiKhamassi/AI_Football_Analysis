import cv2
import numpy as np

class SpeedAndDistanceDrawer:
    """
    Draws player speed and distance information on video frames.
    """
    
    def __init__(self):
        """
        Initialize the SpeedAndDistanceDrawer with visualization parameters.
        """
        self.text_color = (255, 255, 255)  # White
        self.bg_color = (0, 0, 0, 0.5)     # Semi-transparent black
        self.header_color = (0, 165, 255)  # Orange
        
        # Stats box settings
        self.display_top_n = 3  # Number of players to show in stats
        self.box_width = 250
        self.box_height = 120
        self.top_padding = 80
        self.right_padding = 20
        
    def draw(self, video_frames, player_tracks, player_distances, player_speeds):
        """
        Draw speed and distance information on video frames.
        
        Args:
            video_frames: List of video frames.
            player_tracks: List of dictionaries with player positions.
            player_distances: List of dictionaries with player distances in meters.
            player_speeds: List of dictionaries with player speeds in km/h.
            
        Returns:
            List of frames with speed and distance visualizations.
        """
        output_frames = []
        
        for frame_idx, frame in enumerate(video_frames):
            frame_copy = frame.copy()
            
            # Skip if no speed data for this frame
            if frame_idx >= len(player_speeds) or not player_speeds[frame_idx]:
                output_frames.append(frame_copy)
                continue
            
            # Draw speed and distance statistics
            frame_with_stats = self.draw_frame(
                frame_copy,
                frame_idx,
                player_tracks[frame_idx] if frame_idx < len(player_tracks) else {},
                player_distances[frame_idx] if frame_idx < len(player_distances) else {},
                player_speeds[frame_idx] if frame_idx < len(player_speeds) else {}
            )
            
            output_frames.append(frame_with_stats)
            
        return output_frames
        
    def draw_frame(self, frame, frame_idx, player_tracks, player_distances, player_speeds):
        """
        Draw speed and distance information on a single frame.
        
        Args:
            frame: Video frame as NumPy array.
            frame_idx: Index of the current frame.
            player_tracks: Dictionary with player positions for this frame.
            player_distances: Dictionary with player distances for this frame.
            player_speeds: Dictionary with player speeds for this frame.
            
        Returns:
            Frame with speed and distance visualizations.
        """
        h, w = frame.shape[:2]
        
        # Create semi-transparent overlay for stats box
        overlay = frame.copy()
        
        # Calculate stats box position (top-right corner)
        box_x = w - self.box_width - self.right_padding
        box_y = self.top_padding
        
        # Draw background rectangle
        cv2.rectangle(
            overlay,
            (box_x, box_y),
            (box_x + self.box_width, box_y + self.box_height),
            (0, 0, 0),
            -1
        )
        
        # Apply transparency
        alpha = 0.7
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Draw header
        cv2.putText(
            frame,
            "Player Speed & Distance Stats",
            (box_x + 10, box_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            self.header_color,
            2,
            cv2.LINE_AA
        )
        
        # Sort players by speed
        top_speeds = []
        for player_id, speed in player_speeds.items():
            if player_id in player_tracks:
                top_speeds.append((player_id, speed))
        
        top_speeds.sort(key=lambda x: x[1], reverse=True)
        top_speeds = top_speeds[:self.display_top_n]
        
        # Draw stats for top players
        y_offset = box_y + 50
        for i, (player_id, speed) in enumerate(top_speeds):
            # Get distance if available
            distance = player_distances.get(player_id, 0)
            
            # Draw player ID
            cv2.putText(
                frame,
                f"Player {player_id}:",
                (box_x + 10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.text_color,
                1,
                cv2.LINE_AA
            )
            
            # Draw speed
            cv2.putText(
                frame,
                f"Speed: {speed:.1f} km/h",
                (box_x + 120, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.text_color,
                1,
                cv2.LINE_AA
            )
            
            # Move to next line for distance
            y_offset += 20
            
            # Draw distance
            cv2.putText(
                frame,
                f"Distance: {distance:.1f} m",
                (box_x + 120, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                self.text_color,
                1,
                cv2.LINE_AA
            )
            
            # Move to next player
            y_offset += 30
            
        return frame