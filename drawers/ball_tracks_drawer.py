import cv2
import numpy as np

class BallTracksDrawer:
    """
    Draws football ball tracking visualizations on video frames.
    """
    
    def __init__(self):
        """
        Initialize the BallTracksDrawer with custom colors.
        """
        self.ball_color_in_possession = (0, 165, 255)  # Orange
        self.ball_color_free = (255, 255, 255)         # White for football
        
    def draw_triangle(self, frame, bbox, color):
        """
        Draw a triangle pointer for the football.
        
        Args:
            frame: Video frame as NumPy array.
            bbox: Bounding box coordinates [x1, y1, x2, y2].
            color: Color of the triangle (BGR).
            
        Returns:
            Frame with triangle visualization.
        """
        x1, y1, x2, y2 = map(int, bbox)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        
        # Triangle dimensions proportional to bbox
        width = max(8, (x2 - x1) // 2)
        height = max(8, (y2 - y1) // 2)
        
        # Define triangle points
        pts = np.array([
            [cx, cy - height],
            [cx - width // 2, cy + height // 2],
            [cx + width // 2, cy + height // 2]
        ], np.int32)
        
        # Draw filled triangle
        cv2.drawContours(frame, [pts], 0, color, -1)
        
        return frame
        
    def draw(self, video_frames, ball_tracks, ball_possession=None):
        """
        Draw ball tracks on video frames.
        
        Args:
            video_frames: List of video frames.
            ball_tracks: List of dictionaries with ball positions.
            ball_possession: List with player ID that has ball possession in each frame.
            
        Returns:
            List of frames with ball visualizations.
        """
        output_frames = []
        
        for frame_idx, frame in enumerate(video_frames):
            frame_copy = frame.copy()
            
            # Skip if no ball detections for this frame
            if frame_idx >= len(ball_tracks) or 1 not in ball_tracks[frame_idx]:
                output_frames.append(frame_copy)
                continue
                
            ball_dict = ball_tracks[frame_idx]
            
            # Draw ball for this frame
            if ball_dict[1]['bbox'] is not None:
                # Choose color based on possession
                if ball_possession and frame_idx < len(ball_possession) and ball_possession[frame_idx] != -1:
                    color = self.ball_color_in_possession
                else:
                    color = self.ball_color_free

                bbox = ball_dict[1]['bbox']

                # Draw bounding box around the ball (may be small, so ensure at least 4x4 size for visibility)
                x1, y1, x2, y2 = map(int, bbox)
                if x2 - x1 < 4:
                    pad = 2
                    x1 -= pad; x2 += pad
                if y2 - y1 < 4:
                    pad = 2
                    y1 -= pad; y2 += pad
                cv2.rectangle(frame_copy, (x1, y1), (x2, y2), color, 2)

                # Optional label
                label = "BALL"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
                cv2.rectangle(frame_copy, (x1, y1 - th - 6), (x1 + tw + 6, y1), color, -1)
                cv2.putText(frame_copy, label, (x1 + 3, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 1, cv2.LINE_AA)

                # Draw triangle pointer for direction/attention
                frame_copy = self.draw_triangle(frame_copy, bbox, color)
                
            output_frames.append(frame_copy)
            
        return output_frames