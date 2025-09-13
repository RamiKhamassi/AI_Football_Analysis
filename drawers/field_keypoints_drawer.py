import cv2
import numpy as np

class FieldKeypointsDrawer:
    """
    Draws football field keypoints on video frames.
    """
    
    def __init__(self):
        """
        Initialize the FieldKeypointsDrawer with visualization parameters.
        """
        self.keypoint_color = (0, 0, 255)  # Red
        self.text_color = (255, 255, 255)  # White
        self.keypoint_radius = 5
        self.text_offset = 10
        
    def draw(self, video_frames, keypoints_per_frame):
        """
        Draw field keypoints on video frames.
        
        Args:
            video_frames: List of video frames.
            keypoints_per_frame: List of keypoints for each frame.
            
        Returns:
            List of frames with keypoint visualizations.
        """
        output_frames = []
        
        for frame_idx, frame in enumerate(video_frames):
            # Skip if no keypoints for this frame
            if frame_idx >= len(keypoints_per_frame) or not keypoints_per_frame[frame_idx]:
                output_frames.append(frame.copy())
                continue
                
            frame_drawn = self.draw_frame(frame.copy(), keypoints_per_frame[frame_idx])
            output_frames.append(frame_drawn)
            
        return output_frames
        
    def draw_frame(self, frame, keypoints):
        """
        Draw keypoints on a single frame.
        
        Args:
            frame: Video frame as NumPy array.
            keypoints: List of keypoint coordinates for this frame.
            
        Returns:
            Frame with keypoint visualizations.
        """
        # Draw each keypoint
        for i, kp in enumerate(keypoints):
            if isinstance(kp, (list, tuple, np.ndarray)) and len(kp) >= 2:
                x, y = int(kp[0]), int(kp[1])
                
                # Draw circle
                cv2.circle(frame, (x, y), self.keypoint_radius, self.keypoint_color, -1)
                
                # Draw ID
                cv2.putText(
                    frame,
                    str(i),
                    (x + self.text_offset, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    self.text_color,
                    1,
                    cv2.LINE_AA
                )
                
        return frame