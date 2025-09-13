import cv2
import numpy as np

class FrameNumberDrawer:
    """Draw frame index and elapsed time (mm:SS) on frames."""
    def __init__(self, fps: float = 30.0, total_frames: int | None = None):
        self.text_color = (255, 255, 255)
        self.bg_color = (0, 0, 0)
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.6
        self.thickness = 2
        self.padding = 5
        self.fps = fps if fps > 0 else 30.0
        self.total_frames = total_frames
        
    def draw(self, video_frames):
        """
        Draw frame numbers on video frames.
        
        Args:
            video_frames: List of video frames.
            
        Returns:
            List of frames with frame number visualizations.
        """
        output_frames = []
        
        for frame_idx, frame in enumerate(video_frames):
            frame_drawn = self.draw_frame(frame.copy(), frame_idx)
            output_frames.append(frame_drawn)
            
        return output_frames
        
    def draw_frame(self, frame, frame_idx):
        """
        Draw frame number on a single frame.
        
        Args:
            frame: Video frame as NumPy array.
            frame_idx: Index of the current frame.
            
        Returns:
            Frame with frame number visualization.
        """
        h, w = frame.shape[:2]
        
        # Compute elapsed time
        seconds = frame_idx / self.fps
        mm = int(seconds // 60)
        ss = int(seconds % 60)
        time_str = f"{mm:02d}:{ss:02d}"
        if self.total_frames:
            total_sec = self.total_frames / self.fps
            t_mm = int(total_sec // 60)
            t_ss = int(total_sec % 60)
            time_str = f"{time_str}/{t_mm:02d}:{t_ss:02d}"
        text = f"F:{frame_idx} {time_str}"
        
        # Get text size
        (text_w, text_h), baseline = cv2.getTextSize(
            text,
            self.font,
            self.font_scale,
            self.thickness
        )
        
        # Calculate position (top-right corner)
        text_x = w - text_w - self.padding * 2
        text_y = text_h + self.padding * 2
        
        # Draw background rectangle
        cv2.rectangle(
            frame,
            (text_x - self.padding, text_y - text_h - self.padding),
            (text_x + text_w + self.padding, text_y + self.padding),
            self.bg_color,
            -1  # Filled
        )
        
        # Draw text
        cv2.putText(
            frame,
            text,
            (text_x, text_y),
            self.font,
            self.font_scale,
            self.text_color,
            self.thickness,
            cv2.LINE_AA
        )
        
        return frame