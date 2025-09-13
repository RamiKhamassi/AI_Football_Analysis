import os
import cv2
import numpy as np

class VideoUtils:
    """
    Utility class for video operations such as reading and saving videos.
    """
    
    def load_video(self, video_path):
        """
        Load a video and return its properties.
        
        Args:
            video_path (str): Path to the video file.
            
        Returns:
            Tuple of (VideoCapture, fps, total_frames, width, height)
        """
        if not os.path.exists(video_path):
            print(f"Video file not found: {video_path}")
            return None, 0, 0, 0, 0
            
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        return cap, fps, total_frames, width, height
    
    def read_video(self, video_path):
        """
        Read a video file and return a list of frames.
        
        Args:
            video_path (str): Path to the video file.
            
        Returns:
            List of video frames as NumPy arrays.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
            
        frames = []
        cap = cv2.VideoCapture(video_path)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
            
        cap.release()
        print(f"Read {len(frames)} frames from {video_path}")
        return frames
        
    def save_video(self, output_frames, output_path, fps=24.0):
        """
        Save a list of frames as a video file.
        
        Args:
            output_frames (List): List of frames to save.
            output_path (str): Path where to save the video.
            fps (float): Frames per second for the output video.
        """
        dir_name = os.path.dirname(output_path)
        if not os.path.exists(dir_name):
            os.makedirs(dir_name, exist_ok=True)
            
        # Use 'mp4v' codec for MP4 format
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        
        # Ensure the output_path ends with .mp4
        if not output_path.endswith('.mp4'):
            output_path += '.mp4'
            
        height, width = output_frames[0].shape[:2]
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in output_frames:
            out.write(frame)
        out.release()
        
        print(f"Video saved to {output_path}")

    # --- Homography / Projection Helpers ---
    @staticmethod
    def image_points_to_field(points, H):
        """Project image (pixel) points to field-plane (meters) using homography.

        Args:
            points (List[Tuple[float,float]]): list of (x,y) pixel coordinates.
            H (np.ndarray): 3x3 homography matrix mapping image -> field meters.
        Returns:
            np.ndarray: Nx2 array of field coordinates in meters (float32). If H is None, returns zeros.
        """
        if H is None or points is None or len(points) == 0:
            return np.zeros((0,2), dtype=np.float32)
        pts = np.array(points, dtype=np.float32).reshape(-1,1,2)
        projected = cv2.perspectiveTransform(pts, H).reshape(-1,2)
        return projected.astype(np.float32)

    @staticmethod
    def field_points_to_image(points, H_inv):
        """Project field-plane points (meters) back to image pixel coordinates.

        Args:
            points (List[Tuple[float,float]]): field coordinates.
            H_inv (np.ndarray): inverse homography (field -> image).
        Returns:
            np.ndarray: Nx2 array of pixel coordinates (float32)."""
        if H_inv is None or points is None or len(points) == 0:
            return np.zeros((0,2), dtype=np.float32)
        pts = np.array(points, dtype=np.float32).reshape(-1,1,2)
        projected = cv2.perspectiveTransform(pts, H_inv).reshape(-1,2)
        return projected.astype(np.float32)