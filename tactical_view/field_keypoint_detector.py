import numpy as np
import cv2

class FieldKeypointDetector:
    """
    Detects key points on a football field for perspective transformation and metric calculations.
    """
    
    def __init__(self, config=None):
        """
        Initialize the field keypoint detector.
        
        Args:
            config: Configuration parameters.
        """
        self.config = config
        
        # Standard football field dimensions in meters
        self.field_length = 105  # length
        self.field_width = 68    # width
        
        # Field keypoints (will be set during detection)
        self.field_keypoints = None
        
        # Field mask (will be set during detection)
        self.field_mask = None
        
    def detect_field(self, frame):
        """
        Detect the football field in the frame and create a mask.
        
        Args:
            frame: Input video frame.
            
        Returns:
            Binary mask of the detected field.
        """
        # Convert to HSV for better color segmentation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Green field color range in HSV
        # These values may need adjustment based on lighting conditions
        lower_green = np.array([35, 50, 50])
        upper_green = np.array([90, 255, 255])
        
        # Create mask for green field
        field_mask = cv2.inRange(hsv, lower_green, upper_green)
        
        # Apply morphological operations to clean up the mask
        kernel = np.ones((5, 5), np.uint8)
        field_mask = cv2.morphologyEx(field_mask, cv2.MORPH_CLOSE, kernel)
        field_mask = cv2.morphologyEx(field_mask, cv2.MORPH_OPEN, kernel)
        
        # Find contours to get the field shape
        contours, _ = cv2.findContours(field_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # If no contours found, return the original mask
        if not contours:
            self.field_mask = field_mask
            return field_mask
        
        # Find the largest contour (assuming it's the field)
        field_contour = max(contours, key=cv2.contourArea)
        
        # Create a new mask with just the largest contour
        clean_field_mask = np.zeros_like(field_mask)
        cv2.drawContours(clean_field_mask, [field_contour], 0, 255, -1)
        
        self.field_mask = clean_field_mask
        return clean_field_mask
    
    def detect_lines(self, frame, field_mask=None):
        """
        Detect field lines for keypoint detection.
        
        Args:
            frame: Input video frame.
            field_mask: Optional pre-computed field mask.
            
        Returns:
            List of detected line segments.
        """
        # Use provided mask or detect field
        mask = field_mask if field_mask is not None else self.detect_field(frame)
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply mask to grayscale image
        masked_gray = cv2.bitwise_and(gray, gray, mask=mask)
        
        # Threshold to detect white lines
        _, thresh = cv2.threshold(masked_gray, 180, 255, cv2.THRESH_BINARY)
        
        # Edge detection
        edges = cv2.Canny(thresh, 50, 150, apertureSize=3)
        
        # Line detection
        lines = cv2.HoughLinesP(
            edges, 1, np.pi/180, threshold=50,
            minLineLength=50, maxLineGap=10
        )
        
        return lines if lines is not None else []
    
    def find_field_corners(self, frame):
        """
        Find the four corners of the football field.
        
        Args:
            frame: Input video frame.
            
        Returns:
            Dictionary with field corner points.
        """
        # Detect field and lines
        field_mask = self.detect_field(frame)
        lines = self.detect_lines(frame, field_mask)
        
        if lines is None or len(lines) == 0:
            return None
        
        # Find contours of the field mask
        contours, _ = cv2.findContours(field_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
            
        # Get the largest contour
        field_contour = max(contours, key=cv2.contourArea)
        
        # Approximate the contour to find corners
        epsilon = 0.02 * cv2.arcLength(field_contour, True)
        approx = cv2.approxPolyDP(field_contour, epsilon, True)
        
        # If we don't get exactly 4 corners, use a different approach
        if len(approx) != 4:
            # Find the convex hull
            hull = cv2.convexHull(field_contour)
            
            # Approximate the hull
            epsilon = 0.02 * cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, epsilon, True)
            
            # If still not 4 corners, use extremes
            if len(approx) != 4:
                # Get extreme points
                leftmost = tuple(field_contour[field_contour[:, :, 0].argmin()][0])
                rightmost = tuple(field_contour[field_contour[:, :, 0].argmax()][0])
                topmost = tuple(field_contour[field_contour[:, :, 1].argmin()][0])
                bottommost = tuple(field_contour[field_contour[:, :, 1].argmax()][0])
                
                # Create approximate corners
                h, w = frame.shape[:2]
                corners = np.array([
                    [leftmost[0], topmost[1]],
                    [rightmost[0], topmost[1]],
                    [rightmost[0], bottommost[1]],
                    [leftmost[0], bottommost[1]]
                ])
            else:
                # Extract corners from approx
                corners = np.array([pt[0] for pt in approx])
        else:
            # Extract corners from approx
            corners = np.array([pt[0] for pt in approx])
        
        # Sort corners to ensure consistent order: top-left, top-right, bottom-right, bottom-left
        corners = self._sort_corners(corners)
        
        # Create field keypoints dictionary
        field_keypoints = {
            'top_left': corners[0].tolist(),
            'top_right': corners[1].tolist(),
            'bottom_right': corners[2].tolist(),
            'bottom_left': corners[3].tolist()
        }
        
        self.field_keypoints = field_keypoints
        return field_keypoints
    
    def _sort_corners(self, corners):
        """
        Sort corners in clockwise order: top-left, top-right, bottom-right, bottom-left.
        
        Args:
            corners: List of corner points.
            
        Returns:
            Sorted corners.
        """
        # Calculate center of corners
        center = np.mean(corners, axis=0)
        
        # Function to calculate angle from center
        def calc_angle(pt):
            return np.arctan2(pt[1] - center[1], pt[0] - center[0])
        
        # Sort corners based on angle
        return sorted(corners, key=calc_angle)
    
    def get_homography_matrix(self, field_keypoints=None):
        """
        Calculate homography matrix for perspective transformation.
        
        Args:
            field_keypoints: Dictionary with field corner points.
            
        Returns:
            Homography matrix.
        """
        if field_keypoints is None:
            field_keypoints = self.field_keypoints
            
        if field_keypoints is None:
            return None
            
        # Source points from detected corners
        src_pts = np.array([
            field_keypoints['top_left'],
            field_keypoints['top_right'],
            field_keypoints['bottom_right'],
            field_keypoints['bottom_left']
        ], dtype=np.float32)
        
        # Destination points for a rectangle representing the field in real meters.
        # Mapping directly to (0,0)-(field_length, field_width) allows projected points to be in meters.
        dst_width = float(self.field_length)
        dst_height = float(self.field_width)

        dst_pts = np.array([
            [0.0, 0.0],
            [dst_width, 0.0],
            [dst_width, dst_height],
            [0.0, dst_height]
        ], dtype=np.float32)
        
        # Calculate homography matrix
        H, _ = cv2.findHomography(src_pts, dst_pts)
        
        return H
    
    def detect_field_keypoints(self, frame):
        """
        Detect all field keypoints including corners, center circle, and penalty areas.
        
        Args:
            frame: Input video frame.
            
        Returns:
            Dictionary with field keypoints.
        """
        # First find field corners
        corners = self.find_field_corners(frame)
        if corners is None:
            return None
            
        # Get homography matrix
        H = self.get_homography_matrix(corners)
        if H is None:
            return None
            
        # Additional keypoints could be detected here
        # For now, we'll just use corners and calculate standard positions
        
        # Standard football field has a center circle with 9.15m radius
        # and penalty areas that are 16.5m from goal line and 40.3m wide
        
        # Calculate virtual keypoints based on field dimensions
        field_keypoints = corners.copy()
        
        # Add center point
        center_x = (corners['top_left'][0] + corners['top_right'][0] + 
                   corners['bottom_left'][0] + corners['bottom_right'][0]) / 4
        center_y = (corners['top_left'][1] + corners['top_right'][1] + 
                   corners['bottom_left'][1] + corners['bottom_right'][1]) / 4
        field_keypoints['center'] = [int(center_x), int(center_y)]
        
        # More detailed keypoints could be added here
        
        self.field_keypoints = field_keypoints
        return field_keypoints
    
    def process_video(self, video_frames, detect_each_frame=False):
        """
        Process a video to detect field keypoints.
        
        Args:
            video_frames: List of video frames.
            detect_each_frame: Whether to detect keypoints on each frame.
            
        Returns:
            List of field keypoints for each frame.
        """
        keypoints_list = []
        
        if detect_each_frame:
            # Detect keypoints on each frame
            for frame in video_frames:
                keypoints = self.detect_field_keypoints(frame)
                keypoints_list.append(keypoints)
        else:
            # Detect keypoints on first frame and use for all frames
            first_frame = video_frames[0]
            keypoints = self.detect_field_keypoints(first_frame)
            keypoints_list = [keypoints] * len(video_frames)
            
        return keypoints_list