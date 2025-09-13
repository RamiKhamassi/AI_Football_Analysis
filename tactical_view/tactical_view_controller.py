import os
import cv2
import numpy as np
from .field_keypoint_detector import FieldKeypointDetector

class TacticalViewController:
    """
    Creates a top-down tactical view of the football field with player positions.
    """
    
    def __init__(self, field_dimensions=(105, 68), field_color=(30, 120, 30)):
        """
        Initialize the tactical view controller.
        
        Args:
            field_dimensions (tuple): Football field dimensions in meters (length, width).
            field_color (tuple): BGR color of the field.
        """
        self.field_length = field_dimensions[0]
        self.field_width = field_dimensions[1]
        self.field_color = field_color
        
        # Field keypoint detector for perspective transformation
        self.keypoint_detector = FieldKeypointDetector()
        
        # View parameters
        self.view_width = 600
        self.view_height = int(self.view_width * (self.field_width / self.field_length))
        self.scaling_factor = self.view_width / self.field_length
        
        # Field markings colors
        self.line_color = (255, 255, 255)  # White
        self.team_a_color = (0, 0, 255)    # Red
        self.team_b_color = (255, 0, 0)    # Blue
        self.ball_color = (0, 165, 255)    # Orange
        
        # Line thickness
        self.line_thickness = 2
        self.player_radius = 8
        self.ball_radius = 5
        
        # Homography matrix for perspective transformation
        self.homography_matrix = None
    
    def create_field_base(self):
        """
        Create a base image of an empty football field with markings.
        
        Returns:
            NumPy array of the field image.
        """
        # Create an empty green field
        field = np.ones((self.view_height, self.view_width, 3), dtype=np.uint8)
        field[:, :] = self.field_color
        
        # Scale meters to pixels
        scale = self.scaling_factor
        
        # Field dimensions in pixels
        field_length_px = int(self.field_length * scale)
        field_width_px = int(self.field_width * scale)
        
        # Center point
        center_x = field_length_px // 2
        center_y = field_width_px // 2
        
        # Draw outer boundary
        cv2.rectangle(
            field, 
            (0, 0), 
            (field_length_px, field_width_px), 
            self.line_color, 
            self.line_thickness
        )
        
        # Draw halfway line
        cv2.line(
            field,
            (center_x, 0),
            (center_x, field_width_px),
            self.line_color,
            self.line_thickness
        )
        
        # Draw center circle (radius 9.15m)
        center_circle_radius = int(9.15 * scale)
        cv2.circle(
            field,
            (center_x, center_y),
            center_circle_radius,
            self.line_color,
            self.line_thickness
        )
        
        # Draw center spot
        cv2.circle(
            field,
            (center_x, center_y),
            int(0.5 * scale),
            self.line_color,
            -1
        )
        
        # Draw penalty areas (16.5m from goal line, 40.3m wide, 16.5m deep)
        penalty_area_width = int(40.3 * scale)
        penalty_area_depth = int(16.5 * scale)
        penalty_area_y_start = center_y - (penalty_area_width // 2)
        penalty_area_y_end = center_y + (penalty_area_width // 2)
        
        # Left penalty area
        cv2.rectangle(
            field,
            (0, penalty_area_y_start),
            (penalty_area_depth, penalty_area_y_end),
            self.line_color,
            self.line_thickness
        )
        
        # Right penalty area
        cv2.rectangle(
            field,
            (field_length_px - penalty_area_depth, penalty_area_y_start),
            (field_length_px, penalty_area_y_end),
            self.line_color,
            self.line_thickness
        )
        
        # Draw goal areas (5.5m from goal line, 18.32m wide, 5.5m deep)
        goal_area_width = int(18.32 * scale)
        goal_area_depth = int(5.5 * scale)
        goal_area_y_start = center_y - (goal_area_width // 2)
        goal_area_y_end = center_y + (goal_area_width // 2)
        
        # Left goal area
        cv2.rectangle(
            field,
            (0, goal_area_y_start),
            (goal_area_depth, goal_area_y_end),
            self.line_color,
            self.line_thickness
        )
        
        # Right goal area
        cv2.rectangle(
            field,
            (field_length_px - goal_area_depth, goal_area_y_start),
            (field_length_px, goal_area_y_end),
            self.line_color,
            self.line_thickness
        )
        
        # Draw penalty spots (11m from goal line)
        penalty_spot_dist = int(11 * scale)
        
        # Left penalty spot
        cv2.circle(
            field,
            (penalty_spot_dist, center_y),
            int(0.5 * scale),
            self.line_color,
            -1
        )
        
        # Right penalty spot
        cv2.circle(
            field,
            (field_length_px - penalty_spot_dist, center_y),
            int(0.5 * scale),
            self.line_color,
            -1
        )
        
        # Draw corner arcs (radius 1m)
        corner_radius = int(1 * scale)
        
        # Top-left corner
        cv2.ellipse(
            field,
            (0, 0),
            (corner_radius, corner_radius),
            0, 0, 90,
            self.line_color,
            self.line_thickness
        )
        
        # Top-right corner
        cv2.ellipse(
            field,
            (field_length_px, 0),
            (corner_radius, corner_radius),
            0, 90, 180,
            self.line_color,
            self.line_thickness
        )
        
        # Bottom-left corner
        cv2.ellipse(
            field,
            (0, field_width_px),
            (corner_radius, corner_radius),
            0, 270, 360,
            self.line_color,
            self.line_thickness
        )
        
        # Bottom-right corner
        cv2.ellipse(
            field,
            (field_length_px, field_width_px),
            (corner_radius, corner_radius),
            0, 180, 270,
            self.line_color,
            self.line_thickness
        )
        
        return field
    
    def set_homography_matrix(self, field_keypoints, frame_shape):
        """
        Set the homography matrix for perspective transformation.
        
        Args:
            field_keypoints: Dictionary with field corner points.
            frame_shape: Shape of the video frame.
        """
        if field_keypoints is None:
            self.homography_matrix = None
            return
            
        # Source points from detected corners
        src_pts = np.array([
            field_keypoints['top_left'],
            field_keypoints['top_right'],
            field_keypoints['bottom_right'],
            field_keypoints['bottom_left']
        ], dtype=np.float32)
        
        # Destination points for the tactical view
        dst_pts = np.array([
            [0, 0],
            [self.view_width, 0],
            [self.view_width, self.view_height],
            [0, self.view_height]
        ], dtype=np.float32)
        
        # Calculate homography matrix
        self.homography_matrix, _ = cv2.findHomography(src_pts, dst_pts)
    
    def map_position_to_tactical_view(self, position):
        """
        Map a position from the original video frame to the tactical view.
        
        Args:
            position: Tuple (x, y) of position in original frame.
            
        Returns:
            Tuple (x, y) of position in tactical view.
        """
        if self.homography_matrix is None:
            # If no homography matrix, use simple scaling (approximate)
            # This is less accurate but provides a fallback
            return (
                int(position[0] * self.view_width / self.field_length),
                int(position[1] * self.view_height / self.field_width)
            )
            
        # Apply perspective transformation
        position_array = np.array([[[position[0], position[1]]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(position_array, self.homography_matrix)
        
        return (int(transformed[0][0][0]), int(transformed[0][0][1]))
    
    def create_tactical_view(self, player_tracks, ball_track, team_assignments, ball_possession=None, field_keypoints=None, frame_shape=None):
        """
        Create a tactical view of the current frame.
        
        Args:
            player_tracks: Dictionary with player positions.
            ball_track: Dictionary with ball position.
            team_assignments: Dictionary mapping player IDs to team assignments.
            ball_possession: Optional dictionary with ball possession information.
            field_keypoints: Optional field keypoints for perspective transformation.
            frame_shape: Optional shape of the video frame.
            
        Returns:
            Tactical view image.
        """
        # Create base field
        field = self.create_field_base()
        
        # Set homography matrix if field keypoints provided
        if field_keypoints is not None and frame_shape is not None:
            self.set_homography_matrix(field_keypoints, frame_shape)
        
        # Draw players
        for player_id, bbox in player_tracks.items():
            # Get player position (center of bbox)
            player_x = (bbox[0] + bbox[2]) / 2
            player_y = (bbox[1] + bbox[3]) / 2
            
            # Map to tactical view
            tactical_pos = self.map_position_to_tactical_view((player_x, player_y))
            
            # Determine player color based on team
            if player_id in team_assignments:
                color = self.team_a_color if team_assignments[player_id] == 'team_a' else self.team_b_color
            else:
                color = (150, 150, 150)  # Gray for unknown team
                
            # Draw player
            cv2.circle(field, tactical_pos, self.player_radius, color, -1)
            
            # Draw player ID
            cv2.putText(
                field,
                str(player_id),
                (tactical_pos[0] - 4, tactical_pos[1] + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )
            
            # Highlight player with ball possession
            if ball_possession is not None and ball_possession.get('player_id') == player_id:
                cv2.circle(field, tactical_pos, self.player_radius + 4, (0, 255, 255), 2)
        
        # Draw ball if detected
        if ball_track:
            ball_x = ball_track.get('x')
            ball_y = ball_track.get('y')
            
            if ball_x is not None and ball_y is not None:
                tactical_ball_pos = self.map_position_to_tactical_view((ball_x, ball_y))
                cv2.circle(field, tactical_ball_pos, self.ball_radius, self.ball_color, -1)
        
        return field