import cv2
import numpy as np

class TacticalViewDrawer:
    """
    Draws a tactical top-down view of the football field with player positions.
    """
    
    def __init__(self, team_1_color=(255, 255, 255), team_2_color=(0, 0, 255)):
        """
        Initialize the TacticalViewDrawer with team colors.
        
        Args:
            team_1_color: BGR color for team 1 (default: white).
            team_2_color: BGR color for team 2 (default: red).
        """
        print("[TacticalViewDrawer] Initialization")
        self.start_x = 20
        self.start_y = 40
        self.team_1_color = team_1_color
        self.team_2_color = team_2_color
        
        self.last_valid_positions = None
        self.last_valid_teams = None
        self.last_ball_holder = -1
        self.last_valid_field_keypoints = None
        self.previous_smoothed_positions = {}
        
        self.max_distance_threshold = 50
        
    def _average_distance(self, pts1, pts2):
        """
        Compute average Euclidean distance between corresponding points.
        
        Args:
            pts1: First set of points.
            pts2: Second set of points.
            
        Returns:
            Average distance between points.
        """
        return np.mean(np.linalg.norm(pts1 - pts2, axis=1))
        
    def _choose_best_keypoints(self, prev_kps, current_kps):
        """
        Choose the best keypoints from current frame based on similarity to previous.
        
        Args:
            prev_kps: Previous frame keypoints.
            current_kps: Current frame keypoints.
            
        Returns:
            Best keypoints to use and their distance from previous.
        """
        # If shapes don't match, can't compare directly
        if prev_kps.shape != current_kps.shape:
            return current_kps, 0
            
        dist = self._average_distance(prev_kps, current_kps)
        
        # If distance is reasonable, use current keypoints
        if dist < self.max_distance_threshold:
            return current_kps, dist
        else:
            # Too different, stick with previous keypoints
            return None, dist
            
    def _interpolate_missing_positions(self, player_positions):
        """
        Interpolate missing player positions across frames.
        
        Args:
            player_positions: List of dictionaries with player positions for each frame.
            
        Returns:
            List with interpolated player positions.
        """
        interpolated_positions = player_positions.copy()
        
        # Track players seen in each frame
        players_in_frames = {frame_idx: set(positions.keys()) 
                           for frame_idx, positions in enumerate(player_positions)}
        
        # For each player ID seen in any frame
        all_player_ids = set()
        for positions in player_positions:
            all_player_ids.update(positions.keys())
            
        for player_id in all_player_ids:
            # Find frames where this player is missing
            missing_frames = [i for i, positions in enumerate(player_positions) 
                            if player_id not in positions]
            
            # Skip if player is present in all frames
            if not missing_frames:
                continue
                
            # Find frames where this player is visible
            visible_frames = [i for i, positions in enumerate(player_positions) 
                            if player_id in positions]
                            
            if not visible_frames:
                continue
                
            # Interpolate missing positions
            for missing_idx in missing_frames:
                # Find closest visible frames before and after
                prev_frames = [f for f in visible_frames if f < missing_idx]
                next_frames = [f for f in visible_frames if f > missing_idx]
                
                if prev_frames and next_frames:
                    # Interpolate between closest visible frames
                    prev_idx = max(prev_frames)
                    next_idx = min(next_frames)
                    
                    prev_pos = player_positions[prev_idx][player_id]
                    next_pos = player_positions[next_idx][player_id]
                    
                    # Linear interpolation
                    weight = (missing_idx - prev_idx) / (next_idx - prev_idx)
                    interp_pos = np.array(prev_pos) * (1 - weight) + np.array(next_pos) * weight
                    
                    # Add interpolated position
                    if missing_idx >= len(interpolated_positions):
                        interpolated_positions.append({})
                    if player_id not in interpolated_positions[missing_idx]:
                        interpolated_positions[missing_idx][player_id] = interp_pos
                        
        return interpolated_positions
        
    def draw(self, video_frames, field_image_path, width, height, tactical_field_keypoints,
             tactical_player_positions=None, player_assignment=None, ball_possession=None):
        """
        Draw tactical view overlay on video frames.
        
        Args:
            video_frames: List of video frames.
            field_image_path: Path to the football field image for tactical view.
            width: Width of the tactical view.
            height: Height of the tactical view.
            tactical_field_keypoints: List of field keypoints for each frame.
            tactical_player_positions: List of dictionaries with player positions in tactical view.
            player_assignment: List of dictionaries mapping player IDs to team IDs.
            ball_possession: List with player ID that has ball possession in each frame.
            
        Returns:
            List of frames with tactical view visualization.
        """
        # Load field image
        field_img = cv2.imread(field_image_path)
        if field_img is None:
            print(f"[TacticalViewDrawer] Error: Could not load field image from {field_image_path}")
            field_img = np.zeros((height, width, 3), dtype=np.uint8)
            field_img[:, :] = (0, 120, 0)  # Green field as fallback
        
        # Resize field image to the specified dimensions
        field_img = cv2.resize(field_img, (width, height))
        output_frames = []
        
        # Interpolate missing player positions if available
        if tactical_player_positions:
            tactical_player_positions = self._interpolate_missing_positions(tactical_player_positions)
        
        # Process each frame
        for idx, frame in enumerate(video_frames):
            frame = frame.copy()
            
            # Paste field image on frame at offset
            frame[self.start_y:self.start_y + height, self.start_x:self.start_x + width] = field_img.copy()
            
            # Process keypoints for this frame
            current_kps = None
            if tactical_field_keypoints is not None and len(tactical_field_keypoints) > idx:
                current_kps = np.array(tactical_field_keypoints[idx])
                if current_kps.ndim == 1:
                    current_kps = current_kps.reshape(-1, 2)
            
            # Handle keypoint consistency across frames
            if self.last_valid_field_keypoints is not None:
                self.last_valid_field_keypoints = np.array(self.last_valid_field_keypoints)
                if self.last_valid_field_keypoints.ndim == 1:
                    self.last_valid_field_keypoints = self.last_valid_field_keypoints.reshape(-1, 2)
            
            if self.last_valid_field_keypoints is None:
                if current_kps is not None:
                    self.last_valid_field_keypoints = current_kps
            else:
                if current_kps is not None:
                    best_kps, dist = self._choose_best_keypoints(self.last_valid_field_keypoints, current_kps)
                    if best_kps is not None:
                        self.last_valid_field_keypoints = best_kps
            
            # Draw field keypoints if available
            if tactical_field_keypoints is not None and len(tactical_field_keypoints) > idx:
                for keypoint in tactical_field_keypoints[idx]:
                    x, y = keypoint
                    x += self.start_x
                    y += self.start_y
                    cv2.circle(frame, (int(x), int(y)), 4, (0, 165, 255), -1)
            
            # Process player positions for this frame
            smoothed_positions = None
            if tactical_player_positions and idx < len(tactical_player_positions):
                current_positions = tactical_player_positions[idx]
                
                # Apply smoothing to player positions
                smoothed_positions = {}
                alpha = 0.8  # Smoothing factor (higher = more smoothing)
                current_pids = set(current_positions.keys())
                new_previous = {}
                
                for pid in current_pids:
                    curr_pos = np.array(current_positions[pid])
                    if pid in self.previous_smoothed_positions:
                        prev_pos = self.previous_smoothed_positions[pid]
                        smooth_pos = alpha * prev_pos + (1 - alpha) * curr_pos
                    else:
                        smooth_pos = curr_pos
                    
                    smoothed_positions[pid] = smooth_pos
                    new_previous[pid] = smooth_pos
                
                self.previous_smoothed_positions = new_previous
                self.last_valid_positions = smoothed_positions
            else:
                smoothed_positions = self.last_valid_positions
            
            # Update team assignments
            if player_assignment and idx < len(player_assignment) and player_assignment[idx]:
                self.last_valid_teams = player_assignment[idx]
            
            # Update ball possession
            if ball_possession and idx < len(ball_possession):
                self.last_ball_holder = ball_possession[idx]
            
            # Draw players on tactical view
            if smoothed_positions and self.last_valid_teams:
                for pid, pos in smoothed_positions.items():
                    # Skip certain problematic IDs if needed
                    if pid == 26:
                        continue
                    
                    # Determine player color based on team
                    if pid == 6:  # Example fixed assignment (can be removed in real usage)
                        color = self.team_1_color
                        text_color = (0, 0, 0)  # Black text for team 1
                    elif pid == 13:  # Example fixed assignment (can be removed in real usage)
                        color = self.team_2_color
                        text_color = (255, 255, 255)  # White text for team 2
                    else:
                        team = self.last_valid_teams.get(pid, 0)
                        if team == 1:
                            color = self.team_1_color
                            text_color = (0, 0, 0)  # Black text
                        else:
                            color = self.team_2_color
                            text_color = (255, 255, 255)  # White text
                    
                    # Draw player circle on tactical view
                    x, y = int(pos[0]) + self.start_x, int(pos[1]) + self.start_y
                    cv2.circle(frame, (x, y), 8, color, -1)
                    cv2.putText(frame, str(pid), (x - 5, y - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)
                    
                    # Highlight player with ball
                    if pid == self.last_ball_holder:
                        cv2.circle(frame, (x, y), 12, (0, 0, 255), 2)  # Red circle for ball holder
            
            output_frames.append(frame)
        
        return output_frames