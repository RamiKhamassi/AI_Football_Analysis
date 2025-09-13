import numpy as np

class PassAndInterceptionDetector:
    """Detect passes and interceptions with improved robustness.

    Enhancements:
      - Minimum stable possession durations (from/to) for interceptions
      - Debounce rapid oscillations (A->B->A within few frames)
      - Spatial validation: ball should move closer to new player than old
      - Confidence scoring (stored in event dict) for future filtering
    """

    def __init__(self,
                 min_pass_possession: int = 3,
                 min_from_intercept: int = 4,
                 min_to_intercept: int = 2,
                 oscillation_block: int = 8,
                 spatial_required: bool = True,
                 min_ball_travel_px: float = 15.0):
        self.min_possession_duration = min_pass_possession
        self.min_from_intercept = min_from_intercept
        self.min_to_intercept = min_to_intercept
        self.oscillation_block = oscillation_block
        self.spatial_required = spatial_required
        self.min_ball_travel_px = min_ball_travel_px

    def detect_passes(self, ball_possession, player_team_assignment):
        """
        Detect passes between players of the same team.
        
        Args:
            ball_possession: List with player ID that has ball possession in each frame.
            player_team_assignment: List of dictionaries mapping player IDs to team IDs.
            
        Returns:
            List of pass events with format: [frame_num, from_player, to_player, team_id]
        """
        passes = []
        possession_start = 0
        last_player = -1
        possessing_team = -1
        
        # Process each frame
        for frame_idx, player_id in enumerate(ball_possession):
            # Skip if no possession
            if player_id == -1:
                continue
                
            # Get the team of the current player
            current_team = player_team_assignment[frame_idx].get(player_id, -1)
            
            # First possession
            if last_player == -1:
                last_player = player_id
                possessing_team = current_team
                possession_start = frame_idx
                continue
                
            # Check if possession changed to a different player
            if player_id != last_player:
                # Check if the new player is from the same team
                if (current_team == possessing_team and 
                    current_team != -1 and
                    frame_idx - possession_start >= self.min_possession_duration):
                    
                    # This is a pass within the same team
                    passes.append([frame_idx, last_player, player_id, current_team])
                
                # Update possession tracking
                last_player = player_id
                possessing_team = current_team
                possession_start = frame_idx
                
        return passes
        
    def detect_interceptions(self, ball_possession, player_team_assignment, player_tracks, ball_tracks):
        """Detect interceptions (possession changes between opposing teams) with validation.

        Returns list of dicts: {'frame', 'from_player','from_team','to_player','to_team','confidence'}
        """
        events = []
        last_player = -1
        last_team = -1
        possession_start = -1
        # Track recent changes to block oscillations
        recent_changes = []  # list of (frame, from_player, to_player)

        # Helper for center from track
        def center_from_track(track_dict):
            if not track_dict:
                return None
            entry = track_dict.get(1)  # ball id 1 OR player structure? we only use player_tracks separately
            return None

        # Precompute player centers per frame (dict: frame -> {pid: (cx,cy)})
        player_centers = []
        for fr_map in player_tracks:
            frame_cent = {}
            for pid, pdata in fr_map.items():
                if isinstance(pdata, dict):
                    bbox = pdata.get('bbox') if 'bbox' in pdata else None
                else:
                    bbox = pdata
                if bbox and len(bbox) >= 4:
                    cx = (bbox[0] + bbox[2]) / 2
                    cy = (bbox[1] + bbox[3]) / 2
                    frame_cent[pid] = (cx, cy)
            player_centers.append(frame_cent)

        # Precompute ball centers
        ball_centers = []
        for fr_map in ball_tracks:
            bentry = fr_map.get(1)
            bbox = None
            if isinstance(bentry, dict):
                bbox = bentry.get('bbox')
            elif isinstance(bentry, (list, tuple)) and len(bentry) >= 4:
                bbox = bentry
            if bbox is not None:
                ball_centers.append(((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2))
            else:
                ball_centers.append(None)

        for frame_idx, player_id in enumerate(ball_possession):
            if player_id == -1:
                continue
            current_team = player_team_assignment[frame_idx].get(player_id, -1)
            if last_player == -1:
                last_player = player_id
                last_team = current_team
                possession_start = frame_idx
                continue
            if player_id != last_player:
                from_duration = frame_idx - possession_start
                # Determine upcoming possession run length for new player
                j = frame_idx
                while j < len(ball_possession) and ball_possession[j] == player_id:
                    j += 1
                to_duration = j - frame_idx
                # Debounce oscillation (A->B->A quickly)
                recent_changes = [(f,a,b) for (f,a,b) in recent_changes if frame_idx - f <= self.oscillation_block]
                oscillation = any(b == last_player and a == player_id for (f,a,b) in recent_changes)
                if oscillation:
                    last_player = player_id
                    last_team = current_team
                    possession_start = frame_idx
                    recent_changes.append((frame_idx, last_player, player_id))
                    continue
                spatial_ok = True
                if self.spatial_required:
                    old_center = player_centers[frame_idx].get(last_player)
                    new_center = player_centers[frame_idx].get(player_id)
                    bc = ball_centers[frame_idx] if frame_idx < len(ball_centers) else None
                    if old_center and new_center and bc:
                        dist_old = np.hypot(bc[0]-old_center[0], bc[1]-old_center[1])
                        dist_new = np.hypot(bc[0]-new_center[0], bc[1]-new_center[1])
                        travel = 0.0
                        # approximate travel from previous ball center
                        if frame_idx > 0 and ball_centers[frame_idx-1] and bc:
                            prev_bc = ball_centers[frame_idx-1]
                            travel = np.hypot(bc[0]-prev_bc[0], bc[1]-prev_bc[1])
                        spatial_ok = (dist_new + 5 < dist_old) and (travel >= self.min_ball_travel_px or dist_old - dist_new > 10)
                valid_intercept = (
                    last_team != current_team and last_team != -1 and current_team != -1 and
                    from_duration >= self.min_from_intercept and
                    to_duration >= self.min_to_intercept and
                    spatial_ok
                )
                if valid_intercept:
                    # Confidence components
                    conf = 0.5
                    conf += min(0.3, (from_duration - self.min_from_intercept) * 0.05)
                    conf += min(0.2, (to_duration - self.min_to_intercept) * 0.05)
                    if spatial_ok:
                        conf += 0.1
                    conf = min(conf, 0.99)
                    events.append({
                        'frame': frame_idx,
                        'type': 'interception',
                        'from_player': last_player,
                        'from_team': last_team,
                        'to_player': player_id,
                        'to_team': current_team,
                        'confidence': conf
                    })
                last_player = player_id
                last_team = current_team
                possession_start = frame_idx
                recent_changes.append((frame_idx, last_player, player_id))
        return events


class PassInterceptionDetector(PassAndInterceptionDetector):
    """Alias for PassAndInterceptionDetector to maintain compatibility with main.py"""

    def __init__(self):
        super().__init__()

    def detect_passes_and_interceptions(self, player_tracks, ball_tracks, ball_possessions, team_assignments):
        """
        Detect passes and interceptions in the football match.
        
        Args:
            player_tracks: List of dictionaries with player tracking information.
            ball_tracks: List of dictionaries with ball tracking information.
            ball_possessions: List of integers representing player IDs with ball possession in each frame.
            team_assignments: Dictionary mapping player IDs to team assignments.
            
        Returns:
            List of dictionaries with pass/interception events.
        """
        # ball_possessions is already a list of player IDs, no need for conversion
        possession_list = ball_possessions
            
        # Detect passes and interceptions
        passes = self.detect_passes(possession_list, team_assignments)
        interceptions = self.detect_interceptions(possession_list, team_assignments, player_tracks, ball_tracks)
        
        # Convert to proper format and combine
        all_events = []
        
        # Add passes 
        for pass_event in passes:
            all_events.append({
                'frame': pass_event[0],
                'type': 'pass',
                'from_player': pass_event[1],
                'to_player': pass_event[2],
                'team': pass_event[3]
            })
            
        # Add interceptions
        for interception_event in interceptions:
            # interception_event already dict with frame, etc.
            all_events.append(interception_event)
        
        # Sort by frame number
        all_events.sort(key=lambda x: x['frame'])
        
        return all_events