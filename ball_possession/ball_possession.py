import sys
from collections import deque, Counter
sys.path.append('../')
from utils.bbox_utils import measure_distance, get_center_of_bbox

class BallPossessionDetector:
    def __init__(self):
        """
        Initialize the BallPossessionDetector with parameters adjusted for football analysis.
        """
        self.possession_threshold = 55            # distance (pixels) between centers for candidate
        self.containment_threshold = 0.55         # % of ball bbox inside player bbox to reinforce
        self.release_distance_multiplier = 1.5    # multiplier beyond which possession is dropped
        self.min_dwell_frames = 3                 # need this many consecutive frames to gain possession
        self.smoothing_window = 7                 # history window for mode smoothing
        self.velocity_window = 4                  # frames to estimate ball movement (if large, treat as free)
        self._recent_ball_centers = []            # internal buffer for ball velocity
        
    def detect_possession(self, player_tracks, ball_tracks):
        """
        Alias for detect_ball_possession for compatibility.
        """
        return self.detect_ball_possession(player_tracks, ball_tracks)
        
    def detect_ball_possession(self, player_tracks, ball_tracks):
        """
        Detect which player has possession of the ball in each frame.
        
        Args:
            player_tracks: List of dictionaries with player positions for each frame.
            ball_tracks: List of dictionaries with ball positions for each frame.
            
        Returns:
            List with player ID that has ball possession in each frame, or -1 if no possession.
        """
        ball_possession = []
        possession_history = deque(maxlen=self.smoothing_window)
        candidate_streaks = {}   # player_id -> current consecutive candidate frames
        current_possessor = -1

        for frame_idx in range(len(ball_tracks)):
            possessor_this_frame = current_possessor

            # Ball detection validity
            if 1 not in ball_tracks[frame_idx] or ball_tracks[frame_idx][1]['bbox'] is None:
                self._recent_ball_centers.append(None)
                possession_history.append(-1)
                ball_possession.append(-1)
                continue

            ball_bbox = ball_tracks[frame_idx][1]['bbox']
            ball_center = get_center_of_bbox(ball_bbox)
            self._recent_ball_centers.append(ball_center)
            if len(self._recent_ball_centers) > self.velocity_window:
                self._recent_ball_centers.pop(0)

            # Estimate simple ball speed (pixels/frame)
            ball_speed = 0.0
            valid_centers = [c for c in self._recent_ball_centers if c is not None]
            if len(valid_centers) >= 2:
                dists = [measure_distance(valid_centers[i], valid_centers[i-1]) for i in range(1, len(valid_centers))]
                if dists:
                    ball_speed = sum(dists) / len(dists)

            closest_player_id = -1
            closest_distance = float('inf')
            closest_containment_bonus = 0

            for player_id, player_data in player_tracks[frame_idx].items():
                if 'bbox' not in player_data or player_data['bbox'] is None:
                    continue
                player_bbox = player_data['bbox']
                player_center = get_center_of_bbox(player_bbox)
                distance = measure_distance(player_center, ball_center)

                # Containment: ratio of ball center inside expanded player bbox (simple proxy)
                x1, y1, x2, y2 = player_bbox
                expanded = [x1-5, y1-5, x2+5, y2+5]
                if expanded[0] <= ball_center[0] <= expanded[2] and expanded[1] <= ball_center[1] <= expanded[3]:
                    containment = 1.0
                else:
                    containment = 0.0

                # Combine distance and containment (favor containment)
                if distance < closest_distance - 1 or (abs(distance-closest_distance) < 1 and containment > closest_containment_bonus):
                    closest_distance = distance
                    closest_player_id = player_id
                    closest_containment_bonus = containment

            # Update candidate streaks
            if closest_player_id != -1 and closest_distance < self.possession_threshold:
                candidate_streaks[closest_player_id] = candidate_streaks.get(closest_player_id, 0) + 1
            # Decay others slightly
            for pid in list(candidate_streaks.keys()):
                if pid != closest_player_id:
                    candidate_streaks[pid] = max(0, candidate_streaks[pid]-1)
                    if candidate_streaks[pid] == 0:
                        del candidate_streaks[pid]

            # Acquire possession
            if current_possessor == -1:
                if closest_player_id != -1 and candidate_streaks.get(closest_player_id, 0) >= self.min_dwell_frames:
                    current_possessor = closest_player_id
                    possessor_this_frame = current_possessor
                else:
                    possessor_this_frame = -1
            else:
                # Check release: ball far away or moving fast & distance grows
                if closest_player_id != current_possessor:
                    # If another player closer and meets dwell, switch
                    if candidate_streaks.get(closest_player_id, 0) >= self.min_dwell_frames:
                        current_possessor = closest_player_id
                        possessor_this_frame = current_possessor
                    else:
                        # Potential free / transition state
                        if closest_distance > self.possession_threshold * self.release_distance_multiplier or ball_speed > self.possession_threshold * 0.6:
                            current_possessor = -1
                            possessor_this_frame = -1
                        else:
                            possessor_this_frame = current_possessor
                else:
                    # Same possessor; verify not too far
                    if closest_distance > self.possession_threshold * self.release_distance_multiplier:
                        current_possessor = -1
                        possessor_this_frame = -1
                    else:
                        possessor_this_frame = current_possessor

            possession_history.append(possessor_this_frame)

            # Smoothing via majority vote
            smoothed = possessor_this_frame
            if len(possession_history) >= 3:
                counter = Counter(possession_history)
                top_id, top_freq = counter.most_common(1)[0]
                if top_freq > len(possession_history)/2:
                    smoothed = top_id

            ball_possession.append(smoothed)

        return ball_possession