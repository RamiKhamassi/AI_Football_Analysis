import cv2
import numpy as np

class PlayerTracksDrawer:
    """
    Draws player tracking visualizations on video frames.
    """
    
    def __init__(self):
        """
        Initialize the PlayerTracksDrawer with team colors.
        """
        # Football team colors (can be customized)
        self.team_colors = {
            1: (255, 255, 255),  # Team 1: White
            2: (0, 0, 255)       # Team 2: Red
        }
        self.text_colors = {
            1: (0, 0, 0),        # Black text for team 1
            2: (255, 255, 255)   # White text for team 2
        }
        # Cache for deterministic unique player colors
        self.unique_player_colors = {}

    def _get_unique_player_color(self, player_id):
        """Return a stable unique color for a player id (BGR)."""
        if player_id in self.unique_player_colors:
            return self.unique_player_colors[player_id]
        # Use simple hash -> color mapping (avoid very dark / very light extremes)
        rng = np.random.default_rng(seed=player_id * 9973)
        base = rng.integers(60, 220, size=3)  # Avoid extremes
        color = tuple(int(c) for c in base[[2,1,0]])  # Convert to BGR order
        self.unique_player_colors[player_id] = color
        return color
        
    def draw(self, video_frames, player_tracks, player_assignment, ball_possession):
        """
        Draw player tracks on video frames.
        
        Args:
            video_frames: List of video frames.
            player_tracks: List of dictionaries with player positions.
            player_assignment: List of dictionaries mapping player IDs to team IDs.
            ball_possession: List with player ID that has ball possession in each frame.
            
        Returns:
            List of frames with player visualizations.
        """
        output_frames = []
        
        for frame_idx, frame in enumerate(video_frames):
            frame_drawn = self.draw_frame(
                frame.copy(),
                frame_idx,
                player_tracks[frame_idx],
                player_assignment[frame_idx] if frame_idx < len(player_assignment) else {},
                ball_possession[frame_idx] if frame_idx < len(ball_possession) else -1
            )
            output_frames.append(frame_drawn)
            
        return output_frames
        
    def draw_frame(self, frame, frame_idx, player_detections, team_assignments, ball_possessor):
        """
        Draw player visualizations on a single frame.
        
        Args:
            frame: Video frame as NumPy array.
            frame_idx: Index of the current frame.
            player_detections: Dictionary with player positions for this frame.
            team_assignments: Dictionary mapping player IDs to team IDs for this frame.
            ball_possessor: ID of the player possessing the ball, or -1 if none.
            
        Returns:
            Frame with player visualizations.
        """
        for player_id, player_data in player_detections.items():
            # Support both legacy dict format {'bbox': [...]} and simple list/tuple format [...]
            if isinstance(player_data, dict):
                bbox = player_data.get('bbox')
                if bbox is None:
                    continue
            elif isinstance(player_data, (list, tuple, np.ndarray)) and len(player_data) >= 4:
                bbox = player_data
            else:
                continue
            x1, y1, x2, y2 = map(int, bbox)
            
            # Get team ID (default to team 1 if not assigned)
            team_id = team_assignments.get(player_id, 1)
            team_color = self.team_colors.get(team_id, (200, 200, 200))  # Default by team
            text_color = self.text_colors.get(team_id, (0, 0, 0))        # Default black
            # Blend team color with unique color for player differentiation
            unique_color = self._get_unique_player_color(player_id)
            # Weighted blend: mostly team color but tinted by unique color
            blended = tuple(int(0.65*tc + 0.35*uc) for tc, uc in zip(team_color, unique_color))
            draw_color = blended
            
            # Draw player ellipse under feet
            ellipse_y = int(y2 - (y2 - y1) * 0.1)  # Place ellipse near bottom of bbox
            ellipse_width = int((x2 - x1) * 0.8)
            ellipse_height = int((y2 - y1) * 0.2)
            cv2.ellipse(
                frame,
                (int((x1 + x2) / 2), ellipse_y),
                (ellipse_width, ellipse_height),
                0, 0, 360,
                draw_color,
                -1  # Filled
            )
            
            # Draw ID box above player
            text = str(player_id)
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(
                frame,
                (x1, y1 - text_height - 8),
                (x1 + text_width + 8, y1),
                draw_color,
                -1  # Filled
            )
            cv2.putText(
                frame,
                text,
                (x1 + 4, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                text_color,
                2
            )
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), draw_color, 2)

            # Optional small triangle above player to emphasize detection
            tri_height = max(6, int((y2 - y1) * 0.15))
            tri_width = max(6, int((x2 - x1) * 0.25))
            cx = int((x1 + x2) / 2)
            top_y = y1 - text_height - 10
            pts = np.array([
                [cx, top_y - tri_height],
                [cx - tri_width // 2, top_y],
                [cx + tri_width // 2, top_y]
            ], np.int32)
            cv2.fillConvexPoly(frame, pts, draw_color)
            
            # Highlight player with ball
            if player_id == ball_possessor:
                cv2.circle(
                    frame,
                    (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                    int((x2 - x1) / 2) + 5,
                    (0, 255, 0),  # Green
                    2
                )
                
        return frame