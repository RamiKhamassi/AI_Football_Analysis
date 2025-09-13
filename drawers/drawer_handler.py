import cv2
import numpy as np
from .player_tracks_drawer import PlayerTracksDrawer
from .ball_tracks_drawer import BallTracksDrawer
from .team_ball_control_drawer import TeamBallControlDrawer
from .pass_interception_drawer import PassInterceptionDrawer
from .field_keypoints_drawer import FieldKeypointsDrawer
from .frame_number_drawer import FrameNumberDrawer
from .tactical_view_drawer import TacticalViewDrawer
from .player_performance_drawer import PlayerPerformanceDrawer

class DrawerHandler:
    """
    Manages and coordinates the various drawing components for football analysis visualization.
    """
    
    def __init__(self, config=None):
        """
        Initialize the DrawerHandler with all drawing components.
        
        Args:
            config: Configuration parameters for visualization settings.
        """
        self.config = config
        
        # Initialize individual drawers
        self.player_tracks_drawer = PlayerTracksDrawer()
        self.ball_tracks_drawer = BallTracksDrawer()
        self.team_ball_control_drawer = TeamBallControlDrawer()
        self.pass_interception_drawer = PassInterceptionDrawer()
        self.field_keypoints_drawer = FieldKeypointsDrawer()
        self.frame_number_drawer = FrameNumberDrawer()
        self.tactical_view_drawer = TacticalViewDrawer()
        self.player_performance_drawer = PlayerPerformanceDrawer()
        
        # Drawing options (can be configured by the user)
        self.draw_player_tracks = True
        self.draw_ball_tracks = True
        # Disable legacy ball control box (replaced by enhanced live stats panel)
        self.draw_team_ball_control = False
        self.draw_pass_interceptions = True
        self.draw_field_keypoints = True
        self.draw_frame_numbers = True
        self.draw_tactical_view = False  # Disabled due to incompatible interface
        self.draw_player_performance = True  # new performance panel
        
    def set_draw_options(self, **options):
        """
        Set drawing options to enable/disable different visualization components.
        
        Args:
            **options: Keyword arguments to set drawing options.
                draw_player_tracks (bool): Whether to draw player tracks.
                draw_ball_tracks (bool): Whether to draw ball tracks.
                draw_team_ball_control (bool): Whether to draw team ball control.
                draw_pass_interceptions (bool): Whether to draw pass interceptions.
                draw_field_keypoints (bool): Whether to draw field keypoints.
                draw_frame_numbers (bool): Whether to draw frame numbers.
                draw_tactical_view (bool): Whether to draw tactical view.
                draw_speed_distance (bool): Whether to draw speed and distance.
        """
        for option, value in options.items():
            if hasattr(self, option):
                setattr(self, option, value)
    
    def draw_all(self, video_frames, player_tracks, ball_tracks, team_assignments,
                 ball_possessions, pass_interceptions, field_keypoints=None,
                 player_distances=None, player_speeds=None,
                 goal_events=None, card_events=None, summary_stats=None):
        """
        Apply all enabled drawing components to the video frames.
        
        Args:
            video_frames: List of video frames.
            player_tracks: List of dictionaries with player tracking information.
            ball_tracks: List of dictionaries with ball tracking information.
            team_assignments: Dictionary mapping player IDs to team assignments.
            ball_possessions: List of dictionaries with ball possession information.
            pass_interceptions: List of dictionaries with pass interception events.
            field_keypoints: Optional list of field keypoint coordinates.
            player_distances: Optional list of dictionaries with player distances.
            player_speeds: Optional list of dictionaries with player speeds.
            
        Returns:
            List of processed video frames with visualizations.
        """
        processed_frames = video_frames.copy()
        
        # Apply each drawer sequentially if enabled
        if self.draw_player_tracks:
            processed_frames = self.player_tracks_drawer.draw(
                processed_frames, player_tracks, team_assignments, ball_possessions)
        
        if self.draw_ball_tracks:
            processed_frames = self.ball_tracks_drawer.draw(
                processed_frames, ball_tracks)
        
        # Team ball control box intentionally disabled (stats integrated elsewhere)

        if self.draw_pass_interceptions:
            # The pass/interception detector now returns a unified list of event dicts.
            # The drawer (legacy) expects two separate lists with positional fields:
            #   pass  -> [frame_num, from_player, to_player, team_id]
            #   interception -> [frame_num, from_player, from_team, to_player, to_team]
            passes_for_drawer = []
            interceptions_for_drawer = []
            if pass_interceptions and isinstance(pass_interceptions, list):
                first = pass_interceptions[0] if pass_interceptions else None
                if isinstance(first, dict) and 'type' in first:
                    for ev in pass_interceptions:
                        etype = ev.get('type')
                        if etype == 'pass':
                            passes_for_drawer.append([
                                ev.get('frame', 0),
                                ev.get('from_player', -1),
                                ev.get('to_player', -1),
                                ev.get('team', -1)
                            ])
                        elif etype == 'interception':
                            interceptions_for_drawer.append([
                                ev.get('frame', 0),
                                ev.get('from_player', -1),
                                ev.get('from_team', -1),
                                ev.get('to_player', -1),
                                ev.get('to_team', -1)
                            ])
                else:
                    # Already in legacy positional list format, reuse for both
                    passes_for_drawer = pass_interceptions
                    interceptions_for_drawer = pass_interceptions
            processed_frames = self.pass_interception_drawer.draw(
                processed_frames, passes_for_drawer, interceptions_for_drawer,
                summary_stats=summary_stats,
                ball_possessions=ball_possessions,
                team_assignments=team_assignments,
                goal_events=goal_events,
                card_events=card_events)
        
        if self.draw_field_keypoints and field_keypoints is not None:
            processed_frames = self.field_keypoints_drawer.draw(
                processed_frames, field_keypoints)
        
        if self.draw_frame_numbers:
            processed_frames = self.frame_number_drawer.draw(
                processed_frames)
        
        if self.draw_tactical_view:
            processed_frames = self.tactical_view_drawer.draw(
                processed_frames, player_tracks, ball_tracks, 
                team_assignments, ball_possessions)
        
        # Player performance (top-left panel)
        if self.draw_player_performance and player_distances is not None and player_speeds is not None:
            processed_frames = self.player_performance_drawer.draw(
                processed_frames, player_distances, player_speeds, passes_for_drawer if 'passes_for_drawer' in locals() else [])
        
        # Simple inline overlays for goals & cards (minimal, optional)
        if goal_events:
            for ge in goal_events:
                f = ge.frame_number
                if 0 <= f < len(processed_frames):
                    x1,y1,x2,y2 = ge.goal_mouth_region
                    cv2.rectangle(processed_frames[f], (x1,y1), (x2,y2), (0,255,0), 2)
                    cv2.putText(processed_frames[f], 'GOAL', (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,(0,255,0),2,cv2.LINE_AA)
        if card_events:
            for ce in card_events:
                f = ce.frame_number
                if 0 <= f < len(processed_frames):
                    x1,y1,x2,y2 = ce.card_region
                    color = (0,255,255) if ce.card_type=='yellow' else (0,0,255)
                    cv2.rectangle(processed_frames[f], (x1,y1), (x2,y2), color, 2)
                    cv2.putText(processed_frames[f], ce.card_type.upper(), (x1, max(0,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color,1,cv2.LINE_AA)

        return processed_frames