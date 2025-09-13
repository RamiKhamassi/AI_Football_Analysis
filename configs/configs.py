import os

class Configs:
    """
    Configuration class for the football analysis project.
    Contains paths to models and other configuration parameters.
    """
    
    def __init__(self):
        """
        Initialize default configuration values.
        """
        # Base directories
        self.project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # Model directories
        self.model_dir = os.path.join(self.project_dir, "models")
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Input and output directories
        self.input_video_dir = os.path.join(self.project_dir, "input_videos")
        os.makedirs(self.input_video_dir, exist_ok=True)
        
        self.output_video_dir = os.path.join(self.project_dir, "output_videos")
        os.makedirs(self.output_video_dir, exist_ok=True)
        
        # Model paths
        # Default to YOLOv8n models - users can replace these with their own trained models
        self.player_model_path = os.path.join(self.model_dir, "yolov8n.pt")
        self.ball_model_path = os.path.join(self.model_dir, "yolov8n.pt")
        
        # CLIP model for team assignment
        self.clip_model_name = "patrickjohncyh/fashion-clip"
        
        # Tracking parameters
        self.player_confidence_threshold = 0.3
        self.ball_confidence_threshold = 0.3
        self.track_history_length = 30  # Number of frames to keep track history
        
        # Ball possession parameters
        self.possession_distance_threshold = 2.0  # Distance in meters to consider ball possession
        self.possession_smoothing_window = 5     # Frames to smooth possession detection
        
        # Pass detection parameters
        self.pass_speed_threshold = 5.0          # Ball speed threshold for pass detection
        self.pass_distance_threshold = 10.0      # Minimum distance for a pass
        self.interception_team_change = True     # Whether to consider team change as interception
        
        # Field parameters
        self.field_length = 105  # Standard football field length in meters
        self.field_width = 68    # Standard football field width in meters
        
        # Visualization parameters
        self.player_track_length = 20   # Frames to display for player tracks
        self.ball_track_length = 30     # Frames to display for ball tracks
        self.display_tactical_view = True  # Whether to display tactical view
        self.tactical_view_position = "top-right"  # Position of tactical view inset
        self.tactical_view_size = 0.3   # Size of tactical view relative to frame
        
        self.team_a_color = (0, 0, 255)    # Red for team A
        self.team_b_color = (255, 0, 0)    # Blue for team B
        self.ball_color = (0, 165, 255)    # Orange for ball
    
    def update(self, config_dict):
        """
        Update configuration parameters from a dictionary.
        
        Args:
            config_dict: Dictionary with configuration parameters to update.
        """
        for key, value in config_dict.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                print(f"Warning: Configuration parameter '{key}' does not exist.")