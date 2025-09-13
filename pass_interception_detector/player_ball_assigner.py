import sys
sys.path.append('../')
from utils.bbox_utils import get_center_of_bbox, measure_distance

class PlayerBallAssigner:
    """
    Assigns the ball to the closest player based on foot distance.
    This logic is adapted from the provided GitHub repository.
    """
    def __init__(self):
        self.max_player_ball_distance = 60  # Increased threshold for more reliable assignment

    def assign_ball_to_player(self, players, ball_bbox):
        """
        Assigns the ball to a player if they are close enough.

        Args:
            players (dict): A dictionary of player tracks for the current frame.
                            Example: {player_id: {'bbox': [x1, y1, x2, y2]}}
            ball_bbox (list): The bounding box of the ball [x1, y1, x2, y2].

        Returns:
            int: The ID of the player assigned the ball, or -1 if no player is close enough.
        """
        if not ball_bbox:
            return -1

        ball_position = get_center_of_bbox(ball_bbox)
        
        minimum_distance = float('inf')
        assigned_player = -1

        for player_id, player_data in players.items():
            player_bbox = player_data.get('bbox')
            if player_bbox is None:
                continue

            # Calculate distance from ball center to each of the player's "feet" (bottom corners of bbox)
            # This heuristic assumes the player is upright.
            foot_pos_left = (player_bbox[0], player_bbox[3])
            foot_pos_right = (player_bbox[2], player_bbox[3])
            
            distance_left = measure_distance(foot_pos_left, ball_position)
            distance_right = measure_distance(foot_pos_right, ball_position)
            
            # The player's distance to the ball is the minimum of the two foot distances
            distance = min(distance_left, distance_right)

            if distance < self.max_player_ball_distance:
                if distance < minimum_distance:
                    minimum_distance = distance
                    assigned_player = player_id

        return assigned_player
