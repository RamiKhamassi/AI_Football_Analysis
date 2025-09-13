import cv2
import numpy as np
from typing import List, Dict, Any

class PassInterceptionDrawer:
    """Draws real-time passing, interception, and match summary style stats (always-on)."""

    def __init__(self):
        self.team_colors = {
            1: (255, 255, 255),  # Team 1: White
            2: (0, 0, 255)       # Team 2: Red
        }

    @staticmethod
    def _aggregate_pass_interception_counts(passes: List[List[int]], interceptions: List[List[int]]):
        team_passes = {1: 0, 2: 0}
        team_interc_won = {1: 0, 2: 0}
        for p in passes:
            if len(p) >= 4 and p[3] in team_passes:
                team_passes[p[3]] += 1
        for it in interceptions:
            # interception format: [frame_num, from_player, from_team, to_player, to_team]
            if len(it) >= 5 and it[4] in team_interc_won:
                team_interc_won[it[4]] += 1
        return team_passes, team_interc_won

    def _compute_possession_percent(self, frame_num: int, ball_possessions: List[int], team_assignments: List[Dict[int, int]]):
        if not ball_possessions:
            return 0.0, 0.0
        # consider frames up to current
        poss_slice = ball_possessions[:frame_num+1]
        t1 = t2 = 0
        for idx, pid in enumerate(poss_slice):
            if pid == -1:
                continue
            if idx < len(team_assignments):
                frame_map = team_assignments[idx]
                if pid in frame_map:
                    team = frame_map[pid]
                    if team == 1:
                        t1 += 1
                    elif team == 2:
                        t2 += 1
        total = t1 + t2
        if total == 0:
            return 0.0, 0.0
        return (t1 / total) * 100.0, (t2 / total) * 100.0

    def draw(self, video_frames: List[np.ndarray], passes: List[List[int]], interceptions: List[List[int]],
             summary_stats: Dict[str, Any] | None = None,
             ball_possessions: List[int] | None = None,
             team_assignments: List[Dict[int, int]] | None = None,
             goal_events: List[Any] | None = None,
             card_events: List[Any] | None = None) -> List[np.ndarray]:
        output_frames = []
        for frame_num, frame in enumerate(video_frames):
            frame_drawn = self.draw_frame(
                frame.copy(), frame_num, passes, interceptions,
                summary_stats=summary_stats,
                ball_possessions=ball_possessions,
                team_assignments=team_assignments,
                goal_events=goal_events,
                card_events=card_events
            )
            output_frames.append(frame_drawn)
        return output_frames

    def draw_frame(self, frame: np.ndarray, frame_num: int,
                   passes: List[List[int]], interceptions: List[List[int]],
                   summary_stats: Dict[str, Any] | None = None,
                   ball_possessions: List[int] | None = None,
                   team_assignments: List[Dict[int, int]] | None = None,
                   goal_events: List[Any] | None = None,
                   card_events: List[Any] | None = None) -> np.ndarray:
        font = cv2.FONT_HERSHEY_DUPLEX
        font_scale = 0.5
        font_thickness = 1
        
        h, w = frame.shape[:2]

        # Panel positioning (moved to bottom-right)
        panel_w = int(w * 0.34)
        panel_h = int(h * 0.18)
        padding = 10
        panel_x2 = w - 15
        panel_x1 = panel_x2 - panel_w
        panel_y2 = h - 15
        panel_y1 = panel_y2 - panel_h

        # Colors & styles
        header_color = (0, 190, 255)
        bg_color = (30, 30, 30)
        border_color = (90, 90, 90)
        bar_team1_color = (255, 255, 255)
        bar_team2_color = (0, 0, 255)
        text_dim = (210, 210, 210)

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x2, panel_y2), bg_color, -1)
        alpha = 0.55
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), border_color, 1)

        # Header
        header_text = "LIVE MATCH STATS"
        header_y = panel_y1 + 18
        cv2.putText(frame, header_text, (panel_x1 + padding, header_y), font, 0.6, header_color, 1, cv2.LINE_AA)

        # Section Y cursor start
        y_cursor = header_y + 8

        # Possession bar placeholder metrics (computed after stats)
        poss_bar_y = y_cursor + 10
        poss_bar_h = 14
        poss_bar_x1 = panel_x1 + padding
        poss_bar_x2 = panel_x2 - padding
        total_bar_w = poss_bar_x2 - poss_bar_x1
        
        # Compute cumulative stats up to current frame
        passes_till_now = [p for p in passes if len(p) > 0 and p[0] <= frame_num]
        interceptions_till_now = [i for i in interceptions if len(i) > 0 and i[0] <= frame_num]
        team_passes, team_interc_won = self._aggregate_pass_interception_counts(passes_till_now, interceptions_till_now)

        # Compute possession live if data provided
        t1_poss, t2_poss = 0.0, 0.0
        if ball_possessions is not None and team_assignments is not None:
            t1_poss, t2_poss = self._compute_possession_percent(frame_num, ball_possessions, team_assignments)

        # Count goals/cards up to now (if provided)
        goals_now = 0
        if goal_events:
            for g in goal_events:
                if getattr(g, 'frame_number', getattr(g, 'frame', 1e9)) <= frame_num:
                    goals_now += 1
        yc_now = rc_now = 0
        if card_events:
            for c in card_events:
                if c.frame_number <= frame_num:
                    if c.card_type == 'yellow':
                        yc_now += 1
                    elif c.card_type == 'red':
                        rc_now += 1

        # Draw possession bar now that we have percents
        t1_w = int((t1_poss / 100.0) * total_bar_w)
        t2_w = total_bar_w - t1_w
        cv2.rectangle(frame, (poss_bar_x1, poss_bar_y), (poss_bar_x1 + t1_w, poss_bar_y + poss_bar_h), bar_team1_color, -1)
        cv2.rectangle(frame, (poss_bar_x1 + t1_w, poss_bar_y), (poss_bar_x2, poss_bar_y + poss_bar_h), bar_team2_color, -1)
        # Outline
        cv2.rectangle(frame, (poss_bar_x1, poss_bar_y), (poss_bar_x2, poss_bar_y + poss_bar_h), border_color, 1)
        # Possession text
        poss_text = f"POSS {t1_poss:.1f}% - {t2_poss:.1f}%"
        cv2.putText(frame, poss_text, (poss_bar_x1, poss_bar_y - 4), font, 0.45, text_dim, 1, cv2.LINE_AA)

        # Advance cursor below bar
        y_cursor = poss_bar_y + poss_bar_h + 18
        line_step = 18

        # Passes & interceptions line
        cv2.putText(frame,
            f"PASS  T1 {team_passes.get(1,0)}  T2 {team_passes.get(2,0)}",
            (panel_x1 + padding, y_cursor), font, 0.5, text_dim, 1, cv2.LINE_AA)
        y_cursor += line_step
        cv2.putText(frame,
            f"INTER T1 {team_interc_won.get(1,0)}  T2 {team_interc_won.get(2,0)}",
            (panel_x1 + padding, y_cursor), font, 0.5, text_dim, 1, cv2.LINE_AA)
        y_cursor += line_step
        # Goals & Cards
        cv2.putText(frame,
            f"GOALS {goals_now}  YC {yc_now}  RC {rc_now}",
            (panel_x1 + padding, y_cursor), font, 0.5, (0,255,255), 1, cv2.LINE_AA)

        return frame