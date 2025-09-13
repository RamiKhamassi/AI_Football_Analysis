import cv2
import numpy as np
from typing import List, Dict, Any

class PlayerPerformanceDrawer:
    """Displays per-player performance (distance, avg/max speed, passes) in a top-right panel."""

    def __init__(self, max_players_display: int = 8):
        self.max_players_display = max_players_display

    def _aggregate_pass_counts(self, passes: List[List[int]]):
        pass_counts = {}
        for p in passes:
            if len(p) >= 4:
                from_player = p[1]
                pass_counts[from_player] = pass_counts.get(from_player, 0) + 1
        return pass_counts

    def _build_player_stats(self, frame_num: int, player_distances_frames: List[Dict[int, float]],
                             player_speeds_frames: List[Dict[int, float]], passes: List[List[int]]):
        # cumulative distance (latest available frame dictionary)
        latest_dist = player_distances_frames[frame_num] if frame_num < len(player_distances_frames) else {}
        latest_speed = player_speeds_frames[frame_num] if frame_num < len(player_speeds_frames) else {}

        # compute max & avg speed per player from frames up to current
        max_speed = {}
        avg_speed = {}
        counts = {}
        for f_idx in range(0, min(frame_num+1, len(player_speeds_frames))):
            speeds_frame = player_speeds_frames[f_idx]
            for pid, spd in speeds_frame.items():
                if pid not in max_speed or spd > max_speed[pid]:
                    max_speed[pid] = spd
                if pid not in avg_speed:
                    avg_speed[pid] = 0.0
                    counts[pid] = 0
                avg_speed[pid] += spd
                counts[pid] += 1
        for pid in list(avg_speed.keys()):
            if counts[pid] > 0:
                avg_speed[pid] /= counts[pid]

        pass_counts = self._aggregate_pass_counts([p for p in passes if len(p) > 0 and p[0] <= frame_num])

        players_stats = []
        for pid, dist in latest_dist.items():
            players_stats.append({
                'player_id': pid,
                'distance': dist,
                'avg_speed': avg_speed.get(pid, 0.0),
                'max_speed': max_speed.get(pid, 0.0),
                'passes': pass_counts.get(pid, 0)
            })
        # sort by distance (could allow configuration)
        players_stats.sort(key=lambda x: x['distance'], reverse=True)
        return players_stats[:self.max_players_display]

    def draw(self, video_frames: List[np.ndarray], player_distances_frames: List[Dict[int, float]],
             player_speeds_frames: List[Dict[int, float]], passes: List[List[int]]):
        output = []
        for f_idx, frame in enumerate(video_frames):
            output.append(self.draw_frame(frame.copy(), f_idx, player_distances_frames, player_speeds_frames, passes))
        return output

    def draw_frame(self, frame: np.ndarray, frame_num: int, player_distances_frames: List[Dict[int, float]],
                   player_speeds_frames: List[Dict[int, float]], passes: List[List[int]]):
        h, w = frame.shape[:2]
        panel_w = int(w * 0.28)
        panel_h = int(h * 0.32)
        # Position panel at top-right with margin
        margin = 15
        x2 = w - margin
        x1 = x2 - panel_w
        if x1 < 5:  # safeguard in case very small width
            x1 = 5
        y1 = margin
        y2 = y1 + panel_h
        padding = 10

        # background
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (25,25,30), -1)
        frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (90, 90, 95), 1)

        header = "PLAYER PERFORMANCE"
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, header, (x1 + padding, y1 + 18), font, 0.55, (0,200,255), 1, cv2.LINE_AA)

        player_rows = self._build_player_stats(frame_num, player_distances_frames, player_speeds_frames, passes)
        start_y = y1 + 35
        line_h = 18
        for idx, ps in enumerate(player_rows):
            row_y = start_y + idx * line_h
            if row_y + line_h > y2 - 5:
                break
            text = f"P{ps['player_id']:02d} D:{ps['distance']:.1f}m Av:{ps['avg_speed']:.1f} Max:{ps['max_speed']:.1f} P:{ps['passes']}"
            cv2.putText(frame, text, (x1 + padding, row_y), font, 0.45, (220,220,220), 1, cv2.LINE_AA)
        return frame
