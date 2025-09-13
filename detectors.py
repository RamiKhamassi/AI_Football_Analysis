import cv2
import numpy as np
from collections import deque
from typing import Tuple, Optional, List
from events import BallDetection, GoalEvent, CardEvent

class SimpleGoalDetector:
    """Simplified goal detector for basic functionality."""
    def __init__(self):
        self.goal_regions = []  # list of (x1,y1,x2,y2)
        self.goal_events: List[GoalEvent] = []

    def set_goal_regions(self, frame_shape: Tuple[int, int]):
        height, width = frame_shape[:2]
        goal_height = height // 6
        goal_width = width // 4
        top_goal = (width//2 - goal_width//2, 0, width//2 + goal_width//2, goal_height)
        bottom_goal = (width//2 - goal_width//2, height - goal_height//2, width//2 + goal_width//2, height)
        self.goal_regions = [top_goal, bottom_goal]

    def detect_goal(self, ball_detection: BallDetection, frame_number: int, timestamp: float) -> Optional[GoalEvent]:
        if not ball_detection:
            return None
        x1,y1,x2,y2 = ball_detection.bbox
        ball_center = ((x1 + x2)//2, (y1 + y2)//2)
        for region in self.goal_regions:
            rx1,ry1,rx2,ry2 = region
            if rx1 <= ball_center[0] <= rx2 and ry1 <= ball_center[1] <= ry2:
                goal_event = GoalEvent(timestamp=timestamp, frame_number=frame_number, team=None, confidence=0.8, goal_mouth_region=region, ball_trajectory=[ball_center])
                self.goal_events.append(goal_event)
                return goal_event
        return None

class SimpleCardDetector:
    """Simplified color-threshold card detector (yellow/red)."""
    def __init__(self):
        self.card_events: List[CardEvent] = []
        self.card_color_ranges = {
            'yellow': {'lower': np.array([20, 100, 100]), 'upper': np.array([30, 255, 255])},
            'red': {'lower': np.array([0, 100, 100]), 'upper': np.array([10, 255, 255])}
        }

    def detect_cards(self, frame, frame_number: int, timestamp: float) -> List[CardEvent]:
        detected = []
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            for card_type, cr in self.card_color_ranges.items():
                mask = cv2.inRange(hsv, cr['lower'], cr['upper'])
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if 300 < area < 3000:
                        x,y,w,h = cv2.boundingRect(cnt)
                        event = CardEvent(timestamp=timestamp, frame_number=frame_number, card_type=card_type, confidence=0.7, referee_bbox=None, card_region=(x,y,x+w,y+h))
                        detected.append(event)
        except Exception as e:
            print(f"[CardDetector] Warning: {e}")
        return detected

class EnhancedReplayDetector:
    """Lightweight replay indicator combining graphics overlay + scene change."""
    def __init__(self):
        self.hist_buffer = deque(maxlen=20)
        self.replay_segments = []
        self.consecutive_replay_frames = 0

    def _graphics_overlay_score(self, frame):
        try:
            h,w = frame.shape[:2]
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            bright = cv2.inRange(hsv, (0,0,200), (180,30,255))
            top = bright[:h//3,:]
            bottom = bright[2*h//3:,:]
            ratio = max(np.sum(top)/(top.size*255), np.sum(bottom)/(bottom.size*255))
            return min(ratio,1.0)
        except Exception:
            return 0.0

    def _scene_change_score(self, frame):
        if len(self.hist_buffer) < 5:
            return 0.0
        hist = cv2.calcHist([frame],[0,1,2],None,[16,16,16],[0,256,0,256,0,256])
        hist = cv2.normalize(hist, hist).flatten()
        scores = []
        for prev in self.hist_buffer:
            sim = cv2.compareHist(hist.astype('float32'), prev.astype('float32'), cv2.HISTCMP_CORREL)
            scores.append(sim)
        self.hist_buffer.append(hist)
        if not scores:
            return 0.0
        avg = np.mean(scores)
        return 1.0 - avg

    def is_replay_frame(self, frame, frame_number: int):
        # compute scores
        g = self._graphics_overlay_score(frame)*0.5
        s = self._scene_change_score(frame)*0.5
        score = g + s
        is_replay = score > 0.6
        if is_replay:
            self.consecutive_replay_frames += 1
        else:
            self.consecutive_replay_frames = max(0, self.consecutive_replay_frames - 1)
        final_flag = self.consecutive_replay_frames >= 3
        if final_flag:
            if not self.replay_segments or frame_number - self.replay_segments[-1]['end'] > 30:
                self.replay_segments.append({'start': frame_number,'end': frame_number,'confidence': score})
            else:
                self.replay_segments[-1]['end'] = frame_number
                self.replay_segments[-1]['confidence'] = max(self.replay_segments[-1]['confidence'], score)
        return final_flag
