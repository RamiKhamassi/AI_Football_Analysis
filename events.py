from dataclasses import dataclass
from typing import Tuple, List, Optional
import numpy as np
import cv2
from collections import deque

@dataclass
class PlayerDetection:
    player_id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    team: Optional[str] = None
    position: Optional[str] = None
    confidence: float = 0.0

@dataclass
class BallDetection:
    bbox: Tuple[int, int, int, int]
    confidence: float
    possession_player_id: Optional[int] = None

@dataclass
class GoalEvent:
    timestamp: float
    frame_number: int
    team: Optional[str]
    confidence: float
    goal_mouth_region: Tuple[int, int, int, int]
    ball_trajectory: List[Tuple[int, int]]
    goal_type: str = "field_goal"

@dataclass
class CardEvent:
    timestamp: float
    frame_number: int
    card_type: str  # 'yellow' or 'red'
    confidence: float
    referee_bbox: Optional[Tuple[int, int, int, int]]
    card_region: Tuple[int, int, int, int]
    player_involved: Optional[int] = None


class ImprovedCardDetector:
    """Improved card detector with stricter filtering to reduce false positives."""
    def __init__(self):
        self.card_events: List[CardEvent] = []
        self.card_color_ranges = {
            'yellow': {'lower': np.array([20, 120, 120]), 'upper': np.array([35, 255, 255])},
            'red': {'lower': np.array([0, 120, 120]), 'upper': np.array([10, 255, 255])}
        }
        self.min_card_area = 800
        self.max_card_area = 4000
        self.card_aspect_ratio_range = (0.5, 2.0)

    def detect_cards(self, frame: np.ndarray, frame_number: int, timestamp: float) -> List[CardEvent]:
        detected_cards: List[CardEvent] = []
        try:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            for card_type, color_range in self.card_color_ranges.items():
                mask = cv2.inRange(hsv, color_range['lower'], color_range['upper'])
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    area = cv2.contourArea(contour)
                    if not (self.min_card_area < area < self.max_card_area):
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    aspect_ratio = w / max(h, 1)
                    if not (self.card_aspect_ratio_range[0] < aspect_ratio < self.card_aspect_ratio_range[1]):
                        continue
                    referee_score = self._detect_referee_context(frame, x, y, w, h)
                    if referee_score <= 0.3:
                        continue
                    confidence = self._calculate_improved_confidence(frame, (x, y, w, h), contour, card_type, referee_score, frame_number)
                    if confidence > 0.8:
                        evt = CardEvent(
                            timestamp=timestamp,
                            frame_number=frame_number,
                            card_type=card_type,
                            confidence=confidence,
                            referee_bbox=None,
                            card_region=(x, y, x + w, y + h)
                        )
                        detected_cards.append(evt)
                        self.card_events.append(evt)
        except Exception as e:
            print(f"Warning: Improved card detection failed: {e}")
        return detected_cards

    def _detect_referee_context(self, frame: np.ndarray, x: int, y: int, w: int, h: int) -> float:
        margin = 50
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, x - margin)
        y1 = max(0, y - margin)
        x2 = min(w_frame, x + w + margin)
        y2 = min(h_frame, y + h + margin)
        region = frame[y1:y2, x1:x2]
        if region.size == 0:
            return 0.0
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 255, 80]))
        dark_ratio = float(np.sum(dark_mask > 0)) / (region.shape[0] * region.shape[1])
        return dark_ratio

    def _calculate_improved_confidence(self, frame: np.ndarray, bbox: tuple, contour: np.ndarray, card_type: str, referee_score: float, frame_number: int) -> float:
        x, y, w, h = bbox
        confidence = 0.0
        area = cv2.contourArea(contour)
        optimal_area = 1500
        area_conf = 1.0 - abs(area - optimal_area) / optimal_area
        confidence += max(0, area_conf) * 0.2
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        if solidity > 0.8:
            confidence += 0.2
        x1, y1, x2, y2 = x, y, x + w, y + h
        region = frame[y1:y2, x1:x2]
        if region.size > 0:
            confidence += self._color_consistency(region, card_type) * 0.3
        confidence += referee_score * 0.3
        recent = [c for c in self.card_events[-20:] if abs(c.frame_number - frame_number) < 60]
        if len(recent) > 3:
            confidence *= 0.5
        return min(confidence, 1.0)

    def _color_consistency(self, region: np.ndarray, card_type: str) -> float:
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        hue = hsv[:, :, 0]
        hue_hist = cv2.calcHist([hue], [0], None, [180], [0, 180])
        if card_type == 'yellow':
            target, tol = 25, 3
        else:
            target, tol = 5, 5
        start = max(0, target - tol)
        end = min(180, target + tol)
        target_sum = np.sum(hue_hist[start:end])
        total = np.sum(hue_hist)
        if total <= 0:
            return 0.0
        ratio = target_sum / total
        return ratio if ratio > 0.7 else 0.0


class ImprovedReplayDetector:
    """Replay detector with sensitivity controls. Returns True for replay frames."""
    def __init__(self, buffer_size: int = 60):
        self.buffer_size = buffer_size
        self.frame_buffer = deque(maxlen=buffer_size)
        self.hist_buffer = deque(maxlen=30)
        self.optical_flow_buffer = deque(maxlen=10)
        self.replay_segments: List[dict] = []
        self.slow_motion_threshold = 2.0
        self.graphics_overlay_threshold = 0.1
        self.scene_change_threshold = 0.3
        self.temporal_consistency_threshold = 0.4
        self.consecutive_replay_frames = 0
        self.replay_confidence_buffer = deque(maxlen=30)
        self.is_currently_replay = False

    def _graphics_overlay_score(self, frame: np.ndarray) -> float:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 30, 255]))
        bright_mask = cv2.inRange(hsv, np.array([0, 80, 120]), np.array([180, 255, 255]))
        combined = cv2.bitwise_or(white_mask, bright_mask)
        top = combined[:h//3, :]
        bottom = combined[2*h//3:, :]
        top_ratio = np.sum(top) / (top.size * 255)
        bottom_ratio = np.sum(bottom) / (bottom.size * 255)
        score = max(top_ratio, bottom_ratio)
        # small scan for text-like variance
        regions = [frame[h-60:h-10, w-150:w-10], frame[10:60, w-150:w-10], frame[10:60, 10:150]]
        for r in regions:
            if r.size > 0:
                var = cv2.Laplacian(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
                if var > 80:
                    score += 0.05
        return min(score, 1.0)

    def _scene_transition_score(self, frame: np.ndarray) -> float:
        try:
            if len(self.hist_buffer) < 5:
                return 0.0
            hist = cv2.calcHist([frame], [0,1,2], None, [32,32,32], [0,256,0,256,0,256])
            hist = cv2.normalize(hist, hist).flatten()
            self.hist_buffer.append(hist)
            sims = []
            for i in range(max(1, len(self.hist_buffer)-10), len(self.hist_buffer)-1):
                prev = self.hist_buffer[i]
                sim = cv2.compareHist(hist.astype(np.float32), prev.astype(np.float32), cv2.HISTCMP_CORREL)
                sims.append(sim)
            if not sims:
                return 0.0
            avg_sim = np.mean(sims)
            min_sim = min(sims)
            score = 1.0 - avg_sim
            if min_sim < 0.3:
                score += 0.3
            return min(score, 1.0)
        except Exception as e:
            print(f"Warning: scene transition failed: {e}")
            return 0.0

    def _slow_motion_score(self, frame: np.ndarray, prev: Optional[np.ndarray]) -> float:
        if prev is None:
            return 0.0
        try:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gp = cv2.cvtColor(prev, cv2.COLOR_BGR2GRAY)
            corners = cv2.goodFeaturesToTrack(gp, maxCorners=200, qualityLevel=0.01, minDistance=10)
            if corners is None or len(corners) < 10:
                return 0.0
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(gp, g, corners, None, winSize=(15,15), maxLevel=2,
                                                            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
            good_prev = corners[status==1]
            good_next = next_pts[status==1]
            if len(good_prev) < 5:
                return 0.0
            disp = np.sqrt(np.sum((good_next - good_prev)**2, axis=1))
            avg_disp = float(np.mean(disp))
            self.optical_flow_buffer.append(avg_disp)
            if len(self.optical_flow_buffer) > 3:
                recent_avg = np.mean(list(self.optical_flow_buffer)[-3:])
                overall_avg = np.mean(list(self.optical_flow_buffer))
                if overall_avg > 0 and (recent_avg/overall_avg) < 0.7:
                    return 0.8
            return avg_disp / 50.0
        except Exception as e:
            print(f"Warning: slow motion score failed: {e}")
            return 0.0

    def is_replay_frame(self, frame: np.ndarray, frame_number: int, prev_frame: Optional[np.ndarray]=None) -> bool:
        score = 0.0
        g_score = self._graphics_overlay_score(frame)
        score += g_score * 0.4
        sm_score = self._slow_motion_score(frame, prev_frame)
        if sm_score > 0.5:
            score += 0.4
        t_score = self._scene_transition_score(frame)
        score += t_score * 0.2
        self.replay_confidence_buffer.append(score)
        is_replay = score > 0.35
        if is_replay:
            self.consecutive_replay_frames += 1
            if not self.is_currently_replay and self.consecutive_replay_frames >= 2:
                self.is_currently_replay = True
        else:
            self.consecutive_replay_frames = max(0, self.consecutive_replay_frames - 1)
            if self.is_currently_replay and self.consecutive_replay_frames <= 1:
                self.is_currently_replay = False
        final_flag = self.is_currently_replay
        if final_flag:
            if not self.replay_segments or frame_number - self.replay_segments[-1]['end'] > 15:
                self.replay_segments.append({'start': frame_number, 'end': frame_number, 'confidence': score})
            else:
                self.replay_segments[-1]['end'] = frame_number
                self.replay_segments[-1]['confidence'] = max(self.replay_segments[-1]['confidence'], score)
        return final_flag

