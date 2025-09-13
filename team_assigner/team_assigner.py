import cv2
import numpy as np
from sklearn.cluster import KMeans
import sys
sys.path.append('../')
from utils.bbox_utils import get_center_of_bbox

class TeamAssigner:
    """Assigns players to teams based on their jersey colors with improved robustness."""
    def __init__(self):
        self.team_colors = {}
        self.player_team_dict = {}
        self.kmeans_model = None
        self.min_players_for_init = 4
        self.n_init = 8

    def _extract_player_torso(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        x1 = int(max(0, x1)); y1 = int(max(0, y1)); x2 = int(min(frame.shape[1]-1, x2)); y2 = int(min(frame.shape[0]-1, y2))
        player_img = frame[y1:y2, x1:x2]
        if player_img.size == 0:
            return None
        h = player_img.shape[0]
        torso = player_img[int(h*0.15):int(h*0.55), :]
        if torso.size == 0:
            return None
        return torso

    def _dominant_color_excluding_background(self, torso_img):
        # Perform 2-cluster kmeans and exclude cluster matching corners majority (background)
        img2d = torso_img.reshape(-1, 3)
        if img2d.shape[0] < 20:
            return np.mean(img2d, axis=0)
        kmeans = KMeans(n_clusters=2, init='k-means++', n_init=1)
        kmeans.fit(img2d)
        labels = kmeans.labels_.reshape(torso_img.shape[0], torso_img.shape[1])
        # Corner sampling
        corners = [labels[0,0], labels[0,-1], labels[-1,0], labels[-1,-1]]
        bg_cluster = max(set(corners), key=corners.count)
        fg_cluster = 1 - bg_cluster
        return kmeans.cluster_centers_[fg_cluster]

    def get_player_color(self, frame, bbox):
        torso = self._extract_player_torso(frame, bbox)
        if torso is None:
            x1,y1,x2,y2 = map(int,bbox)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return np.array([128,128,128])
            return np.mean(crop.reshape(-1,3), axis=0)
        return self._dominant_color_excluding_background(torso)

    def assign_team_color(self, frame, player_detections):
        player_colors = []
        for player_id, player_data in player_detections.items():
            bbox = player_data if isinstance(player_data, (list, tuple, np.ndarray)) else player_data.get('bbox')
            if bbox is None:
                continue
            color = self.get_player_color(frame, bbox)
            player_colors.append(color)
        if len(player_colors) < self.min_players_for_init:
            # fallback defaults (blue/red)
            self.team_colors = {1: np.array([255,0,0]), 2: np.array([0,0,255])}
            return self.team_colors
        kmeans = KMeans(n_clusters=2, init='k-means++', n_init=self.n_init)
        kmeans.fit(player_colors)
        self.kmeans_model = kmeans
        self.team_colors = {1: kmeans.cluster_centers_[0], 2: kmeans.cluster_centers_[1]}
        return self.team_colors

    def get_player_team(self, frame, player_bbox, player_id):
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        if self.kmeans_model is None:
            # assign alternately until model built
            team_id = 1 if (len(self.player_team_dict) % 2) == 0 else 2
            self.player_team_dict[player_id] = team_id
            return team_id
        color = self.get_player_color(frame, player_bbox)
        team_id = int(self.kmeans_model.predict(color.reshape(1,-1))[0]) + 1
        self.player_team_dict[player_id] = team_id
        return team_id

    def assign_teams(self, frames, player_tracks):
        team_assignments = []
        initialized = False
        for idx, (frame, detections) in enumerate(zip(frames, player_tracks)):
            frame_assignments = {}
            if not initialized and len(detections) >= self.min_players_for_init:
                # Build colors using raw detection bboxes structure from current pipeline
                simple_det_map = {}
                for pid, pdata in detections.items():
                    if isinstance(pdata, dict) and 'bbox' in pdata and pdata['bbox'] is not None:
                        simple_det_map[pid] = pdata['bbox']
                    elif isinstance(pdata, (list, tuple, np.ndarray)) and len(pdata) >= 4:
                        simple_det_map[pid] = pdata
                self.assign_team_color(frame, simple_det_map)
                initialized = True
            for pid, pdata in detections.items():
                if isinstance(pdata, dict):
                    bbox = pdata.get('bbox')
                elif isinstance(pdata, (list, tuple, np.ndarray)) and len(pdata) >= 4:
                    bbox = pdata
                else:
                    bbox = None
                if bbox is None:
                    continue
                team_id = self.get_player_team(frame, bbox, pid)
                frame_assignments[pid] = team_id
            team_assignments.append(frame_assignments)
        return team_assignments
