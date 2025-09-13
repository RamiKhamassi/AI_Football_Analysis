import os
import cv2
import numpy as np
import torch
import argparse
import time
from pathlib import Path

from configs.configs import Configs
from trackers.player_tracker import PlayerTracker
from trackers.ball_tracker import BallTracker
from team_assigner.team_assigner import TeamAssigner
from ball_possession.ball_possession import BallPossessionDetector
from pass_interception_detector.pass_interception_detector import PassInterceptionDetector
from pass_interception_detector.player_ball_assigner import PlayerBallAssigner
from detectors import SimpleGoalDetector  # keep only goal from old detectors
from events import BallDetection, ImprovedCardDetector, ImprovedReplayDetector, CardEvent
from tactical_view.field_keypoint_detector import FieldKeypointDetector
from speed_and_distance_calculation.speed_distance_calculator import SpeedDistanceCalculator
from drawers.drawer_handler import DrawerHandler
from utils.video_utils import VideoUtils


def main(args):
    """
    Main function for the AI football analysis pipeline.
    
    Args:
        args: Command-line arguments.
    """
    # Start runtime timer
    wall_start = time.time()

    # Get configuration
    config = Configs()
    
    # Create output directories if they don't exist
    os.makedirs(config.output_video_dir, exist_ok=True)
    
    # Load input video
    input_video_path = args.input_video
    video_utils = VideoUtils()
    cap, fps, total_frames, width, height = video_utils.load_video(input_video_path)
    
    if cap is None:
        print(f"Error: Could not open video file {input_video_path}")
        return
    
    print(f"Processing video: {input_video_path}")
    print(f"FPS: {fps}, Total frames: {total_frames}, Resolution: {width}x{height}")
    
    # Initialize components
    player_tracker = PlayerTracker(config.player_model_path)
    ball_tracker = BallTracker(config.ball_model_path)
    team_assigner = TeamAssigner()
    ball_possession_detector = BallPossessionDetector()
    pass_interception_detector = PassInterceptionDetector()
    field_keypoint_detector = FieldKeypointDetector()
    speed_distance_calculator = SpeedDistanceCalculator(fps=fps)
    drawer_handler = DrawerHandler()
    # New detectors (goals, cards, replays)
    goal_detector = SimpleGoalDetector()
    card_detector = ImprovedCardDetector()
    replay_detector = ImprovedReplayDetector()
    goal_events = []
    card_events = []
    
    # Set drawing options from arguments
    drawer_handler.set_draw_options(
        draw_player_tracks=not args.no_player_tracks,
        draw_ball_tracks=not args.no_ball_tracks,
        draw_team_ball_control=not args.no_team_control,
        draw_pass_interceptions=not args.no_pass_detection,
        draw_field_keypoints=not args.no_field_keypoints,
        draw_frame_numbers=not args.no_frame_numbers,
        draw_tactical_view=False  # Force disable tactical view due to incompatible interface
    )
    
    # Determine number of frames to process with precedence: seconds > frame-limit > full video
    frames_to_process = total_frames
    if getattr(args, 'seconds', None) and args.seconds > 0 and fps:
        frames_to_process = min(int(args.seconds * fps), total_frames)
    elif args.frame_limit and args.frame_limit > 0:
        frames_to_process = min(args.frame_limit, total_frames)

    # Adaptive sampling: if target processing FPS specified (< original fps), compute step
    frame_step = 1
    if not getattr(args, 'no_auto_sampling', False) and args.process_fps > 0 and fps and args.process_fps < fps:
        frame_step = max(1, int(round(fps / args.process_fps)))
        print(f"Adaptive sampling enabled: original fps={fps:.2f}, target process_fps={args.process_fps}, frame_step={frame_step}")
    else:
        if getattr(args, 'no_auto_sampling', False):
            print("Adaptive sampling disabled via --no-auto-sampling")

    effective_processed_frames_est = frames_to_process // frame_step
    print(f"Planned frames to process (after sampling): ~{effective_processed_frames_est}/{frames_to_process}")
    
    # Initialize processing lists
    video_frames = []
    player_tracks_list = []
    ball_tracks_list = []
    
    # Step 1: Read video frames and track players and ball
    print("Step 1/7: Reading video frames and tracking players and ball...")
    frame_count = 0
    replay_skipped = 0
    
    while cap.isOpened() and frame_count < frames_to_process:
        ret, frame = cap.read()
        if not ret:
            break

        # Skip frames according to sampling (always keep first)
        if frame_count % frame_step != 0:
            frame_count += 1
            continue

        # Replay filtering early (skip storing replay frames)
        prev_frame = video_frames[-1] if video_frames else None
        if not getattr(args, 'no_replay_filter', False):
            try:
                if replay_detector.is_replay_frame(frame, frame_count, prev_frame):
                    replay_skipped += 1
                    frame_count += 1
                    if replay_skipped <= 5 or replay_skipped % 100 == 0:
                        print(f"  (Skipped replay frame {frame_count})")
                    continue
            except Exception as e:
                if frame_count < 5:
                    print(f"  [ReplayDetector] warning frame {frame_count}: {e}")

        # Store the frame
        video_frames.append(frame)
        
        # Track players
        player_detections, player_tracks = player_tracker.track_frame(frame)
        player_tracks_list.append(player_tracks)
        
        # Track ball
        ball_detections, ball_track = ball_tracker.track_frame(frame)
        ball_tracks_list.append(ball_track)

        # Extract ball bbox (robust formats)
        ball_entry = ball_track.get(1)
        ball_bbox = None
        if isinstance(ball_entry, dict):
            ball_bbox = ball_entry.get('bbox')
        elif isinstance(ball_entry, (list, tuple, np.ndarray)) and len(ball_entry) >= 4:
            ball_bbox = ball_entry

        # Initialize goal regions once (first processed frame only)
        if frame_count == 0:
            goal_detector.set_goal_regions(frame.shape)

        # Debug first frames: show ball detection status
        if frame_count < 30:
            print(f"  Frame {frame_count}: ball_entry={type(ball_entry).__name__ if ball_entry is not None else None} bbox={(np.round(ball_bbox,1).tolist() if isinstance(ball_bbox, np.ndarray) else ball_bbox)}")

        # Goal + card detection independent of ball bbox format
        if ball_bbox is not None:
            ball_obj = BallDetection(bbox=tuple(int(v) for v in ball_bbox[:4]), confidence=0.5)
            goal_event = goal_detector.detect_goal(ball_obj, frame_count, frame_count / fps if fps else frame_count)
            if goal_event:
                goal_events.append(goal_event)
                print(f"  ⚽ Goal frame {frame_count}")

        # Card detection every frame
        detected_cards = card_detector.detect_cards(frame, frame_count, frame_count / fps if fps else frame_count)
        if detected_cards:
            card_events.extend(detected_cards)
            for c in detected_cards:
                print(f"  🟨🟥 Card {c.card_type} frame {frame_count}")
        
        frame_count += 1
        if len(video_frames) % 100 == 0 and len(video_frames) > 0:
            print(f"  Stored {len(video_frames)} sampled frames (source frame index {frame_count}/{frames_to_process})")
    
    # Close video capture
    cap.release()
    print(f"  Read & kept {len(video_frames)} sampled frames out of source {frame_count} frames examined")
    if not getattr(args, 'no_replay_filter', False):
        if frame_count + replay_skipped > 0:
            print(f"  Replay frames skipped: {replay_skipped} (approx {(replay_skipped / (frame_count + replay_skipped))*100:.1f}% of examined frames)")
        else:
            print("  Replay frames skipped: 0")

    # --- Filter / remap players to limit global count (stability + realistic roster) ---
    def filter_and_remap_players(player_tracks_list, max_players=22):
        # Count occurrences per player id
        occ = {}
        for fr in player_tracks_list:
            for pid in fr.keys():
                occ[pid] = occ.get(pid, 0) + 1
        if not occ:
            return player_tracks_list, {}
        # Select top players by presence
        selected = sorted(occ.items(), key=lambda x: x[1], reverse=True)[:max_players]
        selected_ids = [pid for pid,_ in selected]
        id_map = {old: new_id for new_id, old in enumerate(selected_ids, start=1)}
        # Remap frames
        new_tracks = []
        for fr in player_tracks_list:
            nt = {}
            for pid, val in fr.items():
                if pid in id_map:
                    nt[id_map[pid]] = val
            new_tracks.append(nt)
        return new_tracks, id_map

    unique_before = len({pid for fr in player_tracks_list for pid in fr.keys()})
    player_tracks_list, remap = filter_and_remap_players(player_tracks_list, max_players=22)
    unique_after = len({pid for fr in player_tracks_list for pid in fr.keys()})
    if remap:
        print(f"[PlayerFilter] Unique players before: {unique_before} after filtering/remap: {unique_after}")
    
    # Step 2: Assign teams to players
    print("Step 2/7: Assigning teams to players...")
    team_assignments = team_assigner.assign_teams(video_frames, player_tracks_list)
    print(f"  Assigned teams to {len(team_assignments)} players")
    
    # Step 3: Detect ball possession using enhanced distance-based assignment
    print("Step 3/7: Detecting ball possession...")
    ball_assigner = PlayerBallAssigner()
    ball_possessions = []
    # Debug metrics
    debug_samples = 0
    max_debug_samples = 25
    
    for i in range(len(video_frames)):
        player_detections = player_tracks_list[i]
        # Robust ball bbox extraction (dict with bbox OR list of floats)
        raw_ball_entry = ball_tracks_list[i].get(1)
        ball_bbox = None
        if isinstance(raw_ball_entry, dict):
            ball_bbox = raw_ball_entry.get('bbox')
        elif isinstance(raw_ball_entry, (list, tuple)) and len(raw_ball_entry) >= 4:
            ball_bbox = raw_ball_entry
        if ball_bbox is not None and len(ball_bbox) >= 4:
            ball_bbox = [int(v) for v in ball_bbox[:4]]
        
        # Enhanced possession logic: find closest player with distance threshold
        assigned_player = -1
        if ball_bbox is not None and player_detections:
            ball_center = ((ball_bbox[0] + ball_bbox[2]) // 2,
                          (ball_bbox[1] + ball_bbox[3]) // 2)
            
            min_distance = float('inf')
            closest_player = None
            
            for player_id, player_data in player_detections.items():
                if 'bbox' in player_data or len(player_data) == 4:
                    # Handle both dict format and list format
                    bbox = player_data.get('bbox', player_data) if isinstance(player_data, dict) else player_data
                    player_center = ((bbox[0] + bbox[2]) // 2,
                                   (bbox[1] + bbox[3]) // 2)
                    
                    # Calculate Euclidean distance
                    distance = ((ball_center[0] - player_center[0])**2 + 
                               (ball_center[1] - player_center[1])**2)**0.5
                    
                    if distance < min_distance:
                        min_distance = distance
                        closest_player = player_id
            
            # Assign ball to closest player if within reasonable distance
            # Slightly relaxed threshold to encourage assignments
            if closest_player is not None and min_distance < 100:
                assigned_player = closest_player

                if debug_samples < max_debug_samples:
                    print(f"    Frame {i}: ball near player {closest_player} dist={min_distance:.1f} assign={assigned_player}")
                    debug_samples += 1
        
        else:
            if debug_samples < max_debug_samples:
                print(f"    Frame {i}: No ball bbox extracted (entry={raw_ball_entry})")
                debug_samples += 1

        ball_possessions.append(assigned_player)
    
    # Debug: Check possession distribution
    possession_counts = {}
    non_negative_possessions = 0
    for p in ball_possessions:
        if p != -1:
            non_negative_possessions += 1
            possession_counts[p] = possession_counts.get(p, 0) + 1
    
    print(f"  Processed ball possession for {len(ball_possessions)} frames")
    print(f"  Non-empty possession frames: {non_negative_possessions}/{len(ball_possessions)}")
    print(f"  Players with possession: {len(possession_counts)} unique players")
    if possession_counts:
        top_possessors = sorted(possession_counts.items(), key=lambda x: x[1], reverse=True)[:5]
        print(f"  Top possessors: {top_possessors}")
    
    # Optional possession smoothing to reduce flicker
    def smooth_possessions(seq, stable=3):
        if not seq:
            return seq
        res = seq[:]
        prev = seq[0]
        i = 1
        while i < len(seq):
            current = seq[i]
            if current != prev and current != -1:
                j = i
                while j < len(seq) and seq[j] == current and j - i < stable:
                    j += 1
                # If the run length of the new id is shorter than required stability, revert
                if j - i < stable:
                    for k in range(i, j):
                        res[k] = prev
                    i = j
                    continue
                else:
                    prev = current
            else:
                if current != -1:
                    prev = current
            i += 1
        return res

    raw_possessions = ball_possessions
    ball_possessions = smooth_possessions(ball_possessions, stable=3)
    if raw_possessions != ball_possessions:
        changed = sum(1 for a,b in zip(raw_possessions, ball_possessions) if a!=b)
        print(f"  Smoothing adjusted {changed} frames of possession assignments")

    # Step 4: Detect passes and interceptions
    print("Step 4/7: Detecting passes and interceptions...")
    pass_interceptions = pass_interception_detector.detect_passes_and_interceptions(
        player_tracks_list, ball_tracks_list, ball_possessions, team_assignments)
    print(f"  Detected {len(pass_interceptions)} pass/interception events")

    # Basic possession percentage (team level) using team assignments mapping
    # team_assignments is a list[frame_index][player_id] -> team_id
    team_possession_counts = {}
    for frame_idx, poss_pid in enumerate(ball_possessions):
        if poss_pid == -1:
            continue
        if frame_idx < len(team_assignments):
            frame_map = team_assignments[frame_idx]
            if poss_pid in frame_map:
                team = frame_map[possess_pid] if (possess_pid := poss_pid) else frame_map[poss_pid]
                team_possession_counts[team] = team_possession_counts.get(team, 0) + 1
    total_poss_frames = sum(team_possession_counts.values()) or 1
    team_possession_percent = {t: (c / total_poss_frames) * 100 for t, c in team_possession_counts.items()}
    print("  Team possession %:", team_possession_percent)

    # Aggregate passes & interceptions per team
    passes_per_team = {}
    interceptions_won = {}
    interceptions_conceded = {}
    for ev in pass_interceptions:
        if ev['type'] == 'pass':
            t = ev.get('team')
            if t is not None:
                passes_per_team[t] = passes_per_team.get(t, 0) + 1
        elif ev['type'] == 'interception':
            from_t = ev.get('from_team')
            to_t = ev.get('to_team')
            if to_t is not None:
                interceptions_won[to_t] = interceptions_won.get(to_t, 0) + 1
            if from_t is not None:
                interceptions_conceded[from_t] = interceptions_conceded.get(from_t, 0) + 1

    # Goals for / conceded (associate goal frame to team in possession closest to that frame)
    goals_for = {}
    goals_conceded = {}
    for g in goal_events:
        g_frame = g.frame_number if hasattr(g, 'frame_number') else None
        owning_team = None
        if g_frame is not None and 0 <= g_frame < len(team_assignments):
            # Use possession player at that frame if available
            poss_pid = ball_possessions[g_frame] if g_frame < len(ball_possessions) else -1
            if poss_pid != -1:
                frame_map = team_assignments[g_frame]
                if poss_pid in frame_map:
                    owning_team = frame_map[poss_pid]
        if owning_team is not None:
            goals_for[owning_team] = goals_for.get(owning_team, 0) + 1
    # Derive conceded: any team appearing in assignments minus its goals_for
    teams_present = set()
    for fr_map in team_assignments:
        for t in fr_map.values():
            teams_present.add(t)
    for t in teams_present:
        scored = goals_for.get(t, 0)
        conceded = sum(v for k, v in goals_for.items() if k != t)
        goals_conceded[t] = conceded

    summary_stats = {
        'team_possession_percent': team_possession_percent,
        'passes_per_team': passes_per_team,
        'interceptions_won': interceptions_won,
        'interceptions_conceded': interceptions_conceded,
        'goals': len(goal_events),
        'goals_for': goals_for,
        'goals_conceded': goals_conceded,
        'yellow_cards': sum(1 for c in card_events if c.card_type == 'yellow'),
        'red_cards': sum(1 for c in card_events if c.card_type == 'red'),
        'total_pass_events': sum(passes_per_team.values()),
        'total_interceptions': sum(interceptions_won.values()),
        'total_frames': len(video_frames)
    }
    
    # Step 5: Detect field keypoints for perspective transformation
    print("Step 5/7: Detecting field keypoints...")
    field_keypoints = field_keypoint_detector.process_video(video_frames, detect_each_frame=False)
    print(f"  Detected field keypoints for {len(field_keypoints)} frames")

    # Build homography list (same for all frames currently). Each item can be None if detection failed.
    homographies_per_frame = []
    base_H = None
    if field_keypoints and field_keypoints[0]:
        base_H = field_keypoint_detector.get_homography_matrix(field_keypoints[0])
    for _ in range(len(video_frames)):
        homographies_per_frame.append(base_H)
    
    # Step 6: Calculate speed and distance metrics
    print("Step 6/7: Calculating player speeds and distances...")
    player_distances, player_speeds = speed_distance_calculator.process_video(
        player_tracks_list, (height, width), homographies_per_frame=homographies_per_frame)
    
    # Get player stats
    player_stats = speed_distance_calculator.get_player_stats()
    print(f"  Calculated metrics for {len(player_stats)} players")
    
    # Print some stats
    for player_id, stats in player_stats.items():
        print(f"  Player {player_id}: Distance: {stats['total_distance']:.1f}m, "
              f"Max Speed: {stats['max_speed']:.1f} km/h, "
              f"Avg Speed: {stats['avg_speed']:.1f} km/h")
    
    # Step 7: Draw visualizations and save video
    print("Step 7/7: Drawing visualizations and saving video...")
    processed_frames = drawer_handler.draw_all(
        video_frames, player_tracks_list, ball_tracks_list,
        team_assignments, ball_possessions, pass_interceptions,
        field_keypoints, player_distances, player_speeds,
        goal_events=goal_events, card_events=card_events, summary_stats=summary_stats
    )
    
    # Prepare output video path
    input_filename = os.path.basename(input_video_path)
    output_filename = f"analyzed_{input_filename}"
    output_path = os.path.join(config.output_video_dir, output_filename)
    
    # Save output video
    # Base natural fps after sampling
    natural_fps = (fps / frame_step) if fps else fps
    output_fps = natural_fps
    if getattr(args, 'output_fps', 0.0) and args.output_fps > 0:
        desired = args.output_fps
        if desired <= 5:
            print(f"[OutputFPS] Ignoring too-low forced fps {desired}; keeping {natural_fps}")
        else:
            if desired > natural_fps and getattr(args, 'preserve_duration', False):
                # Need to duplicate frames so duration ~ original
                ratio = desired / natural_fps if natural_fps else 1
                duplicated = []
                for f in processed_frames:
                    # how many times to repeat this frame (round, but ensure >=1)
                    repeat = max(1, int(round(ratio)))
                    for _ in range(repeat):
                        duplicated.append(f)
                processed_frames = duplicated
                output_fps = desired
                print(f"[OutputFPS] Duplicated frames to reach {desired} fps (ratio~{ratio:.2f}); new frame count {len(processed_frames)}")
            else:
                # Just change playback speed: will shorten/lengthen perceived duration
                output_fps = desired
                print(f"[OutputFPS] Forcing playback fps={desired} (no frame duplication)")
    video_utils.save_video(processed_frames, output_path, output_fps)
    wall_end = time.time()
    elapsed = wall_end - wall_start
    processed_frames_count = len(video_frames)
    throughput_fps = processed_frames_count / elapsed if elapsed > 0 else 0
    print(f"Analysis complete! Output saved to: {output_path}")
    print(f"Runtime: {elapsed:.2f}s | Sampled frames processed: {processed_frames_count} | Throughput: {throughput_fps:.2f} fps (sampling step={frame_step})")
    print(f"Goals detected: {len(goal_events)} | Yellow cards: {summary_stats['yellow_cards']} | Red cards: {summary_stats['red_cards']} | Replay segments: {len(replay_detector.replay_segments)}")

    # Comprehensive summary
    print("\n==== MATCH SUMMARY ====")
    for team, pct in summary_stats['team_possession_percent'].items():
        print(f" Team {team}: {pct:.1f}% possession, Passes: {summary_stats['passes_per_team'].get(team,0)}, Interceptions Won: {summary_stats['interceptions_won'].get(team,0)} Conceded: {summary_stats['interceptions_conceded'].get(team,0)}, Goals For: {summary_stats['goals_for'].get(team,0)} Goals Conceded: {summary_stats['goals_conceded'].get(team,0)}")
    print(f" Total Passes: {summary_stats['total_pass_events']} | Total Interceptions: {summary_stats['total_interceptions']} | Total Goals: {summary_stats['goals']}")
    print("======================\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AI Football Analysis")
    
    parser.add_argument("--input-video", "-i", type=str, required=True,
                        help="Path to the input video file")
    
    parser.add_argument("--frame-limit", "-l", type=int, default=0,
                        help="Limit processing to this many frames (0 for full length unless --seconds used)")
    parser.add_argument("--seconds", "-t", type=float, default=0.0,
                        help="Limit processing to first N seconds (overrides --frame-limit if both provided)")
    
    parser.add_argument("--no-player-tracks", action="store_true",
                        help="Disable player tracks visualization")
    
    parser.add_argument("--no-ball-tracks", action="store_true",
                        help="Disable ball tracks visualization")
    
    parser.add_argument("--no-team-control", action="store_true",
                        help="Disable team ball control visualization")
    
    parser.add_argument("--no-pass-detection", action="store_true",
                        help="Disable pass and interception detection visualization")
    
    parser.add_argument("--no-field-keypoints", action="store_true",
                        help="Disable field keypoints visualization")
    
    parser.add_argument("--no-frame-numbers", action="store_true",
                        help="Disable frame number visualization")
    
    parser.add_argument("--no-tactical-view", action="store_true",
                        help="Disable tactical view visualization")
    
    parser.add_argument("--no-speed-distance", action="store_true",
                        help="Disable speed and distance visualization")
    parser.add_argument("--process-fps", type=float, default=0.0,
                        help="Target processing FPS (adaptive sampling). If < video fps, frames are skipped.")
    parser.add_argument("--no-auto-sampling", action="store_true",
                        help="Disable adaptive frame sampling even if --process-fps provided")
    parser.add_argument("--no-replay-filter", action="store_true",
                        help="Do NOT skip frames detected as replays (process everything)")
    parser.add_argument("--output-fps", type=float, default=0.0,
                        help="Force output video FPS (e.g., 60). If 0, auto (original fps / sampling)")
    parser.add_argument("--preserve-duration", action="store_true",
                        help="When increasing output FPS above natural, duplicate frames to keep original duration")
    
    args = parser.parse_args()
    
    # Check if CUDA is available
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    
    main(args)