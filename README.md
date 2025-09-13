# AI Football Analysis

A computer vision-based system for automated football match analysis using machine learning and computer vision techniques.

## Overview

This project provides a comprehensive system for analyzing football games using AI. It detects players and the ball, tracks their movement, identifies team assignments, detects ball possession, analyzes passes and interceptions, creates a tactical view of the game, and calculates player speed and distance metrics.

## Features

- **Player detection and tracking**: Detects and tracks players throughout the video
- **Ball detection and tracking**: Detects and tracks the football with trajectory smoothing
- **Team assignment**: Automatically assigns players to teams based on jersey colors
- **Ball possession detection**: Determines which player has possession of the ball
- **Pass and interception detection**: Identifies passes between players and interceptions
- **Tactical view**: Creates a top-down view of the field showing player positions
- **Speed and distance calculation**: Measures player speeds and distances covered
- **Field keypoint detection**: Detects field boundaries for perspective transformation
- **Visualization tools**: Multiple visualization options for analysis results

## Project Structure

```
AI_Football_Analysis/
    ball_possession/          # Ball possession detection
    configs/                  # Configuration parameters
    drawers/                  # Visualization components
    images/                   # Images for documentation
    input_videos/             # Input video storage
    models/                   # Pre-trained ML models
    output_videos/            # Analysis output videos
    pass_interception_detector/  # Pass and interception detection
    speed_and_distance_calculation/  # Player metrics calculation
    stubs/                    # Stub implementations for testing
    tactical_view/            # Tactical view generation
    team_assigner/            # Team assignment algorithms
    trackers/                 # Player and ball tracking
    training/                 # Model training scripts
    utils/                    # Utility functions
    main.py                   # Main execution script
```

## Requirements

- Python 3.8+
- PyTorch
- OpenCV
- NumPy
- Supervision
- Transformers
- Ultralytics YOLO

## Installation

1. Clone the repository:
```
git clone https://github.com/RamiKhamassi/AI_Football_Analysis.git
cd AI_Football_Analysis
```

2. Create a virtual environment and activate it:
```
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install the required packages:
```
pip install -r requirements.txt
```

4. Download the pre-trained models:
- Download YOLOv8 models for player and ball detection
- Place the models in the `models/` directory

## Usage

Run the main script with an input video:

```
python main.py --input-video path/to/your/football/video.mp4
```

### Command-line Arguments

- `--input-video`, `-i`: Path to the input video file (required)
- `--frame-limit`, `-l`: Limit processing to this many frames (0 for all frames)
- `--no-player-tracks`: Disable player tracks visualization
- `--no-ball-tracks`: Disable ball tracks visualization
- `--no-team-control`: Disable team ball control visualization
- `--no-pass-detection`: Disable pass and interception detection visualization
- `--no-field-keypoints`: Disable field keypoints visualization
- `--no-frame-numbers`: Disable frame number visualization
- `--no-tactical-view`: Disable tactical view visualization
- `--no-speed-distance`: Disable speed and distance visualization

## Example

```
python main.py --input-video input_videos/football_match.mp4 --frame-limit 1000
```

This will process the first 1000 frames of the video and save the analyzed output to `output_videos/analyzed_football_match.mp4`.

## Custom Models

To use custom-trained models:

1. Update the model paths in `configs/configs.py`
2. Make sure the models are compatible with the detection format expected by the trackers

## Limitations

- Requires good quality video with clear visibility of players and ball
- Performance depends on hardware capabilities (GPU recommended)
- Accuracy of team assignment depends on distinct jersey colors
- Field keypoint detection works best on well-marked standard fields

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgements

- This project was adapted from an AI basketball analysis system
- YOLOv8 for object detection
- ByteTrack for object tracking
- Supervision library for detection visualization
- CLIP model for zero-shot classification
