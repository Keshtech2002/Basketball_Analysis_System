# Basketball Analysis System

A complete computer vision project that analyzes basketball video footage and produces an annotated video containing player tracks, team assignments, ball possession, passes, interceptions, court perspective, and estimated player speed and distance.

The project combines three custom YOLO detections, ByteTrack tracking, Fashion-CLIP team classification, court homography, and OpenCV overlays.

## Demo Workflow

```text
Input basketball video
        |
        v
Read and decode frames
        |
        +--> Player detection + ByteTrack
        +--> Ball detection + filtering/interpolation
        +--> Court keypoint detection
        |
        v
Team assignment + ball possession
        |
        v
Pass/interception + tactical map + speed/distance analysis
        |
        v
Annotated output video
```

## What This Project Does

- Detects and tracks basketball players in each video frame.
- Detects and tracks the basketball while removing unreliable detections and filling missing positions.
- Detects important court keypoints such as sidelines, the center line, and free-throw lines.
- Assigns visible players to **Team 1** or **Team 2** using jersey appearance.
- Estimates which player is in possession of the ball.
- Calculates a running team possession percentage.
- Detects passes between teammates and interceptions by opponents.
- Maps real-world court coordinates and player positions onto a tactical court view.
- Estimates distance and speed for tracked players.
- Saves all annotations in a new AVI video.

## Output Example

The final video can contain:

- Player bounding boxes and track IDs.
- Team-specific player colors.
- A red triangle above the player with possession.
- A green pointer near the ball.
- Detected court keypoints.
- Team 1 and Team 2 ball-control percentages.
- Pass and interception totals.
- A mini tactical court with player positions.
- Estimated distance and speed below each tracked player.

## Technology Stack

- **Python 3.8+**
- **Ultralytics YOLO** for player, ball, and court-keypoint detection.
- **Supervision** for player tracking with ByteTrack.
- **OpenCV** for frame reading, writing, transformations, and overlays.
- **Fashion-CLIP** for jersey/team classification.
- **PyTorch/Transformers** for running Fashion-CLIP.
- **NumPy** and **Pandas** for numerical processing and ball-track interpolation.
- **Pillow** for converting image crops before team classification.

## Project Structure

```text
Basketball_Analysis_System/
├── main.py                         # Main pipeline entry point
├── README.md                       # Project documentation
├── yolov8x.pt                      # Additional/base YOLO weight file
├── input_videos/                   # Source basketball videos
│   ├── video_1.mp4
│   ├── video_2.mp4
│   └── video_3.mp4
├── output_videos/                  # Generated annotated AVI videos
├── models/                         # Trained YOLO weights
│   ├── player_detector.pt
│   ├── ball_detector_model.pt
│   └── court_keypoint_detector.pt
├── stubs/                          # Cached intermediate analysis results
├── images/
│   ├── basketball_court.png        # Tactical court background
│   └── basketball-court-dimensions.png
├── configs/
│   ├── __init__.py
│   └── configs.py                  # Default model, stub, and output paths
├── utils/
│   ├── __init__.py
│   ├── bbox_utils.py               # Bounding-box geometry helpers
│   ├── stubs_utils.py              # Pickle cache read/write helpers
│   └── video_utils.py              # Video reading and saving helpers
├── trackers/
│   ├── __init__.py
│   ├── player_tracker.py           # YOLO + ByteTrack player tracking
│   └── ball_tracker.py             # Ball detection, filtering, and interpolation
├── team_assigner/
│   ├── __init__.py
│   └── team_assigner.py            # Fashion-CLIP jersey/team assignment
├── ball_aquisition/
│   ├── __init__.py
│   └── ball_aquisition_detector.py # Ball-possession estimation
├── pass_and_interception_detector/
│   ├── __init__.py
│   └── pass_and_interception_detector.py
├── court_keypoint_detector/
│   ├── __init__.py
│   └── court_keypoint_detector.py # Court keypoint inference
├── tactical_view_converter/
│   ├── __init__.py
│   ├── homography.py               # Perspective transformation math
│   └── tactical_view_converter.py # Map players from video to court coordinates
├── speed_and_distance_calculator/
│   ├── __init__.py
│   └── speed_and_distance_calculator.py
├── drawers/
│   ├── __init__.py
│   ├── player_tracks_drawer.py
│   ├── ball_tracks_drawer.py
│   ├── court_key_points_drawer.py
│   ├── team_ball_control_drawer.py
│   ├── pass_and_interceptions_drawer.py
│   ├── tactical_view_drawer.py
│   ├── speed_and_distance_drawer.py
│   └── utils.py                    # Shared ellipse/triangle drawing helpers
└── training_notebooks/
    ├── basketball_player_detection_training.ipynb
    ├── basketball_ball_training.ipynb
    └── basketball_court_keypoint_training.ipynb
```

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd Basketball_Analysis_System
```

Replace `<your-repository-url>` with the URL of this repository.

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

For Windows PowerShell:

```powershell
py -m venv venv
venv\Scripts\Activate.ps1
```

### 3. Install Required Packages

There is currently no `requirements.txt` in the repository. Install the main dependencies manually:

```bash
pip install ultralytics supervision opencv-python numpy pandas pillow transformers torch
```

If you have an NVIDIA GPU and a compatible CUDA build of PyTorch, installing the CUDA-enabled PyTorch build may provide faster inference. CPU inference is also supported, but will be slower.

### 4. Confirm Model and Image Files

Make sure these files exist before running the project:

- `models/player_detector.pt`
- `models/ball_detector_model.pt`
- `models/court_keypoint_detector.pt`
- `images/basketball_court.png`

A Fashion-CLIP model is downloaded automatically from Hugging Face when team assignment first runs. Internet access is required on that first run unless the model is already cached locally.

## Quick Start

The repository already includes three sample videos and example cached results.

```bash
python main.py input_videos/video_1.mp4
```

The default output is:

```text
output_videos/output_video.avi
```

To choose another output location:

```bash
python main.py input_videos/video_2.mp4 --output_video_path output_videos/video_2_result.avi
```

To use a different cache directory:

```bash
python main.py input_videos/video_1.mp4 --stub_path stubs
```

### Command-Line Arguments

| Argument | Required | Default | Description |
|---|---:|---|---|
| `input_video` | Yes | None | Path to the input video. |
| `--output_video_path` | No | `output_videos/output_video.avi` | Destination for the processed AVI file. |
| `--stub_path` | No | `stubs` | Directory containing cached analysis objects. |

## Important: Caches and Input Videos

The project can save intermediate results in `.pkl` files under `stubs/`:

- `player_track_stubs.pkl`
- `ball_track_stubs.pkl`
- `court_key_points_stub.pkl`
- `player_assignment_stub.pkl`

These caches speed up repeated runs. However, they are not automatically tied to the input-video filename. If you process a new or significantly different video, delete the cache files or point `--stub_path` to a new empty directory:

```bash
mkdir -p stubs/new_video
python main.py input_videos/video_2.mp4 --stub_path stubs/new_video
```

Set `read_from_stub=True` in `main.py` only when the cached results match the current video.

## How the Main Pipeline Works

`main.py` orchestrates the complete workflow:

1. **Read the video** into memory with `read_video()`.
2. **Load player and ball YOLO models** from `models/`.
3. **Load the court-keypoint model**.
4. **Track players** using YOLO detections and ByteTrack.
5. **Detect the ball**, keep the highest-confidence detection per frame, remove implausible jumps, and interpolate gaps.
6. **Detect court keypoints** for perspective mapping.
7. **Assign teams** by comparing the player's visible jersey crop against "white shirt" and "dark red shirt" descriptions.
8. **Determine ball possession** from the relative position and overlap of player and ball boxes.
9. **Detect passes and interceptions** from possession changes and team assignments.
10. **Convert player foot positions** into tactical-court coordinates using homography.
11. **Estimate speed and distance** using court dimensions and frame count.
12. **Draw every visual result** onto the original frames.
13. **Encode and save** the result as an AVI file.

## File and Module Guide

### Core Entry Point

- `main.py`: Creates the objects, calls each processing stage, and saves the final video.
- `configs/configs.py`: Stores default model paths, cache directory, and output path.
- `configs/__init__.py`: Makes the configuration values available as package imports.

### Video Utilities

- `utils/video_utils.py`: Reads all frames with OpenCV and saves output frames with the XVID codec.
- `utils/bbox_utils.py`: Calculates bounding-box centers, widths, foot positions, and distances.
- `utils/stubs_utils.py`: Saves and loads intermediate Python objects using `pickle`.

### Detection and Tracking

- `trackers/player_tracker.py`: Runs the player model in batches and keeps player IDs through frames using ByteTrack.
- `trackers/ball_tracker.py`: Selects the most confident ball detection, removes unrealistic movements, and interpolates missing detections.
- `court_keypoint_detector/court_keypoint_detector.py`: Finds court landmarks needed to build the tactical view.

### Team and Event Analysis

- `team_assigner/team_assigner.py`: Uses Fashion-CLIP and cached player IDs to classify players as Team 1 or Team 2.
- `ball_aquisition/ball_aquisition_detector.py`: Chooses the nearest/most-contained player as the ball possessor.
- `pass_and_interception_detector/pass_and_interception_detector.py`: Compares possession changes to identify passes and interceptions.

### Tactical and Performance Analysis

- `tactical_view_converter/homography.py`: Computes a perspective matrix and transforms pixel coordinates.
- `tactical_view_converter/tactical_view_converter.py`: Defines court landmarks and converts player foot positions to a tactical map.
- `speed_and_distance_calculator/speed_and_distance_calculator.py`: Converts tactical pixels to meters and computes speed in km/h.

### Drawing and Visualization

- `drawers/player_tracks_drawer.py`: Draws player ellipses, IDs, team colors, and ball-possession triangles.
- `drawers/ball_tracks_drawer.py`: Draws a green pointer at the ball position.
- `drawers/court_key_points_drawer.py`: Draws detected court landmarks.
- `drawers/team_ball_control_drawer.py`: Draws cumulative team ball-control percentages.
- `drawers/pass_and_interceptions_drawer.py`: Draws pass and interception totals.
- `drawers/tactical_view_drawer.py`: Draws the mini-court and transformed players.
- `drawers/speed_and_distance_drawer.py`: Writes distance and speed next to players.
- `drawers/utils.py`: Provides shared ellipse and triangle drawing functions.

## Understanding the Data Structures

The pipeline uses lists in which each index corresponds to a video frame.

```python
player_tracks[frame_number][track_id] = {
    "bbox": [x1, y1, x2, y2]
}
```

```python
player_assignment[frame_number][track_id] = team_id
# team_id is 1 or 2
```

```python
ball_acquisition[frame_number] = player_id
# -1 means no player has confirmed possession
```

```python
tactical_positions[frame_number][track_id] = [court_x, court_y]
```

These conventions make it possible to inspect individual stages or build new overlays.

## Customizing the Project

### Change the Team Jersey Types

Edit the constructor defaults in `team_assigner/team_assigner.py`:

```python
def __init__(
    self,
    team_1_class_name="white shirt",
    team_2_class_name="dark red shirt",
):
```

Descriptions that match the jerseys in your footage usually produce better results than generic labels.

### Change Team Colors

Team colors are set in the drawer constructors. OpenCV uses BGR channel order, even where a variable may list RGB-like values.

Example:

```python
PlayerTracksDrawer(team_1_color=[255, 245, 238], team_2_color=[128, 0, 0])
```

### Change Court Dimensions

Court dimensions and tactical-view coordinates are defined in `tactical_view_converter/tactical_view_converter.py`. Update these values only if your tactical mapping or metric calculations should use a different court scale.

### Change Speed or Possession Thresholds

- Ball possession threshold: `BallAquisitionDetector.possession_threshold`
- Required consecutive possession frames: `BallAquisitionDetector.min_frames`
- Ball containment threshold: `BallAquisitionDetector.containment_threshold`
- Ball filtering movement threshold: `BallTracker.maximum_allowed_distance`
- Speed calculation window/FPS: `SpeedAndDistanceCalculator.calculate_speed()`

## Training Your Own Models

The notebooks under `training_notebooks/` document model training workflows:

- `basketball_player_detection_training.ipynb`
- `basketball_ball_training.ipynb`
- `basketball_court_keypoint_training.ipynb`

After training, place the resulting `.pt` files in `models/` and update their paths in `configs/configs.py`.

## Troubleshooting

### The Script Uses the Wrong Input Video

A positional argument is defined in `main.py`, but the current pipeline reads `input_videos/video_3.mp4` directly. To use the argument consistently, change:

```python
video_frames = read_video("input_videos/video_3.mp4")
```

to:

```python
video_frames = read_video(args.input_video)
```

### `ModuleNotFoundError`

Install the missing package in the active virtual environment:

```bash
pip install <package-name>
```

Run `python` instead of another system Python only if package installs use one environment and execution uses another.

### No Model Download or Team Assignment

If team assignment is the first failure, verify internet access and the Hugging Face cache. For offline use, pre-download `patrickjohncyh/fashion-clip` before running.

### The Output Video Is Not Created

Check that:

- The input video exists.
- `main.py` can read it.
- The output parent directory exists.
- The output filename ends in `.avi`.

The default writer uses OpenCV's XVID codec.

### Tracking or Metrics Are Inaccurate

Try:

- A clearer, less compressed input video.
- A higher-confidence or better-trained detector.
- A new cache directory for a different video.
- More accurate court keypoint detections.
- A stable camera angle that clearly shows both teams.

Speed and distance estimates depend heavily on homography accuracy, tracking stability, court dimensions, and the assumed FPS.

## Known Limitations

- Team assignment assumes the two teams have distinguishable jersey appearances.
- Possession detection is geometric and can be incorrect during crowded play or when the ball is airborne.
- Passing and interception detection are inferred from possession changes, not from the ball's path.
- Tactical projection requires at least four visible and reliable court keypoints.
- Speed estimates may fluctuate or become inaccurate with false tracks or poor homography.
- Results are cached in pickle files and should not be shared as portable security-sensitive artifacts.
- Reading every frame into memory may use substantial RAM for long videos.

## Contributing

Contributions are welcome. Useful improvements include:

- Adding `requirements.txt` or a `pyproject.toml` for reproducible setup.
- Replacing hardcoded settings with environment variables or a configuration file.
- Processing the same input consistently from the CLI argument.
- Adding unit tests for geometry, caches, and event detection.
- Supporting multiple video formats and configurable FPS.
- Improving cache invalidation and team-clustering methods.
- Adding a model-training setup script and sample dataset instructions.

## License

Add your preferred license file and update this section before publishing the repository. If no license is added, the code should be considered unlicensed and all rights reserved by default.

## Beginner Tip

Start with `main.py` and follow the pipeline stages in order. The system is modular by design:

- Tracking is in `trackers/`.
- Court analysis is in `tactical_view_converter/`.
- Events are in `ball_aquisition/` and `pass_and_interception_detector/`.
- Visual output is in `drawers/`.

This separation makes it easy to change one stage without rewriting the entire project.