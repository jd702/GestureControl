# GestureControl_MMPOSE_YOLO

Whole-body pose (133 keypoints) with a strong RTMDet detector, plus a ROS 2 Humble bridge for gesture-driven control.

## What’s Included

- MMPose WholeBody (133 keypoints)
- RTMDet (person detector) via MMDetection
- ROS 2 Humble bridge expectations (Flask API server template)
- Architecture + HSLA docs
- Vision 60 ROS 2 topics list

## Architecture

- Diagram image: `docs/architecture.svg`
- Architecture notes: `docs/architecture.md`
- HSLA summary: `docs/HSLA.md`
- Security guidance: `docs/SECURITY.md`
- ROS 2 topics: `docs/ros2_topics.md`
- GPU laptop runbook: `docs/laptop_setup.md`

## Setup (Linux, venv)

1. Create and activate the virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Upgrade pip tooling.

```bash
python -m pip install --upgrade pip setuptools wheel
```

3. Install PyTorch, pick one mode.

CPU mode:

```bash
# Install CPU-only PyTorch using the official PyTorch selector
```

GPU mode (RTX 4090 / CUDA 12.x typical):

```bash
# Install CUDA-enabled PyTorch using the official PyTorch selector
```

4. Install OpenMMLab dependencies (official path).

```bash
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.1"
mim install "mmpose>=1.1.0"
mim install "mmdet>=3.1.0"
```

5. Install app and bridge dependencies.

```bash
pip install -r requirements.txt
```

## Run WholeBody + RTMDet Demo

The official top-down demo (RTMDet + WholeBody) is:

```bash
python demo/topdown_demo_with_mmdet.py \
  demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py \
  https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth \
  configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py \
  https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth \
  --input tests/data/coco/000000196141.jpg \
  --output-root vis_results/ --show
```

## ROS 2 Humble (Ubuntu 22.04)

Install ROS 2 Humble using the official Ubuntu deb packages. The recommended path is:

- Add Universe repository
- Add ROS 2 apt sources and keys
- Install `ros-humble-desktop`
- Source `/opt/ros/humble/setup.bash`
- Initialize `rosdep`

Refer to the official ROS 2 Humble documentation for exact commands and updates.

## ROS 2 Bridge (Required)

This repo expects a ROS 2 bridge that can publish/subscribe to topics and expose REST endpoints.
A reference template is your `lemove13.py` server (Flask + rclpy). It should:

- Publish control commands (`Twist`, `PoseStamped`, etc.)
- Subscribe to telemetry topics (`Imu`, `Odometry`, `Image`, etc.)
- Expose REST endpoints for external clients

## Gesture Control (GPU Laptop -> Vision-60)

The gesture script runs on the **new GPU laptop** and calls the Flask endpoints on the Vision-60.
Camera frames are pulled from the Vision-60 ROS web server or the Flask proxy.

Default camera: `front_left` (`/argus/ar0234_front_left/image_raw`)

### Run

```bash
python scripts/gesture_control.py \
  --flask-url http://ROBOT_HOST:5002 \
  --ros-camera-base http://ROBOT_HOST:8080 \
  --camera-mode ros \
  --camera front_left \
  --show
```

If you installed MMPose/MMDetection separately, provide the config paths:

```bash
python scripts/gesture_control.py \
  --det-config /path/to/mmdetection/config.py \
  --pose-config /path/to/mmpose/config.py
```

Keyboard controls:

- `c` = next camera
- `x` = stop
- `q` = quit

### Notes

- This script expects MMPose + MMDetection to be installed via OpenMMLab (see Setup).
- To avoid robot motion while testing, add `--dry-run`.

### Gesture Mapping (Default)

- Both hands up (wide apart): stop
- Both hands up (close together): toggle camera
- Right hand up: move forward
- Left hand up: move backward
- Left arm out: turn left
- Right arm out: turn right
- Right hand across body: move left
- Left hand across body: move right
- Both hands down: sit
- Finger count (right hand preferred, fallback to left):
  - 5 fingers: stop
  - 4 fingers: turn right
  - 3 fingers: turn left
  - 2 fingers: move forward
  - 1 finger: move backward

### Local Gesture API (for Command Center UI)

```bash
python scripts/gesture_api.py
```

Default API URL: `http://localhost:7001`

### Switching to a New Laptop

See `docs/laptop_setup.md` for the quick checklist and setup steps.
If the Vision-60 IP changes, update the URLs passed to the gesture script or set:

- `GESTURE_FLASK_URL`
- `GESTURE_ROS_CAMERA`

Use the real address only in your local environment. Do not commit deployment-specific network information.

## Safety and security

- Start with `--dry-run` and validate every gesture mapping before enabling robot motion.
- Keep the robot and gesture APIs on a trusted network with server-side access controls.
- Confirm an independent E-stop before testing.
- Never commit credentials, private addresses, model caches, recordings, or virtual environments.
- See `docs/SECURITY.md` for the public-repository checklist.

## Notes

- MMPose 1.x pairs with MMDetection 3.x and MMCV 2.x.
- COCO WholeBody uses 133 keypoints.
- ROS 2 Python packages (`rclpy`, `cv_bridge`, `sensor_msgs`, etc.) are installed via your ROS 2 distro, not pip.
