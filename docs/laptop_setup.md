# GPU Laptop Setup + Run

This guide covers running gesture control on the **new GPU laptop**, while Vision-60 hosts the Flask ROS2 API server.

## 0) Switching to a New Laptop (Quick Checklist)

1. Copy or clone this repo to the new laptop.
2. Confirm the Vision-60 IP address and update URLs if it changed.
3. Install GPU drivers + CUDA (per your distro).
4. Create the Python venv and install dependencies (steps below).
5. Start the local Gesture API (`scripts/gesture_api.py`).
6. Point Command Center UI at the new laptop API if needed.

If Vision-60 IP changes, update:
- `--flask-url` (default: `http://192.168.168.105:5002`)
- `--ros-camera-base` (default: `http://192.168.168.105:8080`)

## 1) Requirements

- Ubuntu 22.04 (recommended)
- ROS 2 Humble (for any local ROS tools; not required to run the gesture script)
- CUDA-enabled GPU + driver (for MMPose inference)
- Network access to Vision-60 at `192.168.168.105`

## 2) Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
```

## 3) Install OpenMMLab Dependencies

```bash
pip install -U openmim
mim install mmengine
mim install "mmcv>=2.0.1"
mim install "mmpose>=1.1.0"
mim install "mmdet>=3.1.0"
```

Then install the repo dependencies:

```bash
pip install -r requirements.txt
```

## 4) Run Gesture Control

Default camera is `front_left` (`/argus/ar0234_front_left/image_raw`).

```bash
python scripts/gesture_control.py \
  --flask-url http://192.168.168.105:5002 \
  --ros-camera-base http://192.168.168.105:8080 \
  --camera-mode ros \
  --camera front_left \
  --show
```

The script expects local config files for MMDetection and MMPose. If you installed the repos separately,
pass their config paths with `--det-config` and `--pose-config`.

## 4b) Run Local Gesture API (for Command Center UI)

```bash
python scripts/gesture_api.py
```

Default API URL: `http://localhost:7001`
Override with env vars:

- `GESTURE_API_PORT`
- `GESTURE_FLASK_URL`
- `GESTURE_ROS_CAMERA`
- `GESTURE_CAMERA`
- `GESTURE_DEVICE`

Keyboard controls:

- `c` = next camera
- `x` = stop
- `q` = quit

## 5) Gesture Mapping (Default)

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

If a gesture doesn’t fit your motion style, update the logic in `scripts/gesture_control.py`.

## 6) Vision-60 Flask API

The gesture script sends commands to the Vision-60 Flask ROS2 API server.
Ensure `move13.py` is running on Vision-60 and listening on port `5002`.

## 7) Camera Source Options

- **ROS web server** (default):
  - `http://192.168.168.105:8080/stream?topic=/argus/...`
- **Flask proxy** (optional):
  - `http://192.168.168.105:5002/proxy_camera_feed/<camera_key>`

Switch the source with `--camera-mode ros` or `--camera-mode proxy`.
