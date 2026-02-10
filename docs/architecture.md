# Architecture

This project connects a perception stack (RTMDet + MMPose WholeBody) to ROS 2 Humble control via a Flask API bridge.
The ROS 2 bridge runs on the Vision-60 (your `move13.py` Flask + rclpy server).
Gesture inference runs on the new GPU laptop and calls the Flask endpoints.

## Diagram

The SVG diagram is the source of truth:

- `docs/architecture.svg`

Mermaid (readable in Markdown renderers that support it):

```mermaid
flowchart LR
  subgraph Laptop[GPU Laptop]
    A[ROS Web Stream or Flask Proxy] --> B[RTMDet Person Detector]
    B --> C[MMPose WholeBody 133 KP]
    C --> D[Gesture / Intent Logic]
  end

  subgraph Vision60[Vision-60]
    G[Flask ROS2 API Server] <--> E[ROS 2 Topics / Actions]
    E --> F[Robot]
  end

  D --> G
```

## Key Components

- RTMDet: strong person detector feeding top-down pose
- MMPose WholeBody: 133 keypoints for full-body, face, and hands
- Gesture/Intent Logic: maps keypoints to ROS 2 commands
- ROS 2 Bridge (Flask API): exposes REST endpoints and publishes/subscribes to ROS 2 topics
- GPU Laptop: runs `scripts/gesture_control.py` and calls the Flask endpoints on Vision-60

## ROS 2 Integration

- ROS 2 distro: Humble
- Topics for Vision 60 are documented here: `docs/ros2_topics.md`

The bridge should publish commands such as `/mcu/command/manual_twist` and `/move_base_simple/goal`,
and subscribe to telemetry such as `/gx5/imu/data`, `/gx5/nav/odom`, `/mcu/state/pointcloud`.
