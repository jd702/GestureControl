# HSLA

HSLA stands for **High-Level System Architecture** in this repo.

This file summarizes the top-level system flow and references the architecture diagram.

## Summary

- Input: Camera/video stream (Vision-60 ROS web server or Flask proxy)
- Detection: RTMDet (person detection)
- Pose: MMPose WholeBody (133 keypoints)
- Interpretation: Gesture/intent logic
- Control: ROS 2 topics/actions via Flask API bridge (running on Vision-60)
- Output: Robot/simulator motion and telemetry

## ROS 2 Bridge

The bridge is a Flask + rclpy server running on Vision-60 (`move13.py`).
Gesture inference runs on the GPU laptop and calls the bridge endpoints.

## References

- Diagram: `docs/architecture.svg`
- Detail: `docs/architecture.md`
- Topics: `docs/ros2_topics.md`
