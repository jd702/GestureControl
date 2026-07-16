# High-Level System Architecture (HSLA)

```mermaid
flowchart LR
  Camera[Vision 60 camera or webcam] --> Frames[Frame acquisition]
  Frames --> Detector[RTMDet person detector]
  Detector --> Pose[MMPose WholeBody 133 keypoints]
  Pose --> Intent[Gesture recognition and stabilization]
  Intent --> Client[Allowlisted command client]
  Client --> Bridge[Flask + ROS2 robot bridge]
  Bridge --> ROS[Vision 60 ROS2 command topics]
  ROS --> Robot[Robot motion and actions]

  UI[Command Center Gesture page] --> API[Local Gesture API]
  API --> Process[Gesture process manager]
  Process --> Frames
  Process --> Status[Status and local logs]
  Status --> API
  API --> UI
```

## Components

### Frame acquisition

The inference process reads a selected ROS camera web stream, Flask camera proxy, or local webcam. Camera aliases are centralized in `scripts/camera_topics.py`.

### Perception

RTMDet locates people. MMPose WholeBody estimates 133 body, face, and hand keypoints for the selected person.

### Gesture interpretation

Rule-based interpretation maps body geometry and finger counts to an allowlisted set of intents. Stable-frame and cooldown requirements reduce accidental repeated commands.

### Command path

The command client converts intents into structured HTTP requests. The robot-side Flask + ROS2 bridge remains responsible for validation, authorization, safety checks, and ROS2 publication.

### Command Center integration

The local Gesture API starts/stops inference, switches cameras, exposes process status, and writes only local control/status files. Command Center polls that API and does not run GPU inference in the browser.

## Trust boundaries

- Robot and camera hosts are local configuration and must not be committed.
- The Gesture API should bind to loopback unless remote access is explicitly secured.
- Model output is probabilistic; it must not bypass backend validation or physical E-stop controls.
- Use dry-run mode before enabling movement in a new camera, model, or environment.

See [architecture.md](architecture.md) for the detailed data flow and [SECURITY.md](SECURITY.md) for deployment guidance.
