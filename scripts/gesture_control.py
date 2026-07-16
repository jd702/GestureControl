#!/usr/bin/env python3
"""
Gesture-driven control using MMPose WholeBody + RTMDet.

- Runs on the laptop with GPU
- Pulls camera frames from Vision-60 ROS web server OR the Flask proxy
- Sends control commands to the Vision-60 Flask ROS2 API
"""

import argparse
import os
import json
import time
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

try:
    from mmdet.apis import init_detector, inference_detector
    from mmpose.apis import init_model as init_pose_model
    from mmpose.apis import inference_topdown, process_mmdet_results
    from mmpose.structures import merge_data_samples
except Exception as e:
    init_detector = None
    init_pose_model = None
    inference_topdown = None
    process_mmdet_results = None
    merge_data_samples = None
    _IMPORT_ERROR = e
else:
    _IMPORT_ERROR = None


COCO_WHOLEBODY_KPT = {
    "nose": 0,
    "left_eye": 1,
    "right_eye": 2,
    "left_ear": 3,
    "right_ear": 4,
    "left_shoulder": 5,
    "right_shoulder": 6,
    "left_elbow": 7,
    "right_elbow": 8,
    "left_wrist": 9,
    "right_wrist": 10,
    "left_hip": 11,
    "right_hip": 12,
    "left_knee": 13,
    "right_knee": 14,
    "left_ankle": 15,
    "right_ankle": 16,
}

WHOLEBODY_HAND_BASE = {
    "left": 91,
    "right": 112,
}

HAND_LANDMARKS = {
    "wrist": 0,
    "thumb_mcp": 1,
    "thumb_tip": 4,
    "index_mcp": 5,
    "index_tip": 8,
    "middle_mcp": 9,
    "middle_tip": 12,
    "ring_mcp": 13,
    "ring_tip": 16,
    "pinky_mcp": 17,
    "pinky_tip": 20,
}


from camera_topics import CAMERA_TOPICS


@dataclass
class GestureResult:
    name: str
    confidence: float


class GestureDetector:
    def __init__(self, min_kpt_score: float = 0.35):
        self.min_kpt_score = min_kpt_score

    def _kpt(self, kpts: np.ndarray, scores: np.ndarray, name: str) -> Optional[np.ndarray]:
        idx = COCO_WHOLEBODY_KPT.get(name)
        if idx is None:
            return None
        if scores[idx] < self.min_kpt_score:
            return None
        return kpts[idx]

    def _pair(self, kpts: np.ndarray, scores: np.ndarray, left: str, right: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        return self._kpt(kpts, scores, left), self._kpt(kpts, scores, right)

    def _hand_point(self, kpts: np.ndarray, scores: np.ndarray, hand: str, name: str) -> Optional[np.ndarray]:
        base = WHOLEBODY_HAND_BASE.get(hand)
        if base is None:
            return None
        idx = base + HAND_LANDMARKS[name]
        if idx >= len(scores) or scores[idx] < self.min_kpt_score:
            return None
        return kpts[idx]

    def _finger_extended(self, wrist: np.ndarray, mcp: np.ndarray, tip: np.ndarray) -> bool:
        # finger is extended if tip is notably farther from wrist than MCP
        d_tip = np.linalg.norm(tip - wrist)
        d_mcp = np.linalg.norm(mcp - wrist)
        return d_tip > (d_mcp * 1.25)

    def _finger_count(self, kpts: np.ndarray, scores: np.ndarray, hand: str) -> Optional[int]:
        wrist = self._hand_point(kpts, scores, hand, "wrist")
        if wrist is None:
            return None

        fingers = [
            ("thumb_mcp", "thumb_tip"),
            ("index_mcp", "index_tip"),
            ("middle_mcp", "middle_tip"),
            ("ring_mcp", "ring_tip"),
            ("pinky_mcp", "pinky_tip"),
        ]

        count = 0
        for mcp_name, tip_name in fingers:
            mcp = self._hand_point(kpts, scores, hand, mcp_name)
            tip = self._hand_point(kpts, scores, hand, tip_name)
            if mcp is None or tip is None:
                continue
            if self._finger_extended(wrist, mcp, tip):
                count += 1
        if count == 0:
            return 0
        return count

    def detect(self, kpts: np.ndarray, scores: np.ndarray) -> Optional[GestureResult]:
        # Required joints
        l_sh, r_sh = self._pair(kpts, scores, "left_shoulder", "right_shoulder")
        l_wr, r_wr = self._pair(kpts, scores, "left_wrist", "right_wrist")
        l_hp, r_hp = self._pair(kpts, scores, "left_hip", "right_hip")
        nose = self._kpt(kpts, scores, "nose")

        if l_sh is None or r_sh is None or l_wr is None or r_wr is None:
            return None

        shoulder_width = float(abs(r_sh[0] - l_sh[0]))
        if shoulder_width < 5.0:
            return None

        y_up = 0.40 * shoulder_width
        y_down = 0.30 * shoulder_width
        x_out = 0.60 * shoulder_width
        x_cross = 0.20 * shoulder_width

        l_sh_y = l_sh[1]
        r_sh_y = r_sh[1]
        l_wr_y = l_wr[1]
        r_wr_y = r_wr[1]

        l_wr_up = l_wr_y < (l_sh_y - y_up)
        r_wr_up = r_wr_y < (r_sh_y - y_up)
        l_wr_down = l_wr_y > (l_sh_y + y_down)
        r_wr_down = r_wr_y > (r_sh_y + y_down)

        l_wr_out = l_wr[0] < (l_sh[0] - x_out)
        r_wr_out = r_wr[0] > (r_sh[0] + x_out)

        l_wr_cross = l_wr[0] > (r_sh[0] + x_cross)
        r_wr_cross = r_wr[0] < (l_sh[0] - x_cross)

        both_up = l_wr_up and r_wr_up
        both_down = l_wr_down and r_wr_down

        # Gesture priority (arms first)
        if both_up and nose is not None:
            wrists_dist = abs(l_wr[0] - r_wr[0])
            head_band = 0.8 * shoulder_width
            if wrists_dist < (0.4 * shoulder_width) and abs(l_wr[0] - nose[0]) < head_band and abs(r_wr[0] - nose[0]) < head_band:
                return GestureResult("toggle_camera", 0.9)
            if wrists_dist > (0.8 * shoulder_width):
                return GestureResult("stop", 1.0)
        elif both_up:
            return GestureResult("stop", 1.0)

        if r_wr_up and not l_wr_up:
            return GestureResult("move_forward", 0.8)
        if l_wr_up and not r_wr_up:
            return GestureResult("move_backward", 0.8)

        if l_wr_out and not r_wr_out:
            return GestureResult("turn_left", 0.7)
        if r_wr_out and not l_wr_out:
            return GestureResult("turn_right", 0.7)

        if l_wr_cross and not r_wr_cross:
            return GestureResult("move_right", 0.7)
        if r_wr_cross and not l_wr_cross:
            return GestureResult("move_left", 0.7)

        if both_down and l_hp is not None and r_hp is not None:
            return GestureResult("sit", 0.6)

        # Finger-based fallback (right hand preferred)
        right_count = self._finger_count(kpts, scores, "right")
        left_count = self._finger_count(kpts, scores, "left")
        count = right_count if right_count is not None else left_count

        if count is not None:
            if count >= 5:
                return GestureResult("stop", 0.7)
            if count == 4:
                return GestureResult("turn_right", 0.6)
            if count == 3:
                return GestureResult("turn_left", 0.6)
            if count == 2:
                return GestureResult("move_forward", 0.6)
            if count == 1:
                return GestureResult("move_backward", 0.6)

        return None


class CommandClient:
    def __init__(self, base_url: str, timeout_s: float = 2.5, dry_run: bool = False):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.timeout_s = timeout_s
        self.dry_run = dry_run

    def _post(self, path: str, payload: Dict) -> bool:
        url = f"{self.base_url}{path}"
        if self.dry_run:
            print(f"[DRY RUN] POST {url} {payload}")
            return True
        try:
            resp = self.session.post(url, json=payload, timeout=self.timeout_s)
            if resp.status_code != 200:
                print(f"HTTP {resp.status_code}: {resp.text}")
                return False
            return True
        except requests.RequestException as e:
            print(f"HTTP error: {e}")
            return False

    def move(self, topic: str, duration: float = 0.6) -> bool:
        return self._post("/command", {"topic": topic, "command": {"duration": duration}})

    def stop(self) -> bool:
        return self._post("/command", {"topic": "/command/stop"})

    def set_action(self, action: str) -> bool:
        return self._post("/command", {"topic": "/command/setAction", "command": {"action": action}})


class CameraStream:
    def __init__(self, mode: str, ros_base: str, flask_base: str, camera_key: str):
        self.mode = mode
        self.ros_base = ros_base.rstrip("/")
        self.flask_base = flask_base.rstrip("/")
        self.camera_key = camera_key
        self.cap = None

    def _url(self) -> str:
        if self.mode == "proxy":
            return f"{self.flask_base}/proxy_camera_feed/{self.camera_key}"
        topic = CAMERA_TOPICS[self.camera_key]
        return f"{self.ros_base}/stream?topic={topic}"

    def open(self) -> None:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self._url())

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.cap is None:
            self.open()
        return self.cap.read()

    def cycle(self, keys: List[str], step: int = 1) -> str:
        idx = keys.index(self.camera_key)
        idx = (idx + step) % len(keys)
        self.camera_key = keys[idx]
        self.open()
        return self.camera_key


def _init_models(det_cfg: str, det_ckpt: str, pose_cfg: str, pose_ckpt: str, device: str):
    if _IMPORT_ERROR is not None:
        raise RuntimeError(
            "MMPose/MMDetection not available. Install with openmim first. "
            f"Original import error: {_IMPORT_ERROR}"
        )

    detector = init_detector(det_cfg, det_ckpt, device=device)
    pose_model = init_pose_model(pose_cfg, pose_ckpt, device=device)
    return detector, pose_model


def _run_inference(detector, pose_model, frame: np.ndarray):
    det_result = inference_detector(detector, frame)
    person_results = process_mmdet_results(det_result, cat_id=1)
    if len(person_results) == 0:
        return None

    pose_results = inference_topdown(
        pose_model,
        frame,
        person_results,
        bbox_format="xyxy",
        dataset=pose_model.cfg.dataset_type,
        return_vis=False,
    )

    if not pose_results:
        return None

    data_samples = merge_data_samples(pose_results)
    pred = data_samples.pred_instances
    if pred is None or pred.keypoints is None:
        return None

    # take the highest-score person
    kpts = pred.keypoints[0]
    scores = pred.keypoint_scores[0]
    return kpts, scores


def main() -> int:
    parser = argparse.ArgumentParser(description="Gesture control for Vision-60 via Flask API")
    parser.add_argument("--flask-url", default=os.getenv("GESTURE_FLASK_URL", "http://127.0.0.1:5002"), help="Flask ROS2 API base URL")
    parser.add_argument("--ros-camera-base", default=os.getenv("GESTURE_ROS_CAMERA", "http://127.0.0.1:8080"), help="ROS Web Server base URL")
    parser.add_argument("--camera-mode", choices=["ros", "proxy"], default="ros", help="Read camera from ROS web server or Flask proxy")
    parser.add_argument("--camera", default="front_left", help="Default camera key")
    parser.add_argument("--device", default="cuda:0", help="Model device (cuda:0 or cpu)")

    parser.add_argument("--det-config", default="demo/mmdetection_cfg/rtmdet_m_640-8xb32_coco-person.py")
    parser.add_argument("--det-checkpoint", default="https://download.openmmlab.com/mmpose/v1/projects/rtmpose/rtmdet_m_8xb32-100e_coco-obj365-person-235e8209.pth")
    parser.add_argument("--pose-config", default="configs/wholebody_2d_keypoint/topdown_heatmap/coco-wholebody/td-hm_hrnet-w48_dark-8xb32-210e_coco-wholebody-384x288.py")
    parser.add_argument("--pose-checkpoint", default="https://download.openmmlab.com/mmpose/top_down/hrnet/hrnet_w48_coco_wholebody_384x288_dark-f5726563_20200918.pth")

    parser.add_argument("--min-kpt-score", type=float, default=0.35)
    parser.add_argument("--gesture-stable-frames", type=int, default=4)
    parser.add_argument("--gesture-cooldown", type=float, default=1.0)
    parser.add_argument("--duration", type=float, default=0.6, help="Command duration for discrete moves")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--show", action="store_true", help="Show live window with camera feed")
    parser.add_argument("--control-file", default="/tmp/gesture_control_cmd.json", help="Control file for external commands")
    parser.add_argument("--status-file", default="/tmp/gesture_control_status.json", help="Status file for external readers")
    parser.add_argument("--status-interval", type=float, default=0.5, help="Seconds between status writes")

    args = parser.parse_args()

    if args.camera not in CAMERA_TOPICS:
        print(f"Unknown camera key: {args.camera}")
        print("Available:", ", ".join(CAMERA_TOPICS.keys()))
        return 2

    if not os.path.exists(args.det_config):
        print(f"Detector config not found: {args.det_config}")
        print("Point --det-config to a valid MMDetection config file.")
        return 2
    if not os.path.exists(args.pose_config):
        print(f"Pose config not found: {args.pose_config}")
        print("Point --pose-config to a valid MMPose config file.")
        return 2

    detector, pose_model = _init_models(
        args.det_config,
        args.det_checkpoint,
        args.pose_config,
        args.pose_checkpoint,
        args.device,
    )

    camera_keys = list(CAMERA_TOPICS.keys())
    cam = CameraStream(args.camera_mode, args.ros_camera_base, args.flask_url, args.camera)
    cam.open()

    cmd = CommandClient(args.flask_url, dry_run=args.dry_run)
    gestures = GestureDetector(min_kpt_score=args.min_kpt_score)

    last_gesture = None
    stable_count = 0
    last_sent = 0.0
    last_status = 0.0
    last_control_mtime = 0.0
    running = True

    print("Gesture control started.")
    print("Keyboard: [c]=next camera, [x]=stop, [q]=quit")

    while running:
        ok, frame = cam.read()
        if not ok or frame is None:
            print("Camera read failed, retrying...")
            time.sleep(0.25)
            cam.open()
            continue

        result = _run_inference(detector, pose_model, frame)
        gesture = None
        if result is not None:
            kpts, scores = result
            detected = gestures.detect(kpts, scores)
            if detected:
                gesture = detected.name

        if gesture == last_gesture:
            stable_count += 1
        else:
            stable_count = 1
            last_gesture = gesture

        now = time.time()
        # External control file
        try:
            if args.control_file and os.path.exists(args.control_file):
                mtime = os.path.getmtime(args.control_file)
                if mtime > last_control_mtime:
                    last_control_mtime = mtime
                    with open(args.control_file, "r", encoding="utf-8") as f:
                        cmd_in = json.load(f)
                    action = cmd_in.get("action")
                    if action == "shutdown":
                        running = False
                    elif action == "stop":
                        cmd.stop()
                    elif action == "next_camera":
                        new_key = cam.cycle(camera_keys, step=1)
                        print(f"Camera -> {new_key}")
                    elif action == "prev_camera":
                        new_key = cam.cycle(camera_keys, step=-1)
                        print(f"Camera -> {new_key}")
                    elif action == "set_camera":
                        cam_key = cmd_in.get("camera")
                        if cam_key in CAMERA_TOPICS:
                            cam.camera_key = cam_key
                            cam.open()
                            print(f"Camera -> {cam_key}")
        except Exception as e:
            print(f"Control file error: {e}")

        if gesture and stable_count >= args.gesture_stable_frames and (now - last_sent) >= args.gesture_cooldown:
            sent = False
            if gesture == "toggle_camera":
                new_key = cam.cycle(camera_keys, step=1)
                print(f"Camera -> {new_key}")
                sent = True
            elif gesture == "stop":
                sent = cmd.stop()
            elif gesture == "move_forward":
                sent = cmd.move("/command/move_forward", duration=args.duration)
            elif gesture == "move_backward":
                sent = cmd.move("/command/move_backward", duration=args.duration)
            elif gesture == "turn_left":
                sent = cmd.move("/command/turn_left", duration=args.duration)
            elif gesture == "turn_right":
                sent = cmd.move("/command/turn_right", duration=args.duration)
            elif gesture == "move_left":
                sent = cmd.move("/command/move_left", duration=args.duration)
            elif gesture == "move_right":
                sent = cmd.move("/command/move_right", duration=args.duration)
            elif gesture == "sit":
                sent = cmd.set_action("sit")

            if sent:
                last_sent = now

        if args.status_file and (now - last_status) >= args.status_interval:
            try:
                status = {
                    "running": running,
                    "camera": cam.camera_key,
                    "gesture": gesture,
                    "last_sent": last_sent,
                    "timestamp": now,
                }
                tmp_path = f"{args.status_file}.tmp"
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(status, f)
                os.replace(tmp_path, args.status_file)
                last_status = now
            except Exception as e:
                print(f"Status file error: {e}")

        if args.show:
            overlay = frame.copy()
            if gesture:
                cv2.putText(overlay, f"Gesture: {gesture}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("Gesture Control", overlay)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            if key == ord('c'):
                new_key = cam.cycle(camera_keys, step=1)
                print(f"Camera -> {new_key}")
            if key == ord('x'):
                cmd.stop()

    if cam.cap is not None:
        cam.cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
