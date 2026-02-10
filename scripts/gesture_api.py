#!/usr/bin/env python3
"""Local API to control gesture inference on the GPU laptop."""

import os
import json
import time
import signal
import subprocess
from typing import Optional

from flask import Flask, jsonify, request
from flask_cors import CORS

from camera_topics import CAMERA_TOPICS

APP_HOST = os.getenv("GESTURE_API_HOST", "0.0.0.0")
APP_PORT = int(os.getenv("GESTURE_API_PORT", "7001"))

PYTHON_BIN = os.getenv("GESTURE_PY", "python3")
SCRIPT_PATH = os.getenv("GESTURE_SCRIPT", os.path.join(os.path.dirname(__file__), "gesture_control.py"))

CONTROL_FILE = os.getenv("GESTURE_CONTROL_FILE", "/tmp/gesture_control_cmd.json")
STATUS_FILE = os.getenv("GESTURE_STATUS_FILE", "/tmp/gesture_control_status.json")
LOG_FILE = os.getenv("GESTURE_LOG_FILE", "/tmp/gesture_control.log")

DEFAULT_FLASK_URL = os.getenv("GESTURE_FLASK_URL", "http://192.168.168.105:5002")
DEFAULT_ROS_CAMERA = os.getenv("GESTURE_ROS_CAMERA", "http://192.168.168.105:8080")
DEFAULT_CAMERA = os.getenv("GESTURE_CAMERA", "front_left")
DEFAULT_CAMERA_MODE = os.getenv("GESTURE_CAMERA_MODE", "ros")
DEFAULT_DEVICE = os.getenv("GESTURE_DEVICE", "cuda:0")

app = Flask(__name__)
CORS(app)


class GestureProc:
    def __init__(self):
        self.proc: Optional[subprocess.Popen] = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, args: dict) -> dict:
        if self.running():
            return {"status": "already_running", "pid": self.proc.pid}

        cam = args.get("camera", DEFAULT_CAMERA)
        cam_mode = args.get("camera_mode", DEFAULT_CAMERA_MODE)
        flask_url = args.get("flask_url", DEFAULT_FLASK_URL)
        ros_camera = args.get("ros_camera_base", DEFAULT_ROS_CAMERA)
        device = args.get("device", DEFAULT_DEVICE)
        show = bool(args.get("show", False))
        dry_run = bool(args.get("dry_run", False))
        det_config = args.get("det_config")
        pose_config = args.get("pose_config")

        cmd = [
            PYTHON_BIN,
            SCRIPT_PATH,
            "--flask-url", flask_url,
            "--ros-camera-base", ros_camera,
            "--camera-mode", cam_mode,
            "--camera", cam,
            "--device", device,
            "--control-file", CONTROL_FILE,
            "--status-file", STATUS_FILE,
        ]

        if det_config:
            cmd += ["--det-config", det_config]
        if pose_config:
            cmd += ["--pose-config", pose_config]
        if dry_run:
            cmd += ["--dry-run"]
        if show:
            cmd += ["--show"]

        log_fp = open(LOG_FILE, "a", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(cmd, stdout=log_fp, stderr=log_fp, env=env)
        return {"status": "started", "pid": self.proc.pid}

    def stop(self) -> dict:
        if not self.running():
            return {"status": "not_running"}

        _write_control({"action": "shutdown"})
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        return {"status": "stopped"}


PROC = GestureProc()


def _write_control(payload: dict) -> None:
    tmp = CONTROL_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    os.replace(tmp, CONTROL_FILE)


def _read_status() -> dict:
    if not os.path.exists(STATUS_FILE):
        return {}
    try:
        with open(STATUS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/cameras")
def cameras():
    return jsonify({"default": DEFAULT_CAMERA, "cameras": list(CAMERA_TOPICS.keys())})


@app.route("/status")
def status():
    status = _read_status()
    status.update({
        "process_running": PROC.running(),
        "pid": PROC.proc.pid if PROC.proc else None,
        "log_file": LOG_FILE,
    })
    return jsonify(status)


@app.route("/start", methods=["POST"])
def start():
    args = request.get_json(force=True, silent=True) or {}
    return jsonify(PROC.start(args))


@app.route("/stop", methods=["POST"])
def stop():
    return jsonify(PROC.stop())


@app.route("/camera/next", methods=["POST"])
def camera_next():
    _write_control({"action": "next_camera"})
    return jsonify({"status": "ok"})


@app.route("/camera/prev", methods=["POST"])
def camera_prev():
    _write_control({"action": "prev_camera"})
    return jsonify({"status": "ok"})


@app.route("/camera/set", methods=["POST"])
def camera_set():
    data = request.get_json(force=True, silent=True) or {}
    cam = data.get("camera")
    if cam not in CAMERA_TOPICS:
        return jsonify({"status": "error", "message": "unknown camera"}), 400
    _write_control({"action": "set_camera", "camera": cam})
    return jsonify({"status": "ok", "camera": cam})


@app.route("/stop_motion", methods=["POST"])
def stop_motion():
    _write_control({"action": "stop"})
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(host=APP_HOST, port=APP_PORT)
