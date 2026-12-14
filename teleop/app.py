"""reBot One Compose: teleoperation, data collection and dataset viewer for the Seeed reBot B601 arm.

  - cameras: every /dev/videoN is captured (MJPG) and served as MJPEG streams, or relayed from CAMERA_HUB
  - arm: reBot Arm 102 leader -> B601 follower loop, with leader-only (no follower) mode for checking
  - record: LeRobot v3 datasets from the live loop (teleop/recorder.py); replay an episode on the follower
  - data: browse datasets, play episode videos with joint plots
  - train: GR00T N1.7 fine-tuning on GPU machines running the rebot-gr00t agent (gr00t/agent.py)
  - policy: a GR00T policy server (on Thor or a trainer) drives the follower (teleop/policy.py)

Hardware calls all happen on one control thread; HTTP handlers only set flags and read snapshots.
"""

import glob
import io
import json
import logging
import os
import secrets
import tarfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import policy as pol
from . import recorder as rec

log = logging.getLogger("teleop")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

REPO = Path(os.environ.get("REPO_DIR", Path(__file__).resolve().parent.parent))
SETTINGS = REPO / "run" / "teleop.json"
TOKEN = os.environ.get("DASHBOARD_TOKEN", "")
STATIC = Path(__file__).parent / "static"
JPEG_QUALITY = 80

DEFAULTS = {
    "leader_port": "/dev/ttyUSB0",
    "leader_id": "rebot_arm_102_leader",
    "follower_port": "can0",
    "follower_id": "follower1",
    "follower_type": "rs",  # rs = B601-RS (RobStride), dm = B601-DM (Damiao)
    "can_adapter": "socketcan",  # can0 = PCAN-USB socketcan; "damiao" = Damiao USB-CAN serial (/dev/ttyACM*)
    "max_relative_target": 10.0,
    "fps": 50,
    "record": {"repo_id": "local/rebot_demo", "task": "", "num_episodes": 10, "episode_s": 30, "reset_s": 15,
               "fps": 30, "cameras": []},
    "cameras": {},  # path -> {"enabled": bool, "width": int, "height": int, "fps": int, "name": str}
    # GPU machines running gr00t/agent.py; "thor" (the robot computer) serves the policy
    "trainers": [{"name": n.strip(), "url": u.strip()} for n, u in
                 (x.split("=", 1) for x in os.environ.get("TRAINERS", "thor=http://127.0.0.1:8810").split(",")
                  if "=" in x)],
    "policy": {"agent": "thor", "task": "", "execution_horizon": 16, "max_s": 120, "max_step_deg": 4.0,
               "camera_map": {}},
}


def load_settings() -> dict:
    s = dict(DEFAULTS)
    try:
        s.update(json.loads(SETTINGS.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        pass
    return s


def save_settings(s: dict) -> None:
    SETTINGS.parent.mkdir(exist_ok=True)
    tmp = SETTINGS.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, indent=2))
    os.replace(tmp, SETTINGS)


settings = load_settings()


# ====================================================================== cameras
class Camera:
    def __init__(self, path: str, name: str, width: int, height: int, fps: int):
        self.path, self.name, self.req = path, name, (width, height, fps)
        self.jpeg: bytes | None = None
        self.seq = 0
        self.fps = 0.0
        self.size = (0, 0)
        self.error: str | None = None
        self.cond = threading.Condition()
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name=f"cam{path}")
        self.thread.start()

    def _open(self):
        # pip OpenCV's V4L2 backend only opens by index, not by /dev path
        cap = cv2.VideoCapture(int(self.path.removeprefix("/dev/video")), cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError("cannot open")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        w, h, f = self.req
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_FPS, f)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run(self):
        cap, t_win, n_win = None, time.time(), 0
        while not self._stop.is_set():
            try:
                if cap is None:
                    cap = self._open()
                    self.error = None
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("no frame (unplugged or busy?)")
                self.size = (frame.shape[1], frame.shape[0])
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                with self.cond:
                    self.jpeg, self.seq = buf.tobytes(), self.seq + 1
                    self.cond.notify_all()
                n_win += 1
                if time.time() - t_win >= 1.0:
                    self.fps, t_win, n_win = n_win / (time.time() - t_win), time.time(), 0
            except Exception as e:  # noqa: BLE001
                self.error, self.fps = str(e), 0.0
                if cap is not None:
                    cap.release()
                    cap = None
                self._stop.wait(2.0)
        if cap is not None:
            cap.release()

    def stop(self):
        self._stop.set()
        self.thread.join(3)

    def info(self):
        return {"path": self.path, "name": self.name, "fps": round(self.fps, 1), "size": self.size,
                "requested": self.req, "error": self.error, "live": self.jpeg is not None and not self.error}


class HubCamera(Camera):
    """A camera owned by an MJPEG hub (CAMERA_HUB): relay its stream without re-encoding."""

    def __init__(self, url: str, name: str, info: dict):
        self.url, self.hub_info = url, info
        super().__init__(f"hub:{name}", name, 0, 0, 0)

    def _run(self):
        import urllib.request

        t_win, n_win = time.time(), 0
        while not self._stop.is_set():
            try:
                with urllib.request.urlopen(self.url, timeout=5) as r:
                    self.error, buf = None, b""
                    while not self._stop.is_set():
                        chunk = r.read1(65536)
                        if not chunk:
                            raise RuntimeError("hub stream ended")
                        buf += chunk
                        while True:  # cut complete JPEGs (SOI..EOI) out of the multipart stream
                            a = buf.find(b"\xff\xd8")
                            b = buf.find(b"\xff\xd9", a + 2) if a >= 0 else -1
                            if b < 0:
                                buf = buf[a:] if a >= 0 else b""
                                break
                            jpg, buf = buf[a:b + 2], buf[b + 2:]
                            with self.cond:
                                self.jpeg, self.seq = jpg, self.seq + 1
                                self.cond.notify_all()
                            n_win += 1
                        if time.time() - t_win >= 1.0:
                            self.fps, t_win, n_win = n_win / (time.time() - t_win), time.time(), 0
            except Exception as e:  # noqa: BLE001
                self.error, self.fps = f"camera hub: {e}", 0.0
                self._stop.wait(2.0)

    def info(self):
        size = tuple(int(x) for x in str(self.hub_info.get("size", "0x0")).split("x")) if self.hub_info.get("size") else (0, 0)
        return {**super().info(), "size": size, "requested": ["hub", self.hub_info.get("node", "")],
                "source": "hub"}


CAMERA_HUB = os.environ.get("CAMERA_HUB", "").rstrip("/")  # optional MJPEG hub that owns the cameras


def hub_cameras() -> dict:
    """Cameras served by the CAMERA_HUB ({} if unset or not running)."""
    if not CAMERA_HUB:
        return {}
    import urllib.request

    try:
        with urllib.request.urlopen(CAMERA_HUB + "/", timeout=1.5) as r:
            return json.loads(r.read()).get("cams", {})
    except Exception:  # noqa: BLE001
        return {}


cameras: dict[str, Camera] = {}
cam_lock = threading.Lock()
_hub_last: dict = {}


def camera_devices() -> list[dict]:
    """Rows for the camera settings table: hub cameras first, then V4L2 devices the hub doesn't own."""
    hub_nodes = {c.get("node") for c in _hub_last.values()}
    rows = [{"path": f"hub:{n}", "hub": True, **settings["cameras"].get(f"hub:{n}", {})} for n in sorted(_hub_last)]
    rows += [{**d, "hub": False, **settings["cameras"].get(d["path"], {})} for d in video_devices() if d["path"] not in hub_nodes]
    return rows


def video_devices() -> list[dict]:
    """Capture-capable /dev/video* nodes (skips the metadata nodes UVC cameras also create)."""
    out = []
    for path in sorted(glob.glob("/dev/video*"), key=lambda p: int(p[10:]) if p[10:].isdigit() else 999):
        base = Path("/sys/class/video4linux") / Path(path).name
        label = (base / "name").read_text().strip() if (base / "name").exists() else ""
        idx = (base / "index").read_text().strip() if (base / "index").exists() else "0"
        if idx != "0":  # index>0 = secondary node of the same camera (metadata)
            continue
        out.append({"path": path, "label": label})
    return out


def apply_cameras():
    """Start/stop camera threads to match settings; new devices are enabled by default."""
    with cam_lock:
        global _hub_last
        hub = _hub_last = hub_cameras()
        hub_nodes = {c.get("node") for c in hub.values()}
        devs = {d["path"]: d for d in video_devices() if d["path"] not in hub_nodes}
        for name, info in hub.items():
            path = f"hub:{name}"
            cfg = settings["cameras"].setdefault(path, {"enabled": True, "name": name, "label": "via camera hub"})
            cam = cameras.get(path)
            if cam is not None and not cfg.get("enabled"):
                cam.stop()
                del cameras[path]
            elif cam is None and cfg.get("enabled"):
                cameras[path] = HubCamera(f"{CAMERA_HUB}/cam/{name}.mjpg", cfg.get("name") or name, info)
            elif cam is not None:
                cam.hub_info = info
        for path in [p for p in cameras if p.startswith("hub:") and p[4:] not in hub]:
            cameras.pop(path).stop()
        changed = False
        for i, (path, d) in enumerate(devs.items()):
            if path not in settings["cameras"]:
                settings["cameras"][path] = {"enabled": True, "width": 640, "height": 480, "fps": 30,
                                             "name": "top" if i == 0 else f"cam{i}", "label": d["label"]}
                changed = True
        if changed:
            save_settings(settings)
        for path, cam in list(cameras.items()):
            if path.startswith("hub:"):
                continue
            cfg = settings["cameras"].get(path, {})
            want = (cfg.get("width"), cfg.get("height"), cfg.get("fps"))
            if path not in devs or not cfg.get("enabled") or want != cam.req or cfg.get("name") != cam.name:
                cam.stop()
                del cameras[path]
        for path in devs:
            cfg = settings["cameras"][path]
            if cfg.get("enabled") and path not in cameras:
                cameras[path] = Camera(path, cfg["name"], int(cfg["width"]), int(cfg["height"]), int(cfg["fps"]))


def camera_watcher():
    seen = None
    while True:
        cur = (tuple(d["path"] for d in video_devices()), tuple(sorted(hub_cameras())))
        if cur != seen:
            seen = cur
            apply_cameras()
        time.sleep(2.0)


# ====================================================================== arm
class Arm:
    """States: disconnected -> connecting -> connected (follower holds / leader-only) <-> teleop."""

    def __init__(self):
        self.state = "disconnected"
        self.error: str | None = None
        self.message = ""
        self.leader = self.follower = None
        self.cfg: dict = {}
        self.engaged = False
        self.leader_pos: dict = {}
        self.follower_pos: dict = {}
        self.sent: dict = {}
        self.hz = 0.0
        self.loop_ms = 0.0
        self.errors = 0
        self.joint_limits: dict = {}
        self.leader_ranges: dict = {}
        self.directions: dict = {}
        self.raw_action: dict = {}  # leader action as sent to send_action ("<joint>.pos", leader frame)
        self.raw_obs: dict = {}  # follower observation as returned by get_observation (motor frame)
        self.obs_time = 0.0
        self.replay: dict | None = None  # {"actions", "fps", "phase", "t0", "start", "i", "label", "approach_s"}
        self.policy = None  # PolicyRunner, set once created
        self._cmd: str | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True, name="arm").start()

    def command(self, cmd: str, cfg: dict | None = None):
        with self._lock:
            if cmd == "connect":
                if self.state not in ("disconnected", "error"):
                    raise HTTPException(409, f"already {self.state}")
                self.cfg = dict(cfg or {})
                self.state, self.error, self.message = "connecting", None, "connecting…"
            elif cmd == "engage":
                if self.follower is None:
                    raise HTTPException(409, "no follower connected")
                if self.replay or self._policy_on():
                    raise HTTPException(409, "a replay or policy is running: pause it first")
                self.engaged = True
            elif cmd == "pause":
                self.engaged = False
                self.replay = None
                if self.policy:
                    self.policy.stop("paused")
            elif cmd == "disconnect":
                self.engaged = False
                self.replay = None
                if self.policy:
                    self.policy.stop("disconnected")
            elif cmd == "replay":
                if self.follower is None or self.state not in ("connected",) or self._policy_on():
                    raise HTTPException(409, "connect the follower and pause teleop before replaying")
                actions = (cfg or {}).get("actions") or []
                start = {f"{j}.pos": v for j, v in self.follower_pos.items()}
                if not actions or any(k not in start for k in actions[0]):
                    raise HTTPException(409, "no follower position yet")
                # move to the episode's first pose at most ~25 deg/s, then play at the dataset fps
                dist = max(abs(actions[0][k] - start[k]) for k in actions[0])
                self.replay = {"actions": actions, "fps": int(cfg["fps"]), "phase": "approach",
                               "t0": time.perf_counter(), "start": start, "i": 0, "label": cfg.get("label", ""),
                               "approach_s": min(8.0, max(1.0, dist / 25.0))}
                return
            self._cmd = cmd

    def _policy_on(self) -> bool:
        return bool(self.policy and self.policy.active)

    # --- runs on the control thread only
    def _connect(self):
        # Seeed plugins (same as `lerobot-teleoperate --robot.type=seeed_b601_rs_follower
        # --teleop.type=rebot_arm_102_leader`)
        from lerobot_robot_seeed_b601 import (SeeedB601DMFollower, SeeedB601DMFollowerConfig,
                                              SeeedB601RSFollower, SeeedB601RSFollowerConfig)
        from lerobot_teleoperator_rebot_arm_102 import RebotArm102Leader, RebotArm102LeaderConfig

        c = self.cfg
        lcfg = RebotArm102LeaderConfig(port=c["leader_port"], id=c["leader_id"])
        leader = RebotArm102Leader(lcfg)
        if not leader.is_calibrated:
            raise RuntimeError(f"leader '{c['leader_id']}' has no calibration file: run lerobot-calibrate first")
        leader.connect(calibrate=False)
        self.leader = leader
        self.leader_ranges = {k: tuple(v) for k, v in lcfg.joint_ranges.items()}
        if c.get("can_adapter") and c.get("follower_port"):  # adapter "" = leader only
            Cfg, Cls = ((SeeedB601RSFollowerConfig, SeeedB601RSFollower) if c.get("follower_type", "rs") == "rs"
                        else (SeeedB601DMFollowerConfig, SeeedB601DMFollower))
            mrt = float(c.get("max_relative_target") or 0) or None
            fcfg = Cfg(port=c["follower_port"], id=c["follower_id"], can_adapter=c["can_adapter"],
                       max_relative_target=mrt)
            follower = Cls(fcfg)
            if not follower.is_calibrated:
                raise RuntimeError(f"follower '{c['follower_id']}' ({Cls.__name__}) has no calibration file: "
                                   "run lerobot-calibrate first")
            self.message = "connecting follower: enabling torque, checking gripper zero…"
            try:
                # calibrate=True as lerobot-teleoperate does: with a calibration file present it only
                # runs the gripper zero check (gripper closes gently).
                follower.connect()
            except BaseException:
                try:
                    if follower.is_connected:
                        follower._skip_safe_zero_on_disconnect = True
                        follower.disconnect()
                except BaseException:  # noqa: BLE001
                    pass
                raise
            self.follower = follower
            self.directions = dict(fcfg.joint_directions)

    def _disconnect(self):
        for dev in (self.follower, self.leader):
            if dev is not None:
                try:
                    dev.disconnect()  # the Seeed follower runs safe_zero() first (moves to zero)
                except BaseException as e:  # noqa: BLE001
                    log.warning("disconnect: %r", e)
        self.leader = self.follower = None
        self.engaged = False
        self.replay = None
        self.leader_pos, self.follower_pos, self.sent = {}, {}, {}
        self.raw_action, self.raw_obs = {}, {}
        self.hz = 0.0

    def _run(self):
        t_win, n_win = time.time(), 0
        while True:
            cmd, self._cmd = self._cmd, None
            if cmd == "connect":
                try:
                    self._connect()
                    self.state = "connected"
                    self.message = "follower holding" if self.follower else "leader only (no follower)"
                    self.errors = 0
                except BaseException as e:  # noqa: BLE001  (plugin raises KeyboardInterrupt on overheat)
                    log.exception("connect failed")
                    self._disconnect()
                    self.state, self.error, self.message = "error", str(e), ""
            elif cmd == "disconnect":
                self.state, self.message = "disconnecting", "follower moving to safe zero, then torque off…"
                self._disconnect()
                self.state, self.message = "disconnected", ""

            if self.leader is None or self.state == "connecting":
                time.sleep(0.05)
                continue

            period = 1.0 / float(self.cfg.get("fps") or 50)
            t0 = time.perf_counter()
            try:
                action = self.leader.get_action()
                self.leader_pos = {k.removesuffix(".pos"): float(v) for k, v in action.items()}
                if self.follower is not None:
                    if self.engaged:
                        sent = self.follower.send_action(action)
                        self.sent = {k.removesuffix(".pos"): float(v) for k, v in sent.items()}
                        self.raw_action = dict(action)
                    elif self.replay:
                        target = self._replay_target()
                        if target is not None:
                            sent = self.follower.send_action(target)
                            self.sent = {k.removesuffix(".pos"): float(v) for k, v in sent.items()}
                    elif self._policy_on():
                        target = self.policy.next_target()
                        if target is not None:
                            sent = self.follower.send_action(target)
                            self.sent = {k.removesuffix(".pos"): float(v) for k, v in sent.items()}
                    obs = self.follower.get_observation()
                    self.raw_obs, self.obs_time = dict(obs), time.time()
                    # motor frame -> leader frame (send_action multiplies by joint_directions)
                    self.follower_pos = {}
                    for k, v in obs.items():
                        if k.endswith(".pos"):
                            j = k.removesuffix(".pos")
                            d = self.directions.get(j) or 1.0
                            self.follower_pos[j] = float(v) / d
                r = self.replay
                pon = self._policy_on()
                self.state = "teleop" if self.engaged else "replay" if r else "policy" if pon else "connected"
                self.message = ("follower following leader" if self.engaged else
                                f"policy: {self.policy.message}" if pon else
                                (f"replay {r['label']}: moving to the start pose" if r["phase"] == "approach" else
                                 f"replay {r['label']}: frame {r['i'] + 1}/{len(r['actions'])}") if r else
                                "follower holding" if self.follower else "leader only (no follower)")
                self.errors = max(0, self.errors - 1)
            except BaseException as e:  # noqa: BLE001  (overheat is raised as KeyboardInterrupt)
                if self.policy:
                    self.policy.stop(f"stopped: arm error {type(e).__name__}")
                if isinstance(e, KeyboardInterrupt):
                    self.engaged = False
                    self.replay = None
                    self.message = "paused: follower over-temperature protection"
                self.errors += 5
                self.error = f"{type(e).__name__}: {e}"
                log.warning("loop error: %s", self.error)
                if self.errors > 50:  # sustained failure: stop driving the arm
                    self.engaged = False
                    self.replay = None
                    self.message = "paused after repeated errors"
            self.loop_ms = (time.perf_counter() - t0) * 1e3
            n_win += 1
            if time.time() - t_win >= 1.0:
                self.hz, t_win, n_win = n_win / (time.time() - t_win), time.time(), 0
            time.sleep(max(0.0, period - (time.perf_counter() - t0)))

    def _replay_target(self) -> dict | None:
        r = self.replay
        now = time.perf_counter()
        if r["phase"] == "approach":
            a = min(1.0, (now - r["t0"]) / r["approach_s"])
            first = r["actions"][0]
            if a >= 1.0:
                r["phase"], r["t0"] = "play", now
            return {k: r["start"][k] + (first[k] - r["start"][k]) * a for k in first}
        i = int((now - r["t0"]) * r["fps"])
        if i >= len(r["actions"]):
            self.replay = None
            return None
        r["i"] = i
        return r["actions"][i]

    def info(self):
        r = self.replay
        return {"state": self.state, "engaged": self.engaged,
                "replay": {"label": r["label"], "phase": r["phase"], "frame": r["i"] + 1,
                           "frames": len(r["actions"])} if r else None, "message": self.message, "error": self.error,
                "has_follower": self.follower is not None, "config": self.cfg, "hz": round(self.hz, 1),
                "loop_ms": round(self.loop_ms, 1), "leader": self.leader_pos, "follower": self.follower_pos,
                "sent": self.sent, "limits": self.leader_ranges, "errors": self.errors,
                "directions": getattr(self, "directions", None) or None}  # leader frame -> motor degrees, once connected


arm = Arm()


def find_camera(name: str):
    """Camera by name; if two share a name, prefer the one that is delivering frames."""
    same = [c for c in list(cameras.values()) if c.name == name]
    live = [c for c in same if c.jpeg and not c.error and c.fps > 0]
    return (live or same or [None])[0]


recorder = rec.Recorder(arm, find_camera)
policy = pol.PolicyRunner(arm, find_camera)
arm.policy = policy

# ====================================================================== http
app = FastAPI(title="reBot teleop")
app.mount("/static", StaticFiles(directory=STATIC), name="static")  # robot3d.js + the 3D model


@app.on_event("startup")
def _startup():
    threading.Thread(target=camera_watcher, daemon=True, name="camwatch").start()


def check_token(request: Request):
    if TOKEN and not secrets.compare_digest(request.headers.get("x-token", ""), TOKEN):
        raise HTTPException(401, "bad or missing token")


def serial_ports() -> list[dict]:
    by_id = {os.path.realpath(p): p for p in glob.glob("/dev/serial/by-id/*")}
    ports = sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
    return [{"path": p, "kind": "serial", "id": Path(by_id[p]).name if p in by_id else ""} for p in ports]


def can_interfaces() -> list[dict]:
    out = []
    for net in sorted(Path("/sys/class/net").iterdir()):
        try:
            if (net / "type").read_text().strip() != "280":  # ARPHRD_CAN
                continue
            oper = (net / "operstate").read_text().strip()
            flags = int((net / "flags").read_text(), 16)
        except OSError:
            continue
        out.append({"path": net.name, "kind": "can", "up": bool(flags & 1), "operstate": oper})
    return out


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/status")
def status():
    return {"arm": arm.info(), "recorder": recorder.info(), "policy": policy.info(), "disk_free_gb": round(rec.disk_free_gb(), 1),
            "ports": serial_ports(), "can": can_interfaces(),
            "cameras": [c.info() for c in sorted(cameras.values(), key=lambda c: c.path)],
            "devices": camera_devices(),
            "settings": {k: v for k, v in settings.items() if k not in ("cameras", "trainers")},
            "token_required": bool(TOKEN), "time": time.time()}


@app.post("/api/arm/{cmd}")
async def arm_cmd(cmd: str, request: Request):
    check_token(request)
    if cmd not in ("connect", "engage", "pause", "disconnect"):
        raise HTTPException(404)
    if cmd == "disconnect" and recorder.active:
        raise HTTPException(409, "recording is running: stop it first")
    cfg = None
    if cmd == "connect":
        body = await request.json()
        cfg = {k: body.get(k, settings[k]) for k in
               ("leader_port", "leader_id", "follower_port", "follower_id", "follower_type", "can_adapter",
                "max_relative_target", "fps")}
        settings.update(cfg)
        save_settings(settings)
    arm.command(cmd, cfg)
    return {"ok": True}


@app.post("/api/cameras")
async def set_cameras(request: Request):
    check_token(request)
    body = await request.json()
    for path, cfg in body.items():
        if path in settings["cameras"]:
            cur = settings["cameras"][path]
            for k in ("enabled", "width", "height", "fps", "name"):
                if k in cfg:
                    cur[k] = cfg[k]
    save_settings(settings)
    apply_cameras()
    return {"ok": True}


def _cam(name: str) -> Camera:
    for c in cameras.values():
        if c.name == name:
            return c
    raise HTTPException(404, "no such camera")


@app.get("/stream/{name}.mjpg")
def stream(name: str):
    cam = _cam(name)

    def gen():
        seq = -1
        while True:
            with cam.cond:
                cam.cond.wait_for(lambda: cam.seq != seq or cam._stop.is_set(), timeout=2.0)
                if cam._stop.is_set():
                    return
                frame, seq = cam.jpeg, cam.seq
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n"

    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-store"})


@app.get("/snapshot/{name}.jpg")
def snapshot(name: str):
    cam = _cam(name)
    if not cam.jpeg:
        raise HTTPException(503, cam.error or "no frame yet")
    return Response(cam.jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/api/record/{cmd}")
async def record_cmd(cmd: str, request: Request):
    check_token(request)
    cfg = None
    if cmd == "start":
        body = await request.json()
        cfg = {k: body.get(k, settings["record"].get(k)) for k in
               ("repo_id", "task", "num_episodes", "episode_s", "reset_s", "fps", "cameras")}
        recorder.command("start", cfg)
        settings["record"] = {**settings["record"], **recorder.cfg}
        save_settings(settings)
    else:
        recorder.command(cmd)
    return {"ok": True}


def _repo(owner: str, name: str) -> str:
    repo_id = f"{owner}/{name}"
    try:
        rec.dataset_root(repo_id)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    return repo_id


@app.get("/api/datasets")
def datasets():
    return {"datasets": rec.list_datasets(skip=recorder.cfg.get("repo_id") if recorder.active else None),
            "home": str(rec.lerobot_home())}


@app.get("/api/datasets/{owner}/{name}")
def dataset_episodes(owner: str, name: str):
    try:
        return rec.list_episodes(_repo(owner, name))
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e


@app.get("/api/datasets/{owner}/{name}/episode/{ep}")
def dataset_episode(owner: str, name: str, ep: int):
    try:
        return rec.episode_data(_repo(owner, name), ep)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e


@app.post("/api/datasets/{owner}/{name}/episode/{ep}/replay")
def dataset_replay(owner: str, name: str, ep: int, request: Request):
    check_token(request)
    repo_id = _repo(owner, name)
    if recorder.active:
        raise HTTPException(409, "recording is running")
    if arm.follower is None:
        raise HTTPException(409, "connect the follower first")
    try:
        actions, fps = rec.episode_actions(repo_id, ep, list(arm.follower.action_features))
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e)) from e
    arm.command("replay", {"actions": actions, "fps": fps, "label": f"{repo_id} #{ep}"})
    return {"ok": True, "frames": len(actions), "fps": fps}


@app.get("/data/{owner}/{name}/{path:path}")
def dataset_file(owner: str, name: str, path: str):
    root = rec.dataset_root(_repo(owner, name)).resolve()
    f = (root / path).resolve()
    if not str(f).startswith(str(root / "videos") + "/") or f.suffix != ".mp4" or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f, media_type="video/mp4")


# ====================================================================== GR00T: train + policy
def _follower_directions() -> dict:
    """joint_directions of the configured follower (leader frame -> motor degrees)."""
    if arm.directions:
        return dict(arm.directions)
    from lerobot_robot_seeed_b601 import SeeedB601DMFollowerConfig, SeeedB601RSFollowerConfig

    Cfg = SeeedB601RSFollowerConfig if settings.get("follower_type", "rs") == "rs" else SeeedB601DMFollowerConfig
    return dict(Cfg(port="x").joint_directions)


@app.get("/api/datasets/{owner}/{name}/export")
def dataset_export(owner: str, name: str, request: Request):
    """The whole v3 dataset as a tar stream, plus meta/rebot_frame.json, for a GR00T agent."""
    check_token(request)
    repo_id = _repo(owner, name)
    if recorder.active and recorder.cfg.get("repo_id") == repo_id:
        raise HTTPException(409, "this dataset is being recorded")
    root = rec.dataset_root(repo_id)
    if not (root / "meta" / "info.json").is_file():
        raise HTTPException(404, "no such dataset")
    files = [f for f in sorted(root.rglob("*")) if f.is_file() and ".cache" not in f.relative_to(root).parts]
    frame = json.dumps({"joint_directions": _follower_directions(), "follower_type": settings.get("follower_type"),
                        "note": "action = leader frame; motor degrees = action * joint_directions"}).encode()

    def gen(chunk=4 << 20):
        for f in files:
            ti = tarfile.TarInfo(str(f.relative_to(root)))
            st = f.stat()
            ti.size, ti.mtime, ti.mode = st.st_size, int(st.st_mtime), 0o644
            yield ti.tobuf(format=tarfile.PAX_FORMAT)
            with open(f, "rb") as fh:
                while b := fh.read(chunk):
                    yield b
            if st.st_size % 512:
                yield b"\0" * (512 - st.st_size % 512)
        ti = tarfile.TarInfo("meta/rebot_frame.json")
        ti.size, ti.mtime, ti.mode = len(frame), int(time.time()), 0o644
        yield ti.tobuf(format=tarfile.PAX_FORMAT) + frame + b"\0" * ((512 - len(frame) % 512) % 512)
        yield b"\0" * 1024

    return StreamingResponse(gen(), media_type="application/x-tar")


def _trainer(name: str) -> dict:
    t = next((t for t in settings["trainers"] if t["name"] == name), None)
    if not t:
        raise HTTPException(404, f"no trainer named {name}")
    return t


def _agent(t: dict, path: str, method: str = "GET", body: dict | None = None, timeout: float = 10.0):
    url = t["url"].rstrip("/") + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"content-type": "application/json", "x-agent-token": t.get("token", "")})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, ctype = r.read(), r.headers.get("content-type", "")
    except urllib.error.HTTPError as e:
        try:
            detail = json.loads(e.read()).get("detail")
        except Exception:  # noqa: BLE001
            detail = e.reason
        raise HTTPException(e.code, f"{t['name']}: {detail}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise HTTPException(502, f"{t['name']} ({t['url']}) unreachable: {getattr(e, 'reason', e)}") from None
    return (json.loads(raw) if "json" in ctype else raw), ctype


_pool = ThreadPoolExecutor(8)


@app.get("/api/trainers")
def trainers():
    def one(t):
        try:
            info, _ = _agent(t, "/api/info", timeout=3)
            return {"name": t["name"], "url": t["url"], "online": True, "info": info}
        except HTTPException as e:
            return {"name": t["name"], "url": t["url"], "online": False, "error": e.detail}

    return {"trainers": list(_pool.map(one, settings["trainers"]))}


@app.post("/api/trainers")
async def set_trainers(request: Request):
    check_token(request)
    body = await request.json()
    out = []
    for t in body.get("trainers", []):
        n, u = str(t.get("name", "")).strip(), str(t.get("url", "")).strip()
        if not n or not u.startswith(("http://", "https://")) or not n.replace("-", "").replace("_", "").isalnum():
            raise HTTPException(400, f"bad trainer entry {t}")
        out.append({"name": n, "url": u.rstrip("/"), **({"token": t["token"]} if t.get("token") else {})})
    settings["trainers"] = out
    save_settings(settings)
    return {"ok": True}


AGENT_PATHS = ("/api/info", "/api/jobs", "/api/checkpoints", "/api/serve", "/api/datasets/prepare")


@app.api_route("/api/trainers/{name}/agent/{path:path}", methods=["GET", "POST", "DELETE"])
async def trainer_proxy(name: str, path: str, request: Request):
    """Pass-through to a GR00T agent (the browser on the laptop only talks to the dashboard)."""
    t = _trainer(name)
    p = "/api/" + path
    if not p.startswith(AGENT_PATHS) or ".." in p:
        raise HTTPException(404)
    body = None
    if request.method != "GET":
        check_token(request)
        body = await request.json() if (await request.body()) else {}
        if p == "/api/jobs" and body.get("kind", "train") == "train":
            body.setdefault("source", _public_url(request))
            body.setdefault("source_token", TOKEN)
        if p == "/api/datasets/prepare":
            body.setdefault("source", _public_url(request))
            body.setdefault("source_token", TOKEN)
        if p == "/api/checkpoints/pull":  # resolve the source trainer's URL here
            src = _trainer(body.get("trainer", ""))
            body["url"], body["token"] = src["url"], src.get("token", "")
    res, ctype = _agent(t, p, request.method, body, timeout=30)
    if isinstance(res, bytes):
        return Response(res, media_type=ctype or "application/octet-stream")
    return res


def _public_url(request: Request) -> str:
    """How a trainer on the LAN reaches this dashboard."""
    if os.environ.get("DASHBOARD_URL"):
        return os.environ["DASHBOARD_URL"].rstrip("/")
    u = urlparse(str(request.base_url))
    if u.hostname in ("127.0.0.1", "localhost"):
        raise HTTPException(400, "open the dashboard by its LAN address (or set DASHBOARD_URL) so trainers can "
                                 "download the dataset")
    return f"{u.scheme}://{u.netloc}"


@app.post("/api/policy/start")
async def policy_start(request: Request):
    check_token(request)
    body = await request.json()
    if recorder.active:
        raise HTTPException(409, "recording is running")
    if arm.replay or arm.engaged:
        raise HTTPException(409, "pause teleop / replay first")
    t = _trainer(body.get("agent") or settings["policy"]["agent"])
    srv, _ = _agent(t, "/api/serve")
    if not srv.get("ready"):
        raise HTTPException(409, f"the GR00T server on {t['name']} is not ready: start it first")
    meta = srv.get("meta")
    if not meta or "names" not in meta:
        raise HTTPException(409, "no rebot_meta.json for the served checkpoint (train it with the rebot agent)")
    host = urlparse(t["url"]).hostname
    cfg = {k: body.get(k, settings["policy"].get(k)) for k in
           ("task", "execution_horizon", "max_s", "max_step_deg", "camera_map")}
    if not str(cfg["task"] or "").strip():
        raise HTTPException(400, "type the task instruction")
    cfg.update(host=host, port=srv["port"], meta=meta, dry_run=bool(body.get("dry_run")),
               checkpoint=srv["checkpoint"], fps=meta.get("fps"))
    try:
        policy.start(cfg)
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from None
    settings["policy"] = {**settings["policy"], **{k: cfg[k] for k in
                                                   ("task", "execution_horizon", "max_s", "max_step_deg",
                                                    "camera_map")}, "agent": t["name"]}
    save_settings(settings)
    return {"ok": True}


@app.post("/api/policy/stop")
def policy_stop(request: Request):
    check_token(request)
    policy.stop("stopped by user")
    return {"ok": True}


@app.get("/api/replays")
def replays():
    """Checkpoint-vs-recording files for the 3D replay (teleop/static/val/*.json, see static/checkpoint3d.html)."""
    out = []
    for f in sorted((STATIC / "val").glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True):
        try:
            out.append({"file": f"val/{f.name}", "label": json.loads(f.read_text()).get("label") or f.stem})
        except (OSError, ValueError):
            continue
    return {"replays": out}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})
