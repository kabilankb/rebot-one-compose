"""Dataset recording and browsing for the reBot dashboard.

Recording runs in its own thread at the dataset fps. Each tick it takes the latest leader action and
follower observation from the control thread, plus the newest frame of each chosen camera, and adds
one frame to a LeRobot v3 dataset, in the same layout `lerobot-record` writes:
  action              = leader action (what was commanded), names "<joint>.pos"
  observation.state   = follower joint positions,           names "<joint>.pos"
  observation.images.<camera> = RGB frames, encoded to H.264 MP4 (plays in any browser)
so `lerobot-replay`, `lerobot-dataset-viz` and `lerobot-train` work on the result unchanged.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("recorder")

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
CAM_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
MIN_FREE_GB = 2.0


def lerobot_home() -> Path:
    from lerobot.utils.constants import HF_LEROBOT_HOME

    return Path(HF_LEROBOT_HOME)


def disk_free_gb() -> float:
    home = lerobot_home()
    home.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(home).free / 1e9


def dataset_root(repo_id: str) -> Path:
    if not NAME_RE.match(repo_id or "") or ".." in repo_id:
        raise ValueError("dataset name must look like <user>/<name> (letters, digits, _ . -)")
    return lerobot_home() / repo_id


class Recorder:
    """idle -> recording <-> resetting -> (saving) -> ... -> finalizing -> idle;  any error -> error."""

    def __init__(self, arm, get_camera):
        self.arm, self.get_camera = arm, get_camera
        self.state = "idle"
        self.message = ""
        self.error: str | None = None
        self.cfg: dict = {}
        self.ds = None
        self.features: dict = {}
        self.shapes: dict = {}
        self.ep_index = 0
        self.ep_start = 0.0
        self.reset_end = 0.0
        self.frames = 0
        self.dropped = 0
        self.session_saved = 0
        self.fps_meas = 0.0
        self.last_saved: str = ""
        self._cmd: tuple | None = None
        self._lock = threading.Lock()
        threading.Thread(target=self._run, daemon=True, name="recorder").start()

    # ------------------------------------------------------------------ API (HTTP threads)
    @property
    def active(self) -> bool:
        return self.state not in ("idle", "error")

    def command(self, cmd: str, cfg: dict | None = None):
        from fastapi import HTTPException

        with self._lock:
            if cmd == "start":
                if self.active:
                    raise HTTPException(409, f"recorder is {self.state}")
                if self.arm.state != "teleop":
                    raise HTTPException(409, "start teleop first: recording follows the leader arm")
                c = dict(cfg or {})
                try:
                    dataset_root(c.get("repo_id", ""))
                except ValueError as e:
                    raise HTTPException(400, str(e)) from e
                if not (c.get("task") or "").strip():
                    raise HTTPException(400, "describe the task (it is stored with every frame)")
                for k, lo, hi in (("num_episodes", 1, 1000), ("episode_s", 1.0, 3600), ("reset_s", 0.0, 600),
                                  ("fps", 5, 60)):
                    try:
                        c[k] = type(lo)(float(c.get(k)))
                    except (TypeError, ValueError):
                        raise HTTPException(400, f"{k} must be a number") from None
                    if not lo <= c[k] <= hi:
                        raise HTTPException(400, f"{k} must be between {lo} and {hi}")
                c["cameras"] = [n for n in c.get("cameras") or []]
                for n in c["cameras"]:
                    if not CAM_RE.match(n):
                        raise HTTPException(400, f"camera name '{n}' must be letters, digits and _ "
                                                 "(rename it in Camera settings)")
                free = disk_free_gb()
                if free < MIN_FREE_GB:
                    raise HTTPException(507, f"only {free:.1f} GB free on disk: free some space first")
                self.cfg = c
                self.state, self.error, self.message = "starting", None, "opening dataset…"
            elif cmd in ("save", "rerecord", "next", "stop"):
                if not self.active:
                    raise HTTPException(409, "not recording")
            else:
                raise HTTPException(404)
            self._cmd = (cmd,)

    def info(self) -> dict:
        c = self.cfg
        now = time.time()
        return {
            "state": self.state, "message": self.message, "error": self.error,
            "repo_id": c.get("repo_id"), "task": c.get("task"), "cameras": c.get("cameras", []),
            "num_episodes": c.get("num_episodes"), "episode_s": c.get("episode_s"), "reset_s": c.get("reset_s"),
            "episode_index": self.ep_index, "session_saved": self.session_saved,
            "elapsed": round(now - self.ep_start, 1) if self.state == "recording" else 0,
            "reset_left": round(max(0.0, self.reset_end - now), 1) if self.state == "resetting" else 0,
            "frames": self.frames, "dropped": self.dropped, "fps": round(self.fps_meas, 1),
            "last_saved": self.last_saved,
        }

    # ------------------------------------------------------------------ recorder thread
    def _run(self):
        t_win, n_win = time.time(), 0
        while True:
            cmd, self._cmd = self._cmd, None
            try:
                if cmd:
                    self._handle(cmd[0])
                if self.state == "recording":
                    t0 = time.perf_counter()
                    if self._capture():
                        n_win += 1
                    if time.time() - t_win >= 1.0:
                        self.fps_meas, t_win, n_win = n_win / (time.time() - t_win), time.time(), 0
                    if time.time() - self.ep_start >= self.cfg["episode_s"]:
                        self._save_episode()
                    period = 1.0 / self.cfg["fps"]
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                    continue
                if self.state == "resetting" and time.time() >= self.reset_end:
                    self._begin_episode()
            except BaseException as e:  # noqa: BLE001
                log.exception("recorder error")
                self._abort(f"{type(e).__name__}: {e}")
            time.sleep(0.05)

    def _handle(self, cmd: str):
        if cmd == "start":
            self._open()
            self._begin_episode()
        elif cmd == "save" and self.state == "recording":
            self._save_episode()
        elif cmd == "rerecord":
            if self.state == "recording":
                self.ds.clear_episode_buffer()
            self._begin_reset("episode discarded; reset the scene, it will be recorded again")
        elif cmd == "next" and self.state == "resetting":
            self._begin_episode()
        elif cmd == "stop":
            if self.state == "recording" and self.frames > 0:
                self._save_episode(finish_after=True)
            else:
                if self.state == "recording":
                    self.ds.clear_episode_buffer()
                self._finish()

    def _open(self):
        from lerobot.configs.video import RGBEncoderConfig
        from lerobot.datasets import LeRobotDataset
        from lerobot.utils.feature_utils import hw_to_dataset_features

        c, arm = self.cfg, self.arm
        if arm.follower is None or not arm.raw_obs:
            raise RuntimeError("follower is not connected")
        self.shapes = {}
        for name in c["cameras"]:
            img = self._frame(name)
            if img is None:
                raise RuntimeError(f"camera '{name}' has no picture")
            self.shapes[name] = img.shape
        obs_hw = {k: float for k in arm.follower.observation_features if k.endswith(".pos")}
        obs_hw.update(self.shapes)
        act_hw = {k: float for k in arm.follower.action_features}
        feats = {**hw_to_dataset_features(act_hw, "action", True), **hw_to_dataset_features(obs_hw, "observation", True)}
        enc = RGBEncoderConfig(vcodec="h264", preset="veryfast")
        root = dataset_root(c["repo_id"])
        common = dict(rgb_encoder=enc, streaming_encoding=True, encoder_threads=2)
        if (root / "meta" / "info.json").exists():
            ds = LeRobotDataset.resume(c["repo_id"], root=root, **common)
            mismatch = [k for k in feats if {x: ds.features.get(k, {}).get(x) for x in ("dtype", "names")}
                        != {x: feats[k].get(x) for x in ("dtype", "names")}
                        or tuple(ds.features.get(k, {}).get("shape") or ()) != tuple(feats[k]["shape"])]
            extra = [k for k in ds.features if k.startswith(("action", "observation")) and k not in feats]
            if mismatch or extra or int(ds.fps) != c["fps"]:
                try:
                    ds.finalize()
                except BaseException:  # noqa: BLE001
                    pass
                raise RuntimeError(f"{c['repo_id']} already exists with different cameras, joints or fps "
                                   f"({', '.join(mismatch + extra) or 'fps'}): choose a new dataset name")
            self.message = f"adding to {c['repo_id']} ({ds.num_episodes} episodes so far)"
        elif root.exists() and any(root.iterdir()):
            raise RuntimeError(f"{root} exists but is not a LeRobot dataset: choose a new name")
        else:
            ds = LeRobotDataset.create(c["repo_id"], c["fps"], feats, root=root, robot_type=arm.follower.name,
                                       use_videos=True, **common)
        self.ds, self.features, self.session_saved = ds, feats, 0
        self.dropped = 0

    def _frame(self, name: str):
        cam = self.get_camera(name)
        jpg = cam.jpeg if cam else None
        if not jpg:
            return None
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        return None if img is None else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def _capture(self) -> bool:
        from lerobot.utils.feature_utils import build_dataset_frame

        arm = self.arm
        obs, act = arm.raw_obs, arm.raw_action
        if not obs or not act or time.time() - arm.obs_time > 0.5:
            self.dropped += 1
            return False
        values = dict(obs)
        for name, shape in self.shapes.items():
            img = self._frame(name)
            if img is None:
                self.dropped += 1
                return False
            if img.shape != shape:
                raise RuntimeError(f"camera '{name}' changed size from {shape} to {img.shape} while recording")
            values[name] = img
        frame = {**build_dataset_frame(self.features, values, "observation"),
                 **build_dataset_frame(self.features, act, "action"), "task": self.cfg["task"]}
        self.ds.add_frame(frame)
        self.frames += 1
        return True

    def _begin_episode(self):
        self.ep_index = self.ds.num_episodes
        self.frames, self.ep_start = 0, time.time()
        self.state = "recording"
        self.message = f"recording episode {self.ep_index} ({self.session_saved + 1} of {self.cfg['num_episodes']})"

    def _begin_reset(self, msg: str):
        if self.cfg["reset_s"] <= 0:
            self._begin_episode()
            return
        self.state, self.reset_end, self.message = "resetting", time.time() + self.cfg["reset_s"], msg

    def _save_episode(self, finish_after: bool = False):
        if self.frames == 0:
            raise RuntimeError("no frames were recorded (is the follower connected and the camera live?)")
        self.state, self.message = "saving", f"saving episode {self.ep_index} ({self.frames} frames)…"
        self.ds.save_episode()
        self.session_saved += 1
        self.last_saved = f"episode {self.ep_index}: {self.frames} frames"
        if finish_after or self.session_saved >= self.cfg["num_episodes"]:
            self._finish()
        else:
            self._begin_reset(f"saved episode {self.ep_index}; reset the scene")

    def _finish(self):
        self.state, self.message = "finalizing", "finishing the dataset files…"
        n = self.session_saved
        try:
            if self.ds is not None:
                self.ds.finalize()
        finally:
            self.ds = None
        self.state = "idle"
        self.message = f"saved {n} episode(s) to {self.cfg.get('repo_id')}"

    def _abort(self, err: str):
        ds, self.ds = self.ds, None
        if ds is not None:
            try:
                ds.clear_episode_buffer()
            except BaseException:  # noqa: BLE001
                pass
            try:
                ds.finalize()
            except BaseException:  # noqa: BLE001
                log.exception("finalize after error")
        self.state, self.error, self.message = "error", err, f"stopped; {self.session_saved} episode(s) kept"


# ====================================================================== browsing
def list_datasets(skip: str | None = None) -> list[dict]:
    home = lerobot_home()
    out = []
    for info_path in sorted(home.glob("*/*/meta/info.json")):
        root = info_path.parent.parent
        repo_id = f"{root.parent.name}/{root.name}"
        if root.parent.name in ("calibration", "hub"):
            continue
        try:
            info = json.loads(info_path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        feats = info.get("features", {})
        out.append({"repo_id": repo_id, "robot_type": info.get("robot_type"), "fps": info.get("fps"),
                    "episodes": info.get("total_episodes", 0), "frames": info.get("total_frames", 0),
                    "cameras": [k.removeprefix("observation.images.") for k, v in feats.items()
                                if v.get("dtype") in ("video", "image")],
                    "codec": next((v.get("info", {}).get("video.codec") for v in feats.values()
                                   if v.get("dtype") == "video"), None),
                    "recording": repo_id == skip, "mtime": info_path.stat().st_mtime})
    out.sort(key=lambda d: -d["mtime"])
    return out


def _episodes_table(root: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted((root / "meta" / "episodes").glob("*/*.parquet"))
    if not files:
        return None
    tables = [pq.read_table(f) for f in files]
    cols = [c for c in tables[0].column_names if not c.startswith("stats/")]
    return pa.concat_tables([t.select([c for c in cols if c in t.column_names]) for t in tables],
                            promote_options="default")


def list_episodes(repo_id: str) -> dict:
    root = dataset_root(repo_id)
    info = json.loads((root / "meta" / "info.json").read_text())
    t = _episodes_table(root)
    rows = []
    if t is not None:
        for r in t.select([c for c in ("episode_index", "length", "tasks") if c in t.column_names]).to_pylist():
            rows.append({"index": r["episode_index"], "length": r["length"],
                         "seconds": round(r["length"] / info["fps"], 1), "tasks": r.get("tasks") or []})
    return {"repo_id": repo_id, "fps": info["fps"], "robot_type": info.get("robot_type"), "episodes": rows}


def episode_data(repo_id: str, ep: int) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    root = dataset_root(repo_id)
    info = json.loads((root / "meta" / "info.json").read_text())
    t = _episodes_table(root)
    if t is None:
        raise FileNotFoundError("no episodes yet")
    rows = t.filter(pc.equal(t["episode_index"], ep)).to_pylist()
    if not rows:
        raise FileNotFoundError(f"episode {ep} not found")
    meta = rows[0]
    data_file = root / info["data_path"].format(chunk_index=meta["data/chunk_index"], file_index=meta["data/file_index"])
    dt = pq.read_table(data_file, filters=[("episode_index", "=", ep)])
    dt = dt.sort_by("frame_index")
    feats = info["features"]
    out = {"repo_id": repo_id, "episode": ep, "fps": info["fps"], "length": dt.num_rows,
           "tasks": meta.get("tasks") or [], "timestamps": [round(x, 4) for x in dt["timestamp"].to_pylist()],
           "series": {}, "videos": {}}
    for key in ("observation.state", "action"):
        if key in dt.column_names:
            vals = np.asarray(dt[key].to_pylist(), dtype=np.float32)
            out["series"][key] = {"names": feats[key].get("names"), "values": np.round(vals, 2).T.tolist()}
    for key, ft in feats.items():
        if ft.get("dtype") != "video" or f"videos/{key}/chunk_index" not in meta:
            continue
        rel = info["video_path"].format(video_key=key, chunk_index=meta[f"videos/{key}/chunk_index"],
                                        file_index=meta[f"videos/{key}/file_index"])
        out["videos"][key.removeprefix("observation.images.")] = {
            "url": f"/data/{repo_id}/{rel}", "from": meta[f"videos/{key}/from_timestamp"],
            "to": meta[f"videos/{key}/to_timestamp"], "codec": ft.get("info", {}).get("video.codec")}
    return out


def episode_actions(repo_id: str, ep: int, action_names: list[str]) -> tuple[list[dict], int]:
    """Actions of one episode as dicts (for replay), checked against the follower's action names."""
    d = episode_data(repo_id, ep)
    s = d["series"].get("action")
    if not s:
        raise ValueError("this dataset has no action column")
    names = s["names"] or []
    if sorted(names) != sorted(action_names):
        raise ValueError(f"dataset actions {names} don't match this follower's {action_names}")
    cols = s["values"]
    return [{n: float(cols[j][i]) for j, n in enumerate(names)} for i in range(d["length"])], int(d["fps"])
