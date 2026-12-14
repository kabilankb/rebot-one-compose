"""Run a GR00T N1.7 policy server on the real follower.

The GR00T server (gr00t/eval/run_gr00t_server.py, started by the rebot-gr00t agent) speaks ZMQ
REQ/REP with msgpack-numpy. This module is the robot-side client from GR00T's real-world
deployment guide, wired into the dashboard's control loop:

  inference thread  latest follower state (motor frame) + camera frames + task -> get_action
                    -> chunk of absolute motor-frame targets -> leader frame (÷ joint_directions)
  control loop      Arm._run asks next_target() at its own rate; targets advance at the dataset fps

Safety, in order: a slow approach to the first predicted pose, a per-step change limit on every
joint, the follower's own joint limits and max_relative_target, a run-time limit, and PAUSE
(or any arm error) ends the run. dry_run predicts and plots chunks but never moves the arm.
"""

from __future__ import annotations

import threading
import time

import cv2
import numpy as np

LANG_KEY = "annotation.human.task_description"


class GrootClient:
    def __init__(self, host: str, port: int, timeout_ms: int = 15000):
        import zmq

        self.zmq, self.addr, self.timeout_ms = zmq, f"tcp://{host}:{port}", timeout_ms
        self.ctx = zmq.Context.instance()
        self.sock = None
        self._open()

    def _open(self):
        if self.sock is not None:
            self.sock.close(linger=0)
        z = self.zmq
        self.sock = self.ctx.socket(z.REQ)
        self.sock.setsockopt(z.LINGER, 0)
        self.sock.setsockopt(z.RCVTIMEO, self.timeout_ms)
        self.sock.setsockopt(z.SNDTIMEO, self.timeout_ms)
        self.sock.connect(self.addr)

    def call(self, endpoint: str, data: dict | None = None):
        import msgpack
        import msgpack_numpy as mnp

        req = {"endpoint": endpoint}
        if data is not None:
            req["data"] = data
        try:
            self.sock.send(msgpack.packb(req, default=mnp.encode))
            msg = self.sock.recv()
        except self.zmq.error.Again:
            self._open()  # REQ socket is stuck after a timeout
            raise TimeoutError(f"no reply from GR00T server at {self.addr}") from None
        resp = msgpack.unpackb(msg, object_hook=mnp.decode, raw=False)
        if isinstance(resp, dict) and "error" in resp:
            raise RuntimeError(f"GR00T server: {resp['error']}")
        return resp

    def close(self):
        if self.sock is not None:
            self.sock.close(linger=0)
            self.sock = None


class PolicyRunner:
    def __init__(self, arm, get_camera):
        self.arm, self.get_camera = arm, get_camera
        self.lock = threading.Lock()
        self.active = False
        self.cfg: dict = {}
        self.reset_stats()

    def reset_stats(self):
        self.phase, self.error, self.message = "idle", "", ""
        self.chunks, self.lat_ms, self.t_start = 0, [], None
        self.chunk: list[dict] = []  # leader-frame targets, one per policy step
        self.chunk_t0 = 0.0  # perf_counter time step 0 of self.chunk is due
        self.last_pred: dict | None = None  # for the UI: {"names", "values": [[...]*T], "state"}
        self.prev_target: dict | None = None
        self.approach: dict | None = None
        self.pending = False
        self.steps_done = 0

    # ------------------------------------------------------------------ control (HTTP thread)
    def start(self, cfg: dict):
        a = self.arm
        if a.follower is None or a.state != "connected":
            raise RuntimeError("connect the follower and pause teleop first")
        meta = cfg["meta"]
        names = meta["names"]
        act_feats = list(a.follower.action_features)
        if sorted(names) != sorted(act_feats):
            raise RuntimeError(f"checkpoint joints {names} don't match this follower's {act_feats}")
        missing = [m for m in meta["cameras"] if not cfg["camera_map"].get(m)]
        if missing:
            raise RuntimeError(f"map the policy cameras {missing} to dashboard cameras")
        client = GrootClient(cfg["host"], int(cfg["port"]), int(cfg.get("timeout_ms", 15000)))
        try:
            pong = client.call("ping")
        except Exception as e:  # noqa: BLE001
            client.close()
            raise RuntimeError(f"GR00T server not reachable: {e}") from None
        with self.lock:
            self.reset_stats()
            self.cfg = dict(cfg, names=names, dirs=np.array(meta["joint_directions"], np.float32),
                            n_arm=len(names) - 1, fps=float(cfg.get("fps") or meta.get("fps") or 30))
            self.client = client
            self.phase, self.t_start, self.active = "starting", time.time(), True
            self.message = f"connected to GR00T server ({pong.get('status', 'ok') if isinstance(pong, dict) else 'ok'})"
        try:
            client.call("reset", {"options": None})
        except Exception:  # noqa: BLE001  (ReplayPolicy/older servers)
            pass
        threading.Thread(target=self._infer_loop, daemon=True, name="policy").start()

    def stop(self, why: str = "stopped"):
        with self.lock:
            if self.active:
                self.active = False
                self.phase, self.message = "idle", why
                self.chunk, self.approach = [], None

    # ------------------------------------------------------------------ inference thread
    def _observation(self):
        a, c = self.arm, self.cfg
        obs = a.raw_obs
        if not obs or time.time() - a.obs_time > 0.5:
            raise RuntimeError("no fresh follower state")
        state = np.array([obs[n] for n in c["names"]], np.float32)  # motor frame, as in training
        video = {}
        for model_cam, dash_cam in c["camera_map"].items():
            cam = self.get_camera(dash_cam)
            jpg = cam.jpeg if cam else None
            img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR) if jpg else None
            if img is None:
                raise RuntimeError(f"camera '{dash_cam}' has no frame")
            h, w = c["meta"].get("image_hw", {}).get(model_cam, img.shape[:2])
            if img.shape[:2] != (h, w):
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            video[model_cam] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[None, None]
        n = c["n_arm"]
        return {"video": video,
                "state": {"arm": state[None, None, :n], "gripper": state[None, None, n:]},
                "language": {LANG_KEY: [[c["task"]]]}}, state

    def _infer_loop(self):
        while self.active:
            with self.lock:
                remaining = len(self.chunk) - self._index(time.perf_counter()) if self.chunk else 0
                lead = self._lead_steps()
                need = self.active and not self.pending and (not self.chunk or remaining <= lead)
                if need:
                    self.pending = True
            if not need:
                time.sleep(0.005)
                continue
            try:
                obs, state = self._observation()
                t_obs = time.perf_counter()
                resp = self.client.call("get_action", {"observation": obs, "options": None})
                act = resp[0] if isinstance(resp, (list, tuple)) else resp
                motor = np.concatenate([np.asarray(act["arm"], np.float32)[0],
                                        np.asarray(act["gripper"], np.float32)[0]], axis=-1)  # (T, D)
                lat = (time.perf_counter() - t_obs) * 1e3
                self._accept(motor, state, t_obs, lat)
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                self.stop(f"stopped: {self.error}")
            finally:
                self.pending = False
            if self.cfg.get("max_s") and time.time() - self.t_start > float(self.cfg["max_s"]):
                self.stop(f"stopped after {self.cfg['max_s']} s (time limit)")

    def _lead_steps(self) -> int:
        lat = (np.mean(self.lat_ms[-5:]) if self.lat_ms else 400.0) / 1e3
        return int(np.ceil(lat * self.cfg["fps"])) + 1

    def _accept(self, motor: np.ndarray, state: np.ndarray, t_obs: float, lat: float):
        c = self.cfg
        h = int(c.get("execution_horizon") or len(motor))
        leader = motor[:h] / c["dirs"]  # motor frame -> leader frame (what send_action expects)
        targets = [{n: float(v) for n, v in zip(c["names"], row)} for row in leader]
        with self.lock:
            if not self.active:
                return
            self.chunks += 1
            self.lat_ms = (self.lat_ms + [lat])[-50:]
            self.last_pred = {"names": c["names"], "values": (motor / c["dirs"]).round(2).tolist(),
                              "state": (state / c["dirs"]).round(2).tolist(), "h": h}
            dry = bool(c.get("dry_run"))
            if dry:
                self.phase, self.message = "dry run", f"chunk {self.chunks}: {lat:.0f} ms (arm not moving)"
                self.chunk, self.chunk_t0 = [], 0.0
            elif self.chunks == 1:
                # follower_pos is the measured pose in the leader frame, like the targets
                start = {f"{k}.pos": v for k, v in self.arm.follower_pos.items()}
                dist = max(abs(targets[0][k] - start.get(k, targets[0][k])) for k in targets[0])
                self.approach = {"start": start, "t0": time.perf_counter(),
                                 "dur": min(8.0, max(1.0, dist / float(c.get("approach_deg_s", 20))))}
                self.chunk, self.phase = targets, "approach"
                self.message = f"moving to the first predicted pose ({dist:.0f} deg away)"
            else:
                # async: the chunk was predicted from an observation taken at t_obs; skip the steps
                # that elapsed while the model ran so the arm stays on the newest plan
                self.chunk, self.chunk_t0 = targets, t_obs
                self.phase = "running"
                self.message = f"chunk {self.chunks}: {lat:.0f} ms, executing {h} steps at {c['fps']:.0f} Hz"
        if dry:  # pace dry runs like a real run (outside the lock)
            time.sleep(max(0.0, h / c["fps"] - lat / 1e3))

    def _index(self, now: float) -> int:
        return int((now - self.chunk_t0) * self.cfg["fps"])

    # ------------------------------------------------------------------ control loop (arm thread)
    def next_target(self) -> dict | None:
        """Called by Arm._run each tick while active. None = hold the last command."""
        with self.lock:
            if not self.active or not self.chunk:
                return None
            now = time.perf_counter()
            if self.approach:
                ap = self.approach
                a = min(1.0, (now - ap["t0"]) / ap["dur"])
                first = self.chunk[0]
                tgt = {k: ap["start"].get(k, first[k]) + (first[k] - ap["start"].get(k, first[k])) * a
                       for k in first}
                if a >= 1.0:  # arrived: run the chunk from step 0 now
                    self.approach, self.chunk_t0, self.phase = None, now, "running"
                self.prev_target = tgt
                return tgt
            i = self._index(now)
            if i >= len(self.chunk):
                return None  # waiting for the next chunk: hold
            tgt = self.chunk[max(0, i)]
            self.steps_done += 1
        return self._limit(tgt)

    def _limit(self, tgt: dict) -> dict:
        """Cap each joint's change per control tick (deg). Gripper uses its own cap."""
        prev = self.prev_target
        if prev:
            cap = float(self.cfg.get("max_step_deg", 4.0))
            gcap = float(self.cfg.get("max_gripper_step", 6.0))
            out = {}
            for k, v in tgt.items():
                p = prev.get(k, v)
                m = gcap if k.startswith("gripper") else cap
                out[k] = p + max(-m, min(m, v - p))
            tgt = out
        self.prev_target = tgt
        return tgt

    def info(self) -> dict:
        c = self.cfg
        return {"active": self.active, "phase": self.phase, "message": self.message, "error": self.error,
                "chunks": self.chunks, "latency_ms": round(float(np.mean(self.lat_ms[-10:])), 1) if self.lat_ms else None,
                "elapsed_s": round(time.time() - self.t_start, 1) if self.t_start and self.active else None,
                "dry_run": bool(c.get("dry_run")), "task": c.get("task"), "checkpoint": c.get("checkpoint"),
                "server": f"{c.get('host')}:{c.get('port')}" if c else None, "pred": self.last_pred}
