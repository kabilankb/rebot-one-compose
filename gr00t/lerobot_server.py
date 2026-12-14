#!/usr/bin/env python3
"""Serve a LeRobot-trained GR00T N1.7 checkpoint to the reBot dashboard from a GPU workstation.

Use this when the model was trained with LeRobot's `lerobot-train --policy.type=groot` on the dashboard's
recordings (action = leader frame, observation.state = follower motor degrees). The robot computer keeps the
cameras and the arm; this machine only runs the model.

It speaks the two interfaces the dashboard already uses for gr00t/agent.py:
  * ZMQ REP on SERVE_PORT (5555): Isaac-GR00T's policy protocol (msgpack, numpy arrays as msgpack-numpy dicts),
    endpoints ping / reset / get_action. Actions go back as absolute follower motor degrees.
  * HTTP on AGENT_PORT (8810): /api/info, /api/jobs, /api/checkpoints, /api/serve, /api/serve/start|stop.

Run it with the Python of the LeRobot checkout that trained the checkpoint (needs torch, lerobot, pyzmq, msgpack):
  RUNS_DIR=~/rebot-gr00t/lr-runs AGENT_NAME=rtx6000 python gr00t/lerobot_server.py
  python gr00t/lerobot_server.py --selftest rebot70/003000 --episode 65    # offline check against a recording
Checkpoints are found at RUNS_DIR/<run>/checkpoints/<step>/pretrained_model and listed as "<run>/<step>".
No authentication unless AGENT_TOKEN is set: use it on a trusted LAN only.
"""
import argparse
import collections
import json
import os
import shutil
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

NAME = os.environ.get("AGENT_NAME", socket.gethostname())
RUNS = Path(os.environ.get("RUNS_DIR", Path.home() / "rebot-gr00t" / "lr-runs")).expanduser()
AGENT_PORT = int(os.environ.get("AGENT_PORT", "8810"))
SERVE_PORT = int(os.environ.get("SERVE_PORT", "5555"))
TOKEN = os.environ.get("AGENT_TOKEN", "")
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
DIRS_DEFAULT = {"shoulder_pan": 1.0, "shoulder_lift": 1.0, "elbow_flex": -1.0, "wrist_flex": -1.0,
                "wrist_yaw": -1.0, "wrist_roll": 1.0, "gripper": 6.0}


# ----------------------------------------------------------------------------- msgpack-numpy wire format
def np_encode(obj):
    if isinstance(obj, np.ndarray):
        return {b"nd": True, b"type": obj.dtype.str, b"kind": b"", b"shape": obj.shape, b"data": obj.tobytes()}
    if isinstance(obj, (np.bool_, np.number)):
        return {b"nd": False, b"type": obj.dtype.str, b"data": obj.tobytes()}
    return obj


def np_decode(obj):
    if isinstance(obj, dict) and b"nd" in obj:
        if obj[b"nd"] is True:
            return np.ndarray(shape=obj[b"shape"], dtype=np.dtype(obj[b"type"]), buffer=obj[b"data"])
        return np.frombuffer(obj[b"data"], dtype=np.dtype(obj[b"type"]))[0]
    return obj


# ----------------------------------------------------------------------------- checkpoints
def ckpt_dir(cid: str) -> Path:
    run, step = cid.split("/", 1)
    if not all(p and p not in (".", "..") and "/" not in p for p in (run, step)):
        raise ValueError("bad checkpoint id")
    return RUNS / run / "checkpoints" / step / "pretrained_model"


def ckpt_meta(d: Path) -> dict:
    """What the dashboard needs to drive the arm with this checkpoint (same keys as the agent's rebot_meta.json)."""
    cfg = json.loads((d / "config.json").read_text())
    feats = cfg.get("input_features", {})
    cams = [k.removeprefix("observation.images.") for k in feats if k.startswith("observation.images.")]
    hw = {c: list(feats[f"observation.images.{c}"]["shape"][1:]) for c in cams}
    dataset, root, dirs = "", None, dict(DIRS_DEFAULT)
    tc = d / "train_config.json"
    if tc.exists():
        ds = json.loads(tc.read_text()).get("dataset", {})
        dataset, root = ds.get("repo_id", ""), ds.get("root")
    if root and (Path(root) / "meta" / "rebot_frame.json").exists():
        dirs.update(json.loads((Path(root) / "meta" / "rebot_frame.json").read_text()).get("joint_directions", {}))
    fps = 30
    if root and (Path(root) / "meta" / "info.json").exists():
        fps = json.loads((Path(root) / "meta" / "info.json").read_text()).get("fps", 30)
    return {"names": [f"{j}.pos" for j in JOINTS], "joint_directions": [float(dirs[j]) for j in JOINTS],
            "cameras": cams, "image_hw": hw, "fps": fps, "dataset": dataset, "dataset_root": root,
            "arm_action": "relative" if cfg.get("use_relative_actions") else "absolute",
            "action_horizon": int(cfg.get("n_action_steps") or cfg.get("chunk_size") or 16), "trainer": "lerobot"}


def local_checkpoints() -> list[dict]:
    out = []
    for cfg in sorted(RUNS.glob("*/checkpoints/*/pretrained_model/config.json")):
        d = cfg.parent
        if d.parent.is_symlink():  # "last"
            continue
        try:
            meta = ckpt_meta(d)
        except (OSError, ValueError, KeyError):
            meta = {}
        out.append({"id": f"{d.parents[2].name}/{d.parent.name}", "meta": meta,
                    "size_mb": round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6),
                    "pulled": d.stat().st_mtime})
    return out


# ----------------------------------------------------------------------------- the model
class Model:
    def __init__(self):
        self.lock = threading.Lock()
        self.policy = self.pre = self.post = None
        self.ckpt, self.meta, self.started, self.loading, self.ready = "", {}, None, False, False
        self.log = collections.deque(maxlen=200)
        self.calls, self.lat_ms = 0, collections.deque(maxlen=50)

    def say(self, msg: str):
        self.log.append(f"{time.strftime('%H:%M:%S')} {msg}")
        print(msg, flush=True)

    def load(self, cid: str):
        import torch
        from lerobot.policies import make_pre_post_processors
        from lerobot.policies.groot.modeling_groot import GrootPolicy

        d = ckpt_dir(cid)
        with self.lock:
            self.ready, self.loading, self.ckpt, self.started = False, True, cid, time.time()
            try:
                self.meta = ckpt_meta(d)
                self.say(f"loading {cid} from {d}")
                self.policy = None
                torch.cuda.empty_cache()
                policy = GrootPolicy.from_pretrained(d)
                policy.to("cuda").eval()
                self.pre, self.post = make_pre_post_processors(
                    policy.config, pretrained_path=str(d), preprocessor_overrides={"device_processor": {"device": "cuda"}})
                self.policy = policy
                if policy.config.use_relative_actions:
                    self.say("note: relative-action checkpoint; the postprocessor decodes chunks against the sent state")
                self.ready = True
                self.say(f"✓ Server ready in {time.time() - self.started:.0f} s: listening on 0.0.0.0:{SERVE_PORT}")
            except Exception as e:  # noqa: BLE001
                self.say(f"load failed: {type(e).__name__}: {e}")
                self.ckpt = ""
            finally:
                self.loading = False

    def unload(self):
        import torch

        with self.lock:
            self.policy = self.pre = self.post = None
            self.ready, self.ckpt, self.meta = False, "", {}
            torch.cuda.empty_cache()
            self.say("server stopped")

    def infer(self, obs: dict) -> dict:
        """Isaac-GR00T style observation (motor-frame state, uint8 RGB frames) -> absolute motor-degree chunk."""
        import torch

        with self.lock:
            if not self.ready:
                raise RuntimeError("no checkpoint loaded: start the server from the dashboard's Policy tab")
            t0 = time.perf_counter()
            st = obs["state"]
            state = np.concatenate([np.asarray(st["arm"], np.float32).reshape(-1), np.asarray(st["gripper"], np.float32).reshape(-1)])
            lang = next(iter(obs["language"].values()))
            while isinstance(lang, (list, tuple)):
                lang = lang[0]
            batch = {"observation.state": torch.from_numpy(state)[None], "task": [str(lang)]}
            for cam in self.meta["cameras"]:
                img = np.asarray(obs["video"][cam])
                img = img.reshape(img.shape[-3:])  # (H, W, 3) uint8 RGB
                batch[f"observation.images.{cam}"] = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255)[None]
            chunk = self.post(self.policy.predict_action_chunk(self.pre(batch)))
            leader = chunk.detach().float().cpu().numpy().reshape(-1, len(JOINTS))  # leader-frame degrees, as recorded
            motor = leader * np.asarray(self.meta["joint_directions"], np.float32)
            self.calls += 1
            self.lat_ms.append((time.perf_counter() - t0) * 1e3)
            return {"arm": motor[None, :, :6].astype(np.float32), "gripper": motor[None, :, 6:].astype(np.float32)}

    def status(self) -> dict:
        return {"running": self.ready or self.loading, "ready": self.ready, "checkpoint": self.ckpt, "mode": "model",
                "port": SERVE_PORT, "started": self.started, "meta": self.meta, "log": list(self.log)[-60:],
                "calls": self.calls, "latency_ms": round(float(np.mean(self.lat_ms)), 1) if self.lat_ms else None}


MODEL = Model()


def zmq_loop():
    import msgpack
    import zmq

    sock = zmq.Context.instance().socket(zmq.REP)
    sock.bind(f"tcp://0.0.0.0:{SERVE_PORT}")
    while True:
        raw = sock.recv()
        try:
            req = msgpack.unpackb(raw, object_hook=np_decode, raw=False)
            ep, data = req.get("endpoint"), req.get("data") or {}
            if ep == "ping":
                resp = {"status": "ok", "message": "Server is running"}
            elif ep == "reset":
                resp = {"status": "ok"}
            elif ep == "get_action":
                resp = [MODEL.infer(data["observation"]), {}]
            elif ep == "kill":
                resp = {"status": "ignored", "message": "stop it from the dashboard"}
            else:
                resp = {"error": f"unknown endpoint {ep!r}"}
        except Exception as e:  # noqa: BLE001
            resp = {"error": f"{type(e).__name__}: {e}"}
        sock.send(msgpack.packb(resp, default=np_encode))


# ----------------------------------------------------------------------------- HTTP (the dashboard's agent API)
def gpu_info() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    except Exception:  # noqa: BLE001
        return []
    num = lambda s: float(s) if s.replace(".", "", 1).replace("-", "", 1).isdigit() else None  # noqa: E731
    return [{"name": f[0], "mem_used_mb": num(f[1]), "mem_total_mb": num(f[2]), "util": num(f[3]), "temp_c": num(f[4]),
             "power_w": num(f[5])} for f in ([x.strip() for x in line.split(",")] for line in out.strip().splitlines()) if len(f) >= 6]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # quiet
        pass

    def _send(self, code: int, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/info":
            self._send(200, {"name": NAME, "host": socket.gethostname(), "gpus": gpu_info(), "home": str(RUNS),
                             "base_model": "LeRobot GR00T N1.7 checkpoints (serve only)", "gr00t_commit": "", "active_job": None,
                             "server": MODEL.status() | {"log": []}, "disk_free_gb": round(shutil.disk_usage(RUNS).free / 1e9, 1),
                             "time": time.time()})
        elif p == "/api/jobs":
            self._send(200, [])
        elif p == "/api/checkpoints":
            self._send(200, {"local": local_checkpoints(), "pulls": {}})
        elif p == "/api/serve":
            self._send(200, MODEL.status())
        else:
            self._send(404, {"detail": "not found"})

    def do_POST(self):
        if TOKEN and self.headers.get("x-agent-token", "") != TOKEN:
            return self._send(401, {"detail": "bad or missing token"})
        p = self.path.split("?")[0]
        n = int(self.headers.get("content-length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._send(400, {"detail": "bad JSON"})
        if p == "/api/serve/start":
            cid = body.get("checkpoint") or ""
            try:
                if not (ckpt_dir(cid) / "config.json").exists():
                    raise ValueError("no such checkpoint")
            except ValueError as e:
                return self._send(404, {"detail": f"{cid!r}: {e}"})
            if MODEL.loading:
                return self._send(409, {"detail": "a checkpoint is already loading"})
            MODEL.loading, MODEL.ckpt, MODEL.started = True, cid, time.time()  # visible before the imports finish
            threading.Thread(target=MODEL.load, args=(cid,), daemon=True).start()
            self._send(200, MODEL.status())
        elif p == "/api/serve/stop":
            MODEL.unload()
            self._send(200, MODEL.status())
        elif p == "/api/jobs":
            self._send(409, {"detail": f"{NAME} only serves LeRobot checkpoints; train with lerobot-train on this machine"})
        else:
            self._send(404, {"detail": "not found"})


def selftest(cid: str, episode: int):
    """Push recorded frames through the same path the robot uses and compare with the recorded actions."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    MODEL.load(cid)
    if not MODEL.ready:
        raise SystemExit("load failed")
    meta = MODEL.meta
    ds = LeRobotDataset(meta["dataset"], root=meta["dataset_root"], episodes=[episode])
    dirs = np.asarray(meta["joint_directions"], np.float32)
    gt = np.stack([np.asarray(ds.hf_dataset[i]["action"], np.float32) for i in range(len(ds))])
    err, base = [], []
    for s in range(1, len(ds) - 16, 16):
        it = ds[s]
        state = it["observation.state"].numpy()
        obs = {"video": {c: (it[f"observation.images.{c}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)[None, None] for c in meta["cameras"]},
               "state": {"arm": state[None, None, :6], "gripper": state[None, None, 6:]},
               "language": {"annotation.human.task_description": [[it["task"]]]}}
        act = MODEL.infer(obs)
        leader = np.concatenate([act["arm"][0], act["gripper"][0]], -1) / dirs
        err.append(np.abs(leader - gt[s:s + 16]))
        base.append(np.abs(gt[s - 1][None] - gt[s:s + 16]))
    print(f"episode {episode}: model MAE {np.mean(err):.2f} deg, hold-last {np.mean(base):.2f} deg, "
          f"latency {np.median(MODEL.lat_ms):.0f} ms over {MODEL.calls} chunks")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", metavar="RUN/STEP")
    ap.add_argument("--episode", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        selftest(a.selftest, a.episode)
    else:
        threading.Thread(target=zmq_loop, daemon=True, name="zmq").start()
        print(f"{NAME}: agent API on :{AGENT_PORT}, policy on :{SERVE_PORT}, checkpoints in {RUNS}", flush=True)
        ThreadingHTTPServer(("0.0.0.0", AGENT_PORT), Handler).serve_forever()
