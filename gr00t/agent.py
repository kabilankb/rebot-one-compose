"""rebot-gr00t agent: one small HTTP service per GPU machine.

Runs inside a GR00T N1.7 Python environment (the official Spark/dGPU Docker image,
or the Jetson venv on Thor) and does three things for the reBot dashboard:

  train   fetch a LeRobot v3 dataset from the dashboard, convert it to GR00T's
          LeRobot v2 flavour (+ modality.json, motor-frame actions), run
          gr00t/experiment/launch_finetune.py and stream loss / step / GPU use
  eval    open-loop eval of a checkpoint on recorded episodes (MSE / MAE)
  serve   pull a checkpoint from a trainer and run gr00t/eval/run_gr00t_server.py
          (ZMQ, msgpack-numpy) so the dashboard can drive the real arm

Start:  python agent.py   (env: AGENT_NAME, AGENT_PORT=8810, AGENT_HOME, GR00T_DIR,
                            AGENT_TOKEN, AGENT_HOST=0.0.0.0, SERVE_PORT=5555)
No authentication unless AGENT_TOKEN is set: bind to a trusted LAN only.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
import uuid
from collections import deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

NAME = os.environ.get("AGENT_NAME") or socket.gethostname()
HOME = Path(os.environ.get("AGENT_HOME", Path.home() / "rebot-gr00t")).expanduser()
GR00T_DIR = Path(os.environ.get("GR00T_DIR", HOME / "Isaac-GR00T")).expanduser()
PY = os.environ.get("GR00T_PYTHON", sys.executable)
TOKEN = os.environ.get("AGENT_TOKEN", "")
SERVE_PORT = int(os.environ.get("SERVE_PORT", "5555"))
SERVE_HOST = os.environ.get("SERVE_HOST", "0.0.0.0")
BASE_MODEL = os.environ.get("GR00T_BASE_MODEL", "nvidia/GR00T-N1.7-3B")

DATASETS, RUNS, CKPTS = HOME / "datasets", HOME / "runs", HOME / "checkpoints"
for d in (DATASETS, RUNS, CKPTS):
    d.mkdir(parents=True, exist_ok=True)

REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,95}/[A-Za-z0-9][\w.-]{0,95}$")
NAME_RE = re.compile(r"^[A-Za-z0-9][\w.-]{0,127}$")
# files a checkpoint needs for inference; optimizer state is several GB and not needed
CKPT_SKIP = re.compile(r"^(optimizer.*|scheduler\.pt|rng_state.*|global_step.*|zero_to_fp32\.py)$")

app = FastAPI(title="rebot-gr00t agent")


@app.middleware("http")
async def auth(request: Request, call_next):
    if TOKEN and request.url.path.startswith("/api/") and request.method != "GET":
        if request.headers.get("x-agent-token") != TOKEN:
            return JSONResponse({"detail": "bad or missing x-agent-token"}, status_code=401)
    return await call_next(request)


# ----------------------------------------------------------------------------- GPU
def gpu_info() -> list[dict]:
    q = "name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except Exception:
        out = ""
    gpus = []
    for line in out.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        num = lambda s: float(s) if re.match(r"^-?[\d.]+$", s or "") else None  # noqa: E731
        g = {"name": f[0], "mem_used_mb": num(f[1]), "mem_total_mb": num(f[2]),
             "util": num(f[3]), "temp_c": num(f[4]), "power_w": num(f[5]) if len(f) > 5 else None}
        if g["mem_total_mb"] is None:  # unified memory (GB10, Thor): report system RAM instead
            try:
                m = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines())
                tot = int(m["MemTotal"].split()[0]) / 1024
                avail = int(m["MemAvailable"].split()[0]) / 1024
                g.update(mem_total_mb=round(tot), mem_used_mb=round(tot - avail), unified=True)
            except Exception:
                pass
        gpus.append(g)
    if not gpus and Path("/etc/nv_tegra_release").exists():  # Jetson: nvidia-smi may lack fields
        gpus.append({"name": "Jetson (tegra)", "unified": True})
    return gpus


# ----------------------------------------------------------------------------- jobs
class Job:
    LOSS_RE = re.compile(r"\{[^{}]*'loss': ?([-\d.e]+)[^{}]*\}")
    STEP_RE = re.compile(r"(\d+)/(\d+) \[")

    def __init__(self, kind: str, params: dict):
        self.id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        self.kind, self.params = kind, params
        self.dir = RUNS / self.id
        self.dir.mkdir(parents=True)
        self.state, self.stage, self.error = "queued", "", ""
        self.created, self.started, self.ended = time.time(), None, None
        self.step, self.max_steps = 0, int(params.get("max_steps") or 0)
        self.loss: list[list[float]] = []  # [step, loss, lr]
        self.metrics: dict = {}
        self.log = deque(maxlen=400)
        self.proc: subprocess.Popen | None = None
        self.stop_flag = False
        self.lock = threading.Lock()
        (self.dir / "params.json").write_text(json.dumps(params, indent=2))

    # -- helpers
    def say(self, line: str):
        line = line.rstrip()
        if not line:
            return
        with self.lock:
            self.log.append(line)
        with open(self.dir / "agent.log", "a") as f:
            f.write(line + "\n")

    def summary(self, full: bool = False) -> dict:
        d = {k: getattr(self, k) for k in ("id", "kind", "state", "stage", "error", "created",
                                           "started", "ended", "step", "max_steps", "metrics")}
        d["params"] = self.params
        d["last_loss"] = self.loss[-1][1] if self.loss else None
        el = (self.ended or time.time()) - self.started if self.started else 0
        d["elapsed_s"] = round(el)
        if self.state == "running" and self.step and self.max_steps:
            d["eta_s"] = round(el / self.step * (self.max_steps - self.step))
        if full:
            with self.lock:
                d["log"] = list(self.log)
            d["loss"] = self.loss
            d["checkpoints"] = list_job_checkpoints(self)
        return d

    def run_proc(self, cmd: list[str], cwd: Path, env: dict | None = None, parse: bool = False):
        if self.stop_flag:
            raise RuntimeError("stopped")
        self.say("$ " + " ".join(cmd))
        e = dict(os.environ, PYTHONUNBUFFERED="1", **(env or {}))
        self.proc = subprocess.Popen(cmd, cwd=cwd, env=e, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     start_new_session=True)
        buf = ""
        while True:
            ch = self.proc.stdout.read(1)
            if not ch:
                break
            if ch in "\r\n":  # tqdm redraws with \r
                if buf:
                    self._line(buf, parse)
                buf = ""
            else:
                buf += ch
        if buf:
            self._line(buf, parse)
        rc = self.proc.wait()
        self.proc = None
        if self.stop_flag:
            raise RuntimeError("stopped")
        if rc != 0:
            raise RuntimeError(f"{Path(cmd[1]).name if len(cmd) > 1 else cmd[0]} exited with {rc}")

    def _line(self, line: str, parse: bool):
        if parse:
            m = self.STEP_RE.search(line)
            if m and int(m.group(2)) == self.max_steps:
                self.step = int(m.group(1))
                if "{" not in line:
                    return  # progress-bar redraw; don't flood the log
            m = self.LOSS_RE.search(line)
            if m:
                lr = re.search(r"'learning_rate': ?([-\d.e]+)", line)
                self.loss.append([self.step, float(m.group(1)), float(lr.group(1)) if lr else None])
            for k in ("Average MSE", "Average MAE"):
                m2 = re.search(k + r"[^:]*: *([-\d.e]+)", line)
                if m2:
                    self.metrics[k.split()[1].lower()] = float(m2.group(1))
        self.say(line)

    def stop(self):
        self.stop_flag = True
        p = self.proc
        if p and p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
                time.sleep(5)
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass


JOBS: dict[str, Job] = {}
JOB_LOCK = threading.Lock()


def active_job() -> Job | None:
    return next((j for j in JOBS.values() if j.state in ("queued", "running")), None)


def list_job_checkpoints(job: Job) -> list[dict]:
    out = job.dir / "output"
    if not out.is_dir():
        return []
    cks = []
    for p in sorted(out.rglob("checkpoint-*")):
        if p.is_dir() and (p / "config.json").exists():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not CKPT_SKIP.match(f.name))
            cks.append({"name": p.name, "step": int(p.name.split("-")[-1]), "path": str(p),
                        "size_mb": round(size / 1e6)})
    return sorted(cks, key=lambda c: c["step"])


# ----------------------------------------------------------------------------- dataset prep
def fetch_dataset(job: Job, source: str, repo: str) -> Path:
    """Download the v3 dataset as a tar stream from the dashboard's export endpoint."""
    dst = DATASETS / repo
    url = f"{source.rstrip('/')}/api/datasets/{repo}/export"
    job.say(f"fetching {url}")
    if dst.exists():
        shutil.rmtree(dst)
    for side in (dst.parent / (dst.name + "_v3.0"), dst.parent / (dst.name + "_v2.1")):
        if side.exists():
            shutil.rmtree(side)
    dst.mkdir(parents=True)
    req = urllib.request.Request(url, headers={"x-token": job.params.get("source_token", "")})
    n = 0
    with urllib.request.urlopen(req, timeout=60) as r, tarfile.open(fileobj=r, mode="r|") as tf:
        for m in tf:
            if job.stop_flag:
                raise RuntimeError("stopped")
            if not (m.isfile() or m.isdir()) or m.name.startswith(("/", "..")) or "/../" in m.name:
                continue
            tf.extract(m, dst, filter="data")
            n += m.size
    if not (dst / "meta" / "info.json").exists():
        raise RuntimeError("the download has no meta/info.json: is the dataset on the dashboard complete?")
    job.say(f"fetched {n / 1e6:.1f} MB into {dst}")
    return dst


def to_gr00t(job: Job, root: Path, task_override: str | None) -> dict:
    """v3 -> GR00T LeRobot v2: run GR00T's converter, then motor-frame actions + modality.json."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    frame = json.loads((root / "meta" / "rebot_frame.json").read_text())
    shim = Path(__file__).resolve().parent / "lerobot_shim"  # the converter's few lerobot imports
    job.run_proc([PY, str(GR00T_DIR / "scripts/lerobot_conversion/convert_v3_to_v2.py"),
                  "--repo-id", job.params["dataset"], "--root", str(DATASETS)], cwd=GR00T_DIR,
                 env={"PYTHONPATH": str(shim) + os.pathsep + os.environ.get("PYTHONPATH", "")})
    info = json.loads((root / "meta" / "info.json").read_text())
    feats = info["features"]
    names = feats["action"]["names"]
    if feats["observation.state"]["names"] != names:
        raise RuntimeError(f"state names {feats['observation.state']['names']} != action names {names}")
    dirs = np.array([float(frame["joint_directions"].get(n.removesuffix(".pos"), 1.0) or 1.0) for n in names],
                    dtype=np.float32)
    # Recorded actions are leader-frame commands; the follower multiplies them by joint_directions
    # to get motor degrees (= observation.state's frame). Train on motor-frame actions so a
    # RELATIVE action (action - state) means something; the dashboard divides back at inference.
    files = sorted((root / "data").rglob("*.parquet"))
    for f in files:
        t = pq.read_table(f)
        a = np.stack(t.column("action").to_numpy(zero_copy_only=False)).astype(np.float32) * dirs
        col = pa.array(list(a), type=t.schema.field("action").type)
        t = t.set_column(t.schema.get_field_index("action"), "action", col)
        if "annotation.human.task_description" not in t.column_names:
            t = t.append_column("annotation.human.task_description", t.column("task_index"))
        pq.write_table(t, f)
    job.say(f"actions -> motor frame (x {dirs.tolist()}) in {len(files)} episode files")
    if task_override:
        (root / "meta" / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task_override}) + "\n")
    for stale in ("stats.json", "relative_stats.json"):
        (root / "meta" / stale).unlink(missing_ok=True)

    arm = [i for i, n in enumerate(names) if not n.startswith("gripper")]
    grip = [i for i, n in enumerate(names) if n.startswith("gripper")]
    if arm != list(range(len(arm))) or grip != [len(arm)]:
        raise RuntimeError(f"expected arm joints then one gripper, got {names}")
    cams = [k.removeprefix("observation.images.") for k, v in feats.items()
            if k.startswith("observation.images.") and v.get("dtype") == "video"]
    span = {"arm": {"start": 0, "end": len(arm)}, "gripper": {"start": len(arm), "end": len(arm) + 1}}
    modality = {"state": span, "action": span,
                "video": {c: {"original_key": f"observation.images.{c}"} for c in cams},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (root / "meta" / "modality.json").write_text(json.dumps(modality, indent=2))
    write_modality_py(job.dir / "rebot_b601_config.py", cams, int(job.params.get("action_horizon", 16)),
                      job.params.get("arm_action", "relative"))
    image_hw = {c: feats[f"observation.images.{c}"]["shape"][:2] for c in cams}
    meta = {"names": names, "joint_directions": dirs.tolist(), "cameras": cams, "fps": info["fps"],
            "image_hw": image_hw, "dataset": job.params["dataset"],
            "arm_action": job.params.get("arm_action", "relative"),
            "action_horizon": int(job.params.get("action_horizon", 16)), "episodes": info.get("total_episodes")}
    (job.dir / "rebot_meta.json").write_text(json.dumps(meta, indent=2))
    job.say(f"modality: cameras {cams}, state/action arm[0:{len(arm)}] + gripper, horizon {meta['action_horizon']}")
    return meta


def write_modality_py(path: Path, cams: list[str], horizon: int, arm_action: str):
    rep = "RELATIVE" if arm_action == "relative" else "ABSOLUTE"
    path.write_text(f'''# generated by rebot-gr00t agent: reBot B601 (6 joints + gripper), NEW_EMBODIMENT
from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

rebot_b601_config = {{
    "video": ModalityConfig(delta_indices=[0], modality_keys={cams!r}),
    "state": ModalityConfig(delta_indices=[0], modality_keys=["arm", "gripper"]),
    "action": ModalityConfig(
        delta_indices=list(range(0, {horizon})),
        modality_keys=["arm", "gripper"],
        action_configs=[
            ActionConfig(rep=ActionRepresentation.{rep}, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
            ActionConfig(rep=ActionRepresentation.ABSOLUTE, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT),
        ],
    ),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}}
register_modality_config(rebot_b601_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
''')


# ----------------------------------------------------------------------------- job bodies
def run_train(job: Job):
    p = job.params
    root = fetch_dataset(job, p["source"], p["dataset"])
    job.stage = "convert"
    to_gr00t(job, root, p.get("task"))
    job.stage = "train"
    out = job.dir / "output"
    cmd = [PY, "gr00t/experiment/launch_finetune.py",
           "--base-model-path", p.get("base_model") or BASE_MODEL,
           "--dataset-path", str(root),
           "--embodiment-tag", "NEW_EMBODIMENT",
           "--modality-config-path", str(job.dir / "rebot_b601_config.py"),
           "--num-gpus", "1",
           "--output-dir", str(out),
           "--save-total-limit", str(int(p.get("save_total_limit", 5))),
           "--save-steps", str(int(p.get("save_steps", 1000))),
           "--max-steps", str(job.max_steps),
           "--global-batch-size", str(int(p.get("batch_size", 32))),
           "--learning-rate", str(float(p.get("learning_rate", 1e-4))),
           "--dataloader-num-workers", str(int(p.get("num_workers", 4)))]
    if p.get("color_jitter", True):
        cmd += ["--color-jitter-params", "brightness", "0.3", "contrast", "0.4", "saturation", "0.5", "hue", "0.08"]
    if p.get("grad_accum"):
        cmd += ["--gradient-accumulation-steps", str(int(p["grad_accum"]))]
    job.run_proc(cmd, cwd=GR00T_DIR, env={"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0")},
                 parse=True)
    shutil.copy(job.dir / "rebot_meta.json", out / "rebot_meta.json")
    for ck in list_job_checkpoints(job):  # each checkpoint carries what the dashboard needs
        shutil.copy(job.dir / "rebot_meta.json", Path(ck["path"]) / "rebot_meta.json")
        shutil.copy(job.dir / "rebot_b601_config.py", Path(ck["path"]) / "rebot_b601_config.py")


def run_eval(job: Job):
    p = job.params
    src = JOBS.get(p["job"])
    if not src:
        raise RuntimeError("unknown training job")
    ck = next((c for c in list_job_checkpoints(src) if c["name"] == p["checkpoint"]), None)
    if not ck:
        raise RuntimeError("unknown checkpoint")
    root = DATASETS / src.params["dataset"]
    job.stage = "eval"
    plots = job.dir / "plots"
    cmd = [PY, "gr00t/eval/open_loop_eval.py", "--dataset-path", str(root),
           "--embodiment-tag", "NEW_EMBODIMENT", "--model-path", ck["path"],
           "--traj-ids", *[str(int(t)) for t in p.get("traj_ids", [0])],
           "--execution-horizon", str(int(p.get("execution_horizon", 16))),
           "--steps", str(int(p.get("steps", 400))),
           "--save-plot-path", str(plots / "open_loop.png")]  # a file path (last trajectory wins)
    sys_path = str(src.dir)
    job.run_proc(cmd, cwd=GR00T_DIR, parse=True,
                 env={"PYTHONPATH": sys_path + os.pathsep + os.environ.get("PYTHONPATH", "")})


def worker(job: Job):
    job.state, job.started = "running", time.time()
    job.stage = "fetch" if job.kind == "train" else job.kind
    try:
        (run_train if job.kind == "train" else run_eval)(job)
        job.state = "done"
    except Exception as e:  # noqa: BLE001
        job.state = "stopped" if job.stop_flag else "error"
        job.error = "" if job.stop_flag else str(e)
        job.say(f"[agent] {job.state}: {e}")
    finally:
        job.ended = time.time()
        (job.dir / "summary.json").write_text(json.dumps(job.summary(), indent=2))


def start_job(kind: str, params: dict) -> Job:
    with JOB_LOCK:
        if active_job():
            raise HTTPException(409, f"job {active_job().id} is still running on {NAME}")
        if SERVER.running() and kind == "train" and not params.get("allow_with_server"):
            raise HTTPException(409, "the policy server is running on this machine; stop it first")
        job = Job(kind, params)
        JOBS[job.id] = job
    threading.Thread(target=worker, args=(job,), daemon=True).start()
    return job


def load_past_jobs():
    for d in sorted(RUNS.iterdir()):
        s = d / "summary.json"
        if not s.exists():
            continue
        try:
            sd = json.loads(s.read_text())
            j = Job.__new__(Job)
            j.__dict__.update(id=sd["id"], kind=sd["kind"], params=sd["params"], dir=d,
                              state=sd["state"] if sd["state"] != "running" else "error",
                              stage=sd["stage"], error=sd["error"], created=sd["created"],
                              started=sd["started"], ended=sd["ended"], step=sd["step"],
                              max_steps=sd["max_steps"], metrics=sd.get("metrics", {}), loss=[],
                              log=deque(maxlen=400), proc=None, stop_flag=False, lock=threading.Lock())
            lg = d / "agent.log"
            if lg.exists():
                for line in lg.read_text(errors="replace").splitlines():
                    j.log.append(line)
                    if j.kind == "train":
                        m = Job.LOSS_RE.search(line)
                        st = Job.STEP_RE.search(line)
                        if st:
                            j.step = int(st.group(1))
                        if m:
                            j.loss.append([j.step, float(m.group(1)), None])
            JOBS[j.id] = j
        except Exception:
            continue


# ----------------------------------------------------------------------------- policy server
class Server:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.ckpt, self.mode, self.started = "", "", None
        self.log = deque(maxlen=200)
        self.ready = False
        self.meta: dict = {}

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, ckpt: Path | None, dataset: Path | None = None, horizon: int = 16):
        if self.running():
            raise HTTPException(409, "policy server already running")
        if active_job() and active_job().kind == "train":
            raise HTTPException(409, "a training job is running on this machine")
        cmd = [PY, "gr00t/eval/run_gr00t_server.py", "--embodiment-tag", "NEW_EMBODIMENT",
               "--host", SERVE_HOST, "--port", str(SERVE_PORT)]
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        mf = (ckpt / "rebot_meta.json") if ckpt is not None else (dataset / "meta" / "rebot_meta.json")
        self.meta = json.loads(mf.read_text()) if mf.exists() else {}
        if ckpt is not None:
            cmd += ["--model-path", str(ckpt), "--device", "cuda"]
            self.ckpt, self.mode = str(ckpt.relative_to(CKPTS)), "model"
        else:  # ReplayPolicy: serve recorded actions through the real server path
            cmd += ["--dataset-path", str(dataset), "--execution-horizon", str(horizon),
                    "--modality-config-path", str(dataset / "meta" / "rebot_b601_config.py")]
            self.ckpt, self.mode = f"replay:{dataset.relative_to(DATASETS)}", "replay"
        self.log.clear()
        self.ready = False
        self.started = time.time()
        self.proc = subprocess.Popen(cmd, cwd=GR00T_DIR, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        p = self.proc
        for line in p.stdout:
            line = line.rstrip()
            if line:
                self.log.append(line)
                if "listening on" in line or "Server is ready" in line:
                    self.ready = True
        self.log.append(f"[agent] server exited with {p.wait()}")
        self.ready = False

    def stop(self):
        p = self.proc
        if p and p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
        self.ready = False

    def status(self) -> dict:
        return {"running": self.running(), "ready": self.ready and self.running(), "checkpoint": self.ckpt,
                "mode": self.mode, "port": SERVE_PORT, "started": self.started, "meta": self.meta, "log": list(self.log)[-60:]}


SERVER = Server()


# ----------------------------------------------------------------------------- local checkpoints (serving side)
def local_checkpoints() -> list[dict]:
    out = []
    for cfg in sorted(CKPTS.glob("*/*/config.json")):
        d = cfg.parent
        if d.name.endswith(".part"):
            continue  # still being copied
        meta = {}
        if (d / "rebot_meta.json").exists():
            meta = json.loads((d / "rebot_meta.json").read_text())
        out.append({"id": str(d.relative_to(CKPTS)), "meta": meta,
                    "size_mb": round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6),
                    "pulled": d.stat().st_mtime})
    return out


PULLS: dict[str, dict] = {}


def pull_checkpoint(pid: str, url: str, dst: Path, token: str):
    st = PULLS[pid]
    tmp = dst.with_name(dst.name + ".part")
    try:
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        req = urllib.request.Request(url, headers={"x-agent-token": token} if token else {})
        with urllib.request.urlopen(req, timeout=60) as r:
            st["total"] = int(r.headers.get("x-content-bytes") or 0)
            counting = _Counting(r, st)
            with tarfile.open(fileobj=counting, mode="r|") as tf:
                for m in tf:
                    if m.name.startswith(("/", "..")) or "/../" in m.name or not (m.isfile() or m.isdir()):
                        continue
                    tf.extract(m, tmp, filter="data")
        if dst.exists():
            shutil.rmtree(dst)
        tmp.rename(dst)
        st["state"] = "done"
    except Exception as e:  # noqa: BLE001
        st.update(state="error", error=str(e))
        shutil.rmtree(tmp, ignore_errors=True)


class _Counting(io.RawIOBase):
    def __init__(self, r, st):
        self.r, self.st = r, st

    def readable(self):
        return True

    def readinto(self, b):
        n = self.r.readinto(b)
        self.st["bytes"] = self.st.get("bytes", 0) + (n or 0)
        return n


# ----------------------------------------------------------------------------- HTTP
@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/api/info")
def info():
    j = active_job()
    return {"name": NAME, "host": socket.gethostname(), "gpus": gpu_info(), "home": str(HOME),
            "base_model": BASE_MODEL, "gr00t_commit": _git_head(), "active_job": j.summary() if j else None,
            "server": SERVER.status() | {"log": []}, "disk_free_gb": round(shutil.disk_usage(HOME).free / 1e9, 1),
            "time": time.time()}


def _git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(GR00T_DIR), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return ""


@app.get("/api/jobs")
def jobs():
    return [j.summary() for j in sorted(JOBS.values(), key=lambda j: j.created, reverse=True)]


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "no such job")
    return JOBS[jid].summary(full=True)


@app.post("/api/jobs")
async def new_job(request: Request):
    p = await request.json()
    kind = p.get("kind", "train")
    if kind == "train":
        if not REPO_RE.match(str(p.get("dataset", ""))):
            raise HTTPException(400, "dataset must be <owner>/<name>")
        if not str(p.get("source", "")).startswith(("http://", "https://")):
            raise HTTPException(400, "source must be the dashboard URL (http://<thor>:8800)")
        try:
            p["max_steps"] = int(p.get("max_steps", 2000))
            assert 1 <= p["max_steps"] <= 200000
            assert 1 <= int(p.get("batch_size", 32)) <= 1024
            assert 1 <= int(p.get("save_steps", 1000)) <= 200000
            assert 4 <= int(p.get("action_horizon", 16)) <= 64
            assert p.get("arm_action", "relative") in ("relative", "absolute")
        except (AssertionError, ValueError, TypeError):
            raise HTTPException(400, "max_steps 1-200000, batch 1-1024, save_steps>=1, horizon 4-64")
    elif kind == "eval":
        if p.get("job") not in JOBS:
            raise HTTPException(400, "job: id of a training job on this machine")
    else:
        raise HTTPException(400, "kind must be train or eval")
    return start_job(kind, p).summary()


@app.post("/api/jobs/{jid}/stop")
def stop_job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404, "no such job")
    threading.Thread(target=JOBS[jid].stop, daemon=True).start()
    return {"ok": True}


@app.get("/api/jobs/{jid}/plots/{name}")
def job_plot(jid: str, name: str):
    if jid not in JOBS or not NAME_RE.match(name) or not name.endswith(".png"):
        raise HTTPException(404)
    f = JOBS[jid].dir / "plots" / name
    if not f.is_file():
        raise HTTPException(404)
    return StreamingResponse(open(f, "rb"), media_type="image/png")


@app.get("/api/jobs/{jid}/plots")
def job_plots(jid: str):
    if jid not in JOBS:
        raise HTTPException(404)
    d = JOBS[jid].dir / "plots"
    return sorted(p.name for p in d.glob("*.png")) if d.is_dir() else []


@app.get("/api/jobs/{jid}/checkpoints/{name}.tar")
def checkpoint_tar(jid: str, name: str):
    if jid not in JOBS:
        raise HTTPException(404)
    ck = next((c for c in list_job_checkpoints(JOBS[jid]) if c["name"] == name), None)
    if not ck:
        raise HTTPException(404, "no such checkpoint")
    root = Path(ck["path"])
    files = [f for f in sorted(root.rglob("*")) if f.is_file() and not CKPT_SKIP.match(f.name)]
    total = sum(f.stat().st_size for f in files)

    return StreamingResponse(tar_stream(root, files), media_type="application/x-tar",
                             headers={"x-content-bytes": str(total)})


def tar_stream(root: Path, files: list[Path], chunk: int = 4 << 20):
    """Stream a ustar/pax archive file by file without holding a whole file in memory."""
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
    yield b"\0" * 1024


@app.get("/api/checkpoints")
def checkpoints():
    return {"local": local_checkpoints(), "pulls": PULLS}


@app.post("/api/checkpoints/pull")
async def checkpoints_pull(request: Request):
    p = await request.json()
    url, trainer, jid, name = p.get("url", ""), p.get("trainer", ""), p.get("job", ""), p.get("checkpoint", "")
    if not (url.startswith(("http://", "https://")) and NAME_RE.match(trainer) and NAME_RE.match(jid)
            and NAME_RE.match(name)):
        raise HTTPException(400, "need url, trainer, job, checkpoint")
    dst = CKPTS / trainer / f"{jid}_{name}"
    pid = f"{trainer}/{jid}_{name}"
    if PULLS.get(pid, {}).get("state") == "pulling":
        raise HTTPException(409, "already pulling")
    PULLS[pid] = {"state": "pulling", "bytes": 0, "total": 0, "started": time.time()}
    src = f"{url.rstrip('/')}/api/jobs/{jid}/checkpoints/{name}.tar"
    threading.Thread(target=pull_checkpoint, args=(pid, src, dst, p.get("token", "")), daemon=True).start()
    return {"id": pid}


@app.delete("/api/checkpoints/{trainer}/{cid}")
def checkpoint_delete(trainer: str, cid: str):
    if not (NAME_RE.match(trainer) and NAME_RE.match(cid)):
        raise HTTPException(400)
    d = CKPTS / trainer / cid
    if SERVER.running() and SERVER.ckpt == f"{trainer}/{cid}":
        raise HTTPException(409, "checkpoint is being served")
    if d.is_dir():
        shutil.rmtree(d)
    PULLS.pop(f"{trainer}/{cid}", None)
    return {"ok": True}


@app.get("/api/serve")
def serve_status():
    return SERVER.status()


@app.post("/api/serve/start")
async def serve_start(request: Request):
    p = await request.json()
    if p.get("replay"):  # ReplayPolicy on a dataset this machine already converted
        repo = p["replay"]
        if not REPO_RE.match(repo) or not (DATASETS / repo / "meta" / "modality.json").exists():
            raise HTTPException(400, "replay needs a dataset converted by a training job on this machine")
        SERVER.start(None, DATASETS / repo, int(p.get("execution_horizon", 16)))
    else:
        cid = str(p.get("checkpoint", ""))
        parts = cid.split("/")
        if len(parts) != 2 or not all(NAME_RE.match(x) for x in parts) or not (CKPTS / cid / "config.json").exists():
            raise HTTPException(400, "unknown checkpoint")
        SERVER.start(CKPTS / cid)
    return SERVER.status()


@app.post("/api/serve/stop")
def serve_stop():
    SERVER.stop()
    return SERVER.status()


@app.post("/api/datasets/prepare")
async def dataset_prepare(request: Request):
    """Fetch + convert only (no training): used to serve ReplayPolicy on the robot computer."""
    p = await request.json()
    if not REPO_RE.match(str(p.get("dataset", ""))) or not str(p.get("source", "")).startswith("http"):
        raise HTTPException(400, "dataset <owner>/<name> and source URL required")
    p.setdefault("max_steps", 0)

    def body(job: Job):
        root = fetch_dataset(job, p["source"], p["dataset"])
        job.stage = "convert"
        to_gr00t(job, root, p.get("task"))
        shutil.copy(job.dir / "rebot_b601_config.py", root / "meta" / "rebot_b601_config.py")
        shutil.copy(job.dir / "rebot_meta.json", root / "meta" / "rebot_meta.json")
        job.stage = "stats"  # ReplayPolicy needs meta/stats.json (training makes its own)
        job.run_proc([PY, "gr00t/data/stats.py", "--dataset-path", str(root), "--embodiment-tag", "NEW_EMBODIMENT",
                      "--modality-config-path", str(root / "meta" / "rebot_b601_config.py")], cwd=GR00T_DIR)

    with JOB_LOCK:
        if active_job():
            raise HTTPException(409, "a job is running")
        job = Job("prepare", p)
        JOBS[job.id] = job

    def w():
        job.state, job.started, job.stage = "running", time.time(), "fetch"
        try:
            body(job)
            job.state = "done"
        except Exception as e:  # noqa: BLE001
            job.state, job.error = "error", str(e)
            job.say(f"[agent] error: {e}")
        finally:
            job.ended = time.time()
            (job.dir / "summary.json").write_text(json.dumps(job.summary(), indent=2))

    threading.Thread(target=w, daemon=True).start()
    return job.summary()


load_past_jobs()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=os.environ.get("AGENT_HOST", "0.0.0.0"), port=int(os.environ.get("AGENT_PORT", "8810")),
                log_level="warning")
