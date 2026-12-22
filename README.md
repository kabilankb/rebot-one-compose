# reBot One Compose

**Set up the Seeed reBot B601 arm with a single `docker compose up`.** You get leader → follower
teleoperation and live camera views in the browser, built on [LeRobot](https://github.com/huggingface/lerobot)
and Seeed's B601 / reBot Arm 102 drivers.

[![Demo: teleoperating the reBot B601-RS from the browser](docs/media/poster.jpg)](https://kabilankb.github.io/rebot-one-compose/)

▶ **[Project page and demo video](https://kabilankb.github.io/rebot-one-compose/)**

---

## What you get

- **One container, one command.** `./setup.sh` writes `.env`, builds the image and starts the stack. It
  comes back automatically after a reboot.
- **Teleop in the browser.** Connect, Start teleop, PAUSE (Space/Esc), Disconnect. Leader and follower
  joints update live, with the loop rate shown (about 50 Hz).
- **Record, replay and review in the same page.**
  - *Record a dataset* writes LeRobot v3 episodes (the follower state, the leader action and the chosen
    cameras as H.264) straight from the live teleop loop, with episode and reset timers.
  - The **Data** tab lists your datasets and plays an episode's cameras in sync with plots of every joint
    (action and state).
  - *Replay on follower* moves the follower slowly to the episode's first pose, then plays it back.
- **Live cameras.** Every USB camera is picked up automatically and streamed as MJPEG. Cameras can be
  plugged in after start. If another service already owns a camera, the UI can relay it from an MJPEG
  hub instead.
- **Both B601 variants.** B601-RS (RobStride motors, socketcan `can0`) and B601-DM (Damiao motors, Damiao
  USB-CAN or socketcan), with the reBot Arm 102 leader.
- **No host Python setup.** CUDA PyTorch, the LeRobot fork, `motorbridge` and the Seeed plugins are
  all in the image (aarch64 and x86_64).

## Tested with

<img src="docs/media/dell-pro-max-gb10.png" alt="Dell Pro Max with GB10" width="300"><br><sub>Dell Pro Max with GB10. Image: Dell Technologies</sub>

| Part | Details |
|---|---|
| Follower | Seeed reBot **B601-RS** (RobStride motors, IDs 1–7) |
| Leader | Seeed **reBot Arm 102** (FashionStar servos, USB-serial `/dev/ttyUSB0`) |
| CAN adapter | PCAN-USB as socketcan `can0`, classic CAN 1 Mbit/s |
| Camera | Logitech Brio 100 (USB UVC) |
| Host | [Dell Pro Max with GB10](https://www.dell.com/en-ca/shop/desktop-computers/spd/dellpromaxwithgb10fcm1253) (NVIDIA GB10, aarch64, 128 GB unified memory), Ubuntu 24.04, Docker 29, Compose v5 |

## Setup

### 1. Requirements

- Linux with Docker Engine and the Compose v2 plugin
  ([install](https://docs.docker.com/engine/install/)). Add your user to the `docker` group.
- An NVIDIA GPU is **not** needed for teleop.
- Wiring:
  - Leader arm over USB.
  - Follower motors powered (and the e-stop released), with the CAN adapter on the follower's CAN bus.
  - Camera(s) over USB.

### 2. Clone

```bash
git clone --recursive https://github.com/kabilankb/rebot-one-compose.git
cd rebot-one-compose
```

`lerobot/` is a git submodule (the [Seeed LeRobot fork](https://github.com/Seeed-Projects/lerobot),
pinned). If you cloned without `--recursive`, `setup.sh` fetches it.

### 3. Bring up CAN (B601-RS)

```bash
sudo ./scripts/setup_can.sh can0 1000000
```

This step needs root, so it runs on the host, not in the container. Repeat it after replugging the
adapter.

### 4. Build and start

```bash
./setup.sh
```

The script:
- writes `.env` (your uid/gid, paths, port 8800);
- prints which serial ports, CAN interfaces, cameras and calibration files it found;
- builds `rebot-one-compose:latest` (about 10 minutes the first time) and starts it.

Open **http://&lt;host&gt;:8800**.

### 5. Check the motors (optional)

```bash
./scripts/ping_motors.sh can0        # each RobStride motor should answer "OK"
```

### 6. Calibrate (first time only)

Calibration files live in `~/.cache/huggingface/lerobot/calibration/` on the host, so they are shared
with any LeRobot install you already have. If you calibrated before, skip this step. Click
**Disconnect** in the UI first, so nothing else is using the arm.

```bash
# follower (B601-RS on can0)
docker compose run --rm teleop lerobot-calibrate \
  --robot.type=seeed_b601_rs_follower --robot.port=can0 --robot.id=follower1

# leader (reBot Arm 102)
docker compose run --rm teleop lerobot-calibrate \
  --teleop.type=rebot_arm_102_leader --teleop.port=/dev/ttyUSB0 --teleop.id=rebot_arm_102_leader
```

For the B601-DM on a Damiao USB-CAN adapter, use
`--robot.type=seeed_b601_dm_follower --robot.port=/dev/ttyACM0 --robot.can_adapter=damiao`.

### 7. Teleoperate

1. Check the ports and calibration ids in the **Arm** panel. The defaults are `/dev/ttyUSB0` and
   `rebot_arm_102_leader` for the leader, and B601-RS on `can0` with `follower1` for the follower.
2. **Connect.** Follower torque turns on and the arm holds its pose. The gripper closes briefly to check
   its zero.
3. Move the leader so it roughly matches the follower, then click **Start teleop**. The follower moves
   at most *Max step per tick* (default 10°) per tick toward the leader.
4. **PAUSE** (or **Space** / **Esc**) stops sending commands, and the follower holds.
5. **Disconnect** moves the follower to its zero pose, then turns torque off.

For a leader-only check, set *Follower adapter* to **none**. The UI then just reads the leader.

### 8. Record, replay and visualize a dataset

**From the dashboard:**
1. On the **Operate** tab, start teleop. Then, under *Record a dataset*, enter a dataset name
   (`<hf_user>/<name>`), a task description, the number of episodes, episode and reset lengths, and the
   cameras. Press **Start recording**.
2. While recording you can press *Save episode now*, *Discard & re-record*, *Skip reset* or *Stop session*.
   Recording into an existing dataset adds episodes to it, as long as the cameras, joints and fps match.
3. On the **Data** tab, pick the dataset and an episode. The camera videos play in sync with the joint
   plots: blue is the action (leader command) and orange is the state (follower). Hover a plot for
   values, and click it to jump there.
4. To replay, connect the follower, pause teleop, and press **Replay on follower** on the Data tab.
   PAUSE (Space or Esc) stops it.

**From the command line,** with the same dataset format:

Three scripts cover the data-collection loop. Each runs in the same image and reads its ports from
`.env`. The defaults are `FOLLOWER_PORT=can0` and `LEADER_PORT=/dev/ttyUSB0`. `record.sh` and
`replay.sh` pause the UI while they use the arm and restart it when they finish.

```bash
# 1. Record 10 episodes with the leader arm (30 s each, plus 15 s to reset the scene)
./scripts/record.sh <hf_user>/rebot_pick_place "Pick up the cube and place it in the box" 10

# 2. Replay episode 0 on the follower (the leader isn't used, so keep the workspace clear)
./scripts/replay.sh <hf_user>/rebot_pick_place 0

# 3. Visualize episode 0: camera frames plus joint state and action, in the Rerun web viewer
./scripts/viz.sh <hf_user>/rebot_pick_place 0
#    The script prints an ssh -L line for your laptop, then the URL to open:
#    http://127.0.0.1:9090/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A9876%2Fproxy
```

- **Cameras.** Set them with `REC_CAMERAS`. The default is one camera, `wrist`, on `/dev/video0`
  (`index_or_path` is the OpenCV index). For two cameras:
  `REC_CAMERAS="{ wrist: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}, front: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30} }"`.
  `record.sh` stops if another program holds a camera.
- **Episodes.** Change the timing with `EPISODE_S` and `RESET_S`. Add `RESUME=true` to add episodes to an
  existing dataset, or `PUSH=true` to upload it to the Hub at the end (after `hf auth login`). Inside
  the container the arrow-key and Esc shortcuts don't work, so episodes run on the timers. Press
  Ctrl-C to stop early.
- **Storage.** Datasets are saved under `~/.cache/huggingface/lerobot/<hf_user>/<dataset>` on the host.
- **Visualizing.** `viz.sh` streams to the viewer and writes nothing to disk. (Saving an `.rrd` file with
  `--save` takes about 1 GB per minute of 640×480 video.) A torchcodec warning at start is harmless:
  decoding falls back to PyAV.

### 9. Train GR00T N1.7 and run it on the arm (Jetson Thor)

The dashboard's **Train** and **Policy** tabs fine-tune [NVIDIA GR00T N1.7](https://github.com/NVIDIA/Isaac-GR00T)
on your recordings and run the result on the follower. Each GPU machine runs a small service,
[`gr00t/agent.py`](gr00t/agent.py), next to NVIDIA's GR00T environment. It trains, evaluates, and serves
checkpoints. The browser only talks to the dashboard, which proxies to the agents.

| Machine | Role | How to start the agent |
|---|---|---|
| Jetson AGX Thor (robot computer) | serves the policy (`127.0.0.1:5555`) | bare-metal venv + `gr00t/systemd/rebot-gr00t-agent.service` |
| Dell Pro Max with GB10 / DGX Spark | trains | `bash docker/build.sh --profile=spark` in Isaac-GR00T, then `gr00t/compose.yaml` |
| RTX PRO 6000 / other x86 GPU | trains | `bash docker/build.sh` in Isaac-GR00T, then `gr00t/compose.yaml` |

```bash
# on each training machine (after building NVIDIA's gr00t-spark or gr00t image)
AGENT_NAME=gb10 GR00T_IMAGE=gr00t-spark HF_TOKEN=hf_... \
  docker compose -f gr00t/compose.yaml up -d --build      # agent on :8810

# on Thor: GR00T N1.7 in a venv (JetPack 7.0 works with the cu132 wheels of the JetPack 7.2 lock)
git clone https://github.com/NVIDIA/Isaac-GR00T ~/rebot-gr00t/Isaac-GR00T && cd ~/rebot-gr00t/Isaac-GR00T
UV_PROJECT_ENVIRONMENT=~/rebot-gr00t/venv uv sync --project scripts/deployment/jetson --no-install-project
uv pip install --python ~/rebot-gr00t/venv/bin/python --no-deps -e . && \
  uv pip install --python ~/rebot-gr00t/venv/bin/python fastapi "uvicorn[standard]" jsonlines
cp ~/rebot-one-compose/gr00t/systemd/rebot-gr00t-agent.service ~/.config/systemd/user/
systemctl --user enable --now rebot-gr00t-agent
```

Then, on the **Train** tab, click *Edit*, list the agents (`gb10=http://<gb10-ip>:8810`, keep
`thor=http://127.0.0.1:8810`), pick a machine and a dataset, and press **Start fine-tune**. The agent:

1. downloads the dataset from the dashboard (`/api/datasets/<user>/<name>/export`);
2. converts LeRobot v3 to GR00T's LeRobot v2 layout with GR00T's `convert_v3_to_v2.py`;
3. converts the actions from the leader frame to motor degrees (`× joint_directions`, the follower's
   own mapping) so that action and state share one frame. Relative arm actions need this. It also
   writes `meta/modality.json`: `arm` = 6 joints, `gripper` = 1, every camera, and the task as
   `annotation.human.task_description`;
4. runs `gr00t/experiment/launch_finetune.py --embodiment-tag NEW_EMBODIMENT` with a generated
   modality config (16-step horizon, arm RELATIVE, gripper ABSOLUTE).

Loss, step, ETA, GPU memory and the log stream to the tab. For each checkpoint, **Open-loop eval**
runs GR00T's `open_loop_eval.py` on episode 0, and **Send to Thor** copies the checkpoint (without
optimizer state).

On the **Policy** tab, start the server on Thor, map the policy's cameras to the dashboard's, type the
task and press **Dry run**. It predicts and plots chunks without moving the arm. **Run on arm** then
works like this: the arm moves slowly to the first predicted pose, then executes each chunk at the
dataset rate while the next chunk is computed from a fresh observation. Steps that already went by
are skipped, so the arm follows the newest plan. Each target is limited per tick (*max change per
tick*) and by the follower's joint limits and `max_relative_target`. Space, STOP or PAUSE end the run,
and the follower holds. As a pre-flight check, the Policy tab can also serve a recorded dataset through
GR00T's ReplayPolicy over the same ZMQ path.

- **Gated backbone.** GR00T N1.7 loads `nvidia/Cosmos-Reason2-2B`, which is gated on Hugging Face.
  Request access, and give the agents a token (`HF_TOKEN`) or a cache that already holds the model.
- **Memory.** NVIDIA quotes about 35 GB of GPU memory for default fine-tuning (projector + action
  head). On the GB10, batch 32 used about 70 GB of the 128 GB unified memory at 3.0 s/step. A 24 GB
  laptop GPU is too small.
- **3D view.** The Policy tab draws the arm in 3D: its pose now, plus the predicted chunk as a blue ghost arm
  with the gripper's path. The Data tab shows the recorded pose at the playback cursor. The model is Seeed
  Studio's B601-RS URDF, simplified by `scripts/build_robot3d_asset.py` (licence in
  `teleop/static/robot3d/NOTICE.txt`). The gripper opening is approximate.
- **LeRobot-trained checkpoints.** If you fine-tune GR00T N1.7 with LeRobot (`lerobot-train --policy.type=groot`)
  on the dashboard's recordings, run `gr00t/lerobot_server.py` on that GPU machine with the same Python. It
  lists the checkpoints on the Policy tab and serves them over the same protocol; Thor keeps the cameras and
  the arm. `--selftest <run>/<step> --episode N` checks a checkpoint against a recording first.
- **Three steps on the Policy tab.** Step 0 replays a held-out recording against the checkpoint in 3D (files in
  `teleop/static/val/`), Step 1 simulates on the live cameras without moving the arm, Step 2 runs on the arm.
- **Disk.** A checkpoint is about 12.6 GB without optimizer state (fp32 weights). Thor needs that much
  free space for each checkpoint you copy to it.
- **Network.** The agents have no login unless `AGENT_TOKEN` is set. Keep port 8810 on a trusted LAN.

## Safety

- Keep the workspace clear when you connect, start teleop and disconnect: all three move the follower.
- The UI has no login by default. Anyone who can reach the port can drive the arm. Set `DASHBOARD_TOKEN`
  in `.env` and run `docker compose up -d`; the UI then asks for the token once.
- The follower driver monitors motor temperatures. On over-temperature, teleop pauses itself.

## MotorBridge Studio (optional)

For testing single motors (scan, enable, MIT, position and velocity commands), the image includes
[motorbridge](https://github.com/motorbridge/motorbridge)'s `ws_gateway`. It works with the hosted
[MotorBridge Studio](https://motorbridge.github.io/motorbridge-studio/) web UI.

```bash
docker compose --profile motorbridge up -d motorbridge     # RobStride on $MOTORBRIDGE_CHANNEL (default can0)
ssh -N -L 9002:127.0.0.1:9002 <user>@<host>                # on your laptop, if the arm is on another machine
# open https://motorbridge.github.io/motorbridge-studio/ -> ws://127.0.0.1:9002, Vendor RobStride, socketcan, Scan
docker compose --profile motorbridge stop motorbridge
```

From the command line:
`docker compose exec teleop motorbridge-cli scan --vendor robstride --transport socketcan --channel can0 --start-id 1 --end-id 7`.

The gateway drives the motors directly, so don't use it while teleop or recording is connected. It
listens on loopback only. Leave `MOTORBRIDGE_WS_TOKEN` unset: an empty value makes the gateway reject
every connection with 401.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `DASHBOARD_PORT` | `8800` | Web UI port (host networking) |
| `DASHBOARD_TOKEN` | *(empty)* | Require this token for arm and camera actions |
| `CAMERA_HUB` | *(empty)* | URL of an MJPEG hub that already owns the cameras (`GET /` → `{"cams":{…}}`, `GET /cam/<name>.mjpg`) |
| `RUN_UID` / `RUN_GID` | your ids | The container runs as you, so calibration and settings files stay yours |
| `DIALOUT_GID` / `VIDEO_GID` | host groups | Serial and camera access |
| `HOME_DIR` / `REPO_DIR` | `$HOME` / repo | Mounted at the same paths inside the container |
| `FOLLOWER_PORT` / `LEADER_PORT` | `can0` / `/dev/ttyUSB0` | Ports used by `scripts/record.sh` and `replay.sh` (also `FOLLOWER_TYPE`, `FOLLOWER_ID`, `LEADER_ID`, `MAX_STEP_DEG`) |
| `REC_CAMERAS` | one `wrist` camera on index 0 | LeRobot camera dict for `scripts/record.sh` |
| `MOTORBRIDGE_CHANNEL` / `MOTORBRIDGE_PORT` | `can0` / `9002` | CAN interface and loopback port for the optional motorbridge gateway |

UI settings (ports, ids, camera names and resolutions) are saved in `run/teleop.json`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ensure_mode failed: register 10 not received` | Follower motors don't answer. Run `./scripts/ping_motors.sh`. If every motor replies, the **follower type is wrong** (B601-RS vs B601-DM). If none reply, check motor power, the e-stop, CAN wiring and termination, and that `can0` is up at 1 Mbit/s. |
| `gripper zero-detect: gripper not homed` | On connect, the driver closes the gripper and expects it near 0°. Clear anything blocking the gripper, or recalibrate the follower. |
| `… has no calibration file` | Run step 6. The ids in the UI must match the calibration file names. |
| Camera tile says *cannot open* | Another process holds the camera (check with `fuser -v /dev/video0`). Stop it, or point `CAMERA_HUB` at it if it serves MJPEG. |
| `can0: DOWN` | `sudo ./scripts/setup_can.sh` |
| Leader not found | `ls /dev/serial/by-id/`, then pick the right port in the UI. Your user needs to be in the `dialout` group. |
| Leader shows up in `lsusb` as `1a86:7523` but there is no `/dev/ttyUSB*` | The kernel has no CH340 driver (`ch341`). Jetson Thor's 6.8 Tegra kernel ships without it. Run `./scripts/build_ch341.sh` to build and load it. |
| `'datasets' is required but not installed` / `No module named 'rerun'` | The image predates the `dataset`/`viz` extras. Run `docker compose build`, then `docker compose up -d`. |
| Rerun viewer opens but shows only the welcome page | Open it with the `?url=…` from `viz.sh`, through the `ssh -L` tunnel. The viewer streams from `127.0.0.1:9876`. |
| Several CAN interfaces (Jetson) | Jetson's onboard CAN ports appear as `can0`–`can3` (`mttcan`), and a PCAN-USB gets the next number. `./setup.sh` prints the driver for each interface. Use the `pcan` one in the UI and in `--robot.port`. |

Logs: `docker compose logs -f teleop`.

## How it works

```
 reBot Arm 102 leader ──USB──┐                         ┌── browser: http://host:8800
                             │   rebot-one-compose     │     cameras (MJPEG), joints, controls
 B601 follower ──CAN (can0)──┼── container (host net) ─┤
                             │   FastAPI + 50 Hz loop  │
 USB cameras ──/dev/video*───┘                         └── ~/.cache/huggingface/lerobot/calibration
```

- `teleop/app.py`:
  - A single control thread owns the hardware: leader `get_action()`, then follower `send_action()`,
    then `get_observation()`.
  - HTTP handlers only set flags and read snapshots.
  - One capture thread per camera keeps the newest JPEG, and many viewers can share it.
- `teleop/static/index.html`: the whole UI. No build step.
- `docker/Dockerfile`:
  - Python 3.12 with CUDA 12.8 PyTorch, the LeRobot fork (editable, from the submodule) and
    `motorbridge` 0.6.1.
  - The [Seeed B601](https://github.com/Seeed-Projects/lerobot-robot-seeed-b601) and
    [reBot Arm 102](https://github.com/Seeed-Projects/lerobot-teleoperator-rebot-arm-102) plugins,
    pinned to specific commits.

## Roadmap: real and sim

The plan is for the same compose file to run the whole loop on the reBot: collect data, train, run
inference and compare policies. Every stage has a real-arm track and a simulation track (an Isaac Sim /
Isaac Lab twin of the B601-RS) that share the LeRobot dataset format. On the real arm, teleop, recording and GR00T N1.7
fine-tuning work today, and a first policy run has been done. The rest is planned.

```
 Real B601-RS ─┐                     ┌─ VLA training ─┐
               ├─ Data collection ───┤                ├─ Inference (real + sim) ─ Arena
 Isaac Sim twin┘   (LeRobot)         └─ World model ──┘                              │
        ▲──────────────── failures and new tasks go back into data collection ───────┘
```

| Stage | Real arm | Simulation | Compose profile | Status |
|---|---|---|---|---|
| **Teleop and cameras** | Browser control at about 50 Hz, live MJPEG | – | default | ✅ available |
| **Data collection** | Record LeRobot datasets from the teleop page (task prompt, start, stop, discard, top and wrist cameras, push to the Hub) | B601-RS twin in Isaac Sim / Isaac Lab, driven by the same leader or by scripted demos with domain randomization; same dataset format | `record`, `sim` | real arm works |
| **VLA training** | Fine-tune SmolVLA, π0.5 and GR00T N1 on real episodes, with loss curves and checkpoints in the UI | Pre-train or co-train on randomized sim data, then fine-tune on a small real set | `train` | real arm works (GR00T N1.7) |
| **World-model training** | Action-conditioned video world models on the real episodes | Extra rollouts and ground truth from the twin, used to check predictions | `train` | planned |
| **Inference** | Policy server driving the real arm through the teleop safety path (step limit, PAUSE, safe zero) | The same server drives the twin, so checkpoints are tried in sim first | `serve` | first real-arm run done |
| **Inference arena** | Head-to-head trials with fixed start poses and operator-marked success, with video | Hundreds of randomized episodes per policy with automatic success checks; sim-vs-real comparison; leaderboard | `arena` | planned |

Starting point for sim: an Isaac Lab twin of the B601 already exists outside this repo. It has a
green-cube pick with scripted demos and domain randomization, leader-driven demos and policy evaluation
over a socket. [rebot-isaacsim-bridge](https://github.com/kabilankb/rebot-isaacsim-bridge) mirrors a live
teleop session into Isaac Sim. The plan is to bring these into a compose profile using the B601-RS model.

Ideas and PRs are welcome.

## Credits

- [LeRobot](https://github.com/huggingface/lerobot) (Apache-2.0) and the
  [Seeed LeRobot fork](https://github.com/Seeed-Projects/lerobot)
- Seeed Studio's [B601 follower](https://github.com/Seeed-Projects/lerobot-robot-seeed-b601) and
  [reBot Arm 102 leader](https://github.com/Seeed-Projects/lerobot-teleoperator-rebot-arm-102) plugins (MIT)
- [motorbridge](https://pypi.org/project/motorbridge/) for the Damiao and RobStride CAN protocols

## License

MIT. See [LICENSE](LICENSE).
