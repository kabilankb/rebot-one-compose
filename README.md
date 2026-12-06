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

## Safety

- Keep the workspace clear when you connect, start teleop and disconnect: all three move the follower.
- The UI has no login by default. Anyone who can reach the port can drive the arm. Set `DASHBOARD_TOKEN`
  in `.env` and run `docker compose up -d`; the UI then asks for the token once.
- The follower driver monitors motor temperatures. On over-temperature, teleop pauses itself.

## Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `DASHBOARD_PORT` | `8800` | Web UI port (host networking) |
| `DASHBOARD_TOKEN` | *(empty)* | Require this token for arm and camera actions |
| `CAMERA_HUB` | *(empty)* | URL of an MJPEG hub that already owns the cameras (`GET /` → `{"cams":{…}}`, `GET /cam/<name>.mjpg`) |
| `RUN_UID` / `RUN_GID` | your ids | The container runs as you, so calibration and settings files stay yours |
| `DIALOUT_GID` / `VIDEO_GID` | host groups | Serial and camera access |
| `HOME_DIR` / `REPO_DIR` | `$HOME` / repo | Mounted at the same paths inside the container |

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
Isaac Lab twin of the B601-RS) that share the LeRobot dataset format. Only teleop and cameras exist today.

```
 Real B601-RS ─┐                     ┌─ VLA training ─┐
               ├─ Data collection ───┤                ├─ Inference (real + sim) ─ Arena
 Isaac Sim twin┘   (LeRobot)         └─ World model ──┘                              │
        ▲──────────────── failures and new tasks go back into data collection ───────┘
```

| Stage | Real arm | Simulation | Compose profile | Status |
|---|---|---|---|---|
| **Teleop and cameras** | Browser control at about 50 Hz, live MJPEG | – | default | ✅ available |
| **Data collection** | Record LeRobot datasets from the teleop page (task prompt, start, stop, discard, top and wrist cameras, push to the Hub) | B601-RS twin in Isaac Sim / Isaac Lab, driven by the same leader or by scripted demos with domain randomization; same dataset format | `record`, `sim` | next |
| **VLA training** | Fine-tune SmolVLA, π0.5 and GR00T N1 on real episodes, with loss curves and checkpoints in the UI | Pre-train or co-train on randomized sim data, then fine-tune on a small real set | `train` | planned |
| **World-model training** | Action-conditioned video world models on the real episodes | Extra rollouts and ground truth from the twin, used to check predictions | `train` | planned |
| **Inference** | Policy server driving the real arm through the teleop safety path (step limit, PAUSE, safe zero) | The same server drives the twin, so checkpoints are tried in sim first | `serve` | planned |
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
