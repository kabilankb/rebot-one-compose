# reBot One Compose image: LeRobot (Seeed fork) + Seeed B601 follower / reBot Arm 102 leader plugins
# + the teleop/camera web server. Works on aarch64 (Jetson, DGX Spark / GB10) and x86_64.
#
# The repo is bind-mounted at the same absolute path it was built from (REPO_DIR), and lerobot is
# installed editable from that path, so the mounted source is what runs.
FROM python:3.12-slim-bookworm

ARG USERNAME=rebot
ARG UID=1000
ARG GID=1000
ARG REPO_DIR=/workspace/rebot-one-compose
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128
# Seeed plugins, pinned (both MIT). B601 follower: DM (Damiao) + RS (RobStride) variants.
ARG SEEED_B601_REF=0da1a1a5575905d77823227003ffee7672059780
ARG REBOT_LEADER_REF=8514914a645f6f5cb23e941d12ceaf85bc6e5c79
ARG LEROBOT_EXTRAS=hardware,damiao,feetech,dataset,viz

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_HTTP_TIMEOUT=300 \
    UV_CONCURRENT_DOWNLOADS=4

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git curl ca-certificates pkg-config cmake \
        ffmpeg libglib2.0-0 libgl1 libusb-1.0-0 can-utils iproute2 procps \
    && curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# user matching the host uid/gid; cache dirs pre-created so bind mounts under ~/.cache stay user-owned
RUN (getent group ${GID} || groupadd -g ${GID} ${USERNAME}) \
    && (id -u ${UID} >/dev/null 2>&1 || useradd -m -u ${UID} -g ${GID} -s /bin/bash ${USERNAME}) \
    && H=$(getent passwd ${UID} | cut -d: -f6) \
    && mkdir -p $H/.cache/huggingface $H/.cache/torch && chown -R ${UID}:${GID} $H

RUN uv venv ${VIRTUAL_ENV} --python 3.12 \
    && uv pip install --index-url ${TORCH_INDEX} "torch==2.11.0" "torchvision==0.26.0"

# lerobot (git submodule) - deps first for layer caching
COPY lerobot/pyproject.toml lerobot/setup.py lerobot/README.md lerobot/MANIFEST.in lerobot/LICENSE ${REPO_DIR}/lerobot/
COPY lerobot/src ${REPO_DIR}/lerobot/src
RUN printf 'torch==2.11.0\ntorchvision==0.26.0\n' > /tmp/torch-pin.txt \
    && uv pip install --constraint /tmp/torch-pin.txt --extra-index-url ${TORCH_INDEX} --index-strategy unsafe-best-match \
        -e "${REPO_DIR}/lerobot[${LEROBOT_EXTRAS}]" \
        "fastapi>=0.110" "uvicorn[standard]>=0.29" pyyaml \
        "motorbridge==0.6.1" "motorbridge-smart-servo==0.0.4" "python-can>=4.2" \
        pyzmq msgpack msgpack-numpy

# Seeed plugins with --no-deps, so they can't swap the lerobot fork for the PyPI release.
# The gripper zero-check tolerance is widened 5 -> 8 deg, as on the arm this was tested with.
RUN uv pip install --no-deps \
        "lerobot_robot_seeed_b601 @ git+https://github.com/Seeed-Projects/lerobot-robot-seeed-b601@${SEEED_B601_REF}" \
        "lerobot_teleoperator_rebot_arm_102 @ git+https://github.com/Seeed-Projects/lerobot-teleoperator-rebot-arm-102@${REBOT_LEADER_REF}" \
    && F=$(python -c "import lerobot_robot_seeed_b601, os; print(os.path.dirname(lerobot_robot_seeed_b601.__file__))")/seeed_b601_follower.py \
    && sed -i 's/tolerance_deg: float = 5.0,/tolerance_deg: float = 8.0,/' $F && grep -q "tolerance_deg: float = 8.0" $F \
    && python -c "import torch, lerobot, cv2, motorbridge, lerobot_robot_seeed_b601, lerobot_teleoperator_rebot_arm_102; print('ok torch', torch.__version__)"

USER ${UID}:${GID}
WORKDIR ${REPO_DIR}
CMD ["python", "-m", "uvicorn", "teleop.app:app", "--host", "0.0.0.0", "--port", "8800"]
