#!/usr/bin/env bash
# Visualize one episode (camera frames, joint state and action) in the Rerun web viewer.
# Doesn't touch the arm, so the UI can keep running. A torchcodec warning at start is harmless
# (it falls back to PyAV for decoding).
#   ./scripts/viz.sh <hf_user>/<dataset> [episode]
set -euo pipefail
. "$(dirname "$0")/_arm.sh"
REPO_ID=${1:?usage: ./scripts/viz.sh <hf_user>/<dataset> [episode]}
EP=${2:-0}
WEB=${VIZ_WEB_PORT:-9090}; GRPC=${VIZ_GRPC_PORT:-9876}
cat <<MSG
--- serving episode $EP of $REPO_ID (Ctrl-C to stop)
    On your laptop:  ssh -N -L $WEB:127.0.0.1:$WEB -L $GRPC:127.0.0.1:$GRPC $(id -un)@$(hostname -I | awk '{print $1}')
    then open:       http://127.0.0.1:$WEB/?url=rerun%2Bhttp%3A%2F%2F127.0.0.1%3A$GRPC%2Fproxy
MSG
docker compose run --rm --no-deps teleop lerobot-dataset-viz \
  --repo-id "$REPO_ID" --root "$HOME_DIR/.cache/huggingface/lerobot/$REPO_ID" --episode-index "$EP" \
  --mode distant --web-port "$WEB" --grpc-port "$GRPC" --display-compressed-images
