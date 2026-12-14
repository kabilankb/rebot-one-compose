#!/usr/bin/env bash
# Replay one recorded episode on the follower (the leader is not used). Keep the workspace clear.
#   ./scripts/replay.sh <hf_user>/<dataset> [episode]
set -euo pipefail
. "$(dirname "$0")/_arm.sh"
REPO_ID=${1:?usage: ./scripts/replay.sh <hf_user>/<dataset> [episode]}
EP=${2:-0}
free_arm
echo "--- replaying episode $EP of $REPO_ID on $FOLLOWER_TYPE ($FOLLOWER_PORT). Ctrl-C stops."
docker compose run --rm teleop lerobot-replay \
  --robot.type="$FOLLOWER_TYPE" --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_STEP_DEG" \
  --dataset.repo_id="$REPO_ID" --dataset.episode="$EP"
