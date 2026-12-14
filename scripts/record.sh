#!/usr/bin/env bash
# Record a LeRobot dataset by driving the follower with the reBot Arm 102 leader.
#   ./scripts/record.sh <hf_user>/<dataset> "<task description>" [episodes]
# Env overrides (or put them in .env): FOLLOWER_PORT, LEADER_PORT, REC_CAMERAS, EPISODE_S, RESET_S,
# REC_FPS, PUSH=true (upload to the Hub at the end). An existing dataset is added to (resume).
# The dashboard (Operate tab -> Record a dataset) does the same from the browser.
set -euo pipefail
. "$(dirname "$0")/_arm.sh"
REPO_ID=${1:?usage: ./scripts/record.sh <hf_user>/<dataset> \"<task>\" [episodes]}
TASK=${2:?usage: ./scripts/record.sh <hf_user>/<dataset> \"<task>\" [episodes]}
EPISODES=${3:-10}
# lerobot-record refuses an existing dataset folder unless --resume=true, so add to it automatically
if [ -f "$HOME_DIR/.cache/huggingface/lerobot/$REPO_ID/meta/info.json" ] && [ -z "${RESUME:-}" ]; then
  echo "--- $REPO_ID exists: adding episodes to it (RESUME=true)"; RESUME=true
fi
free_arm
check_cameras
echo "--- recording $EPISODES episode(s) of ${EPISODE_S:-30}s (+${RESET_S:-15}s reset) into $REPO_ID"
echo "    follower $FOLLOWER_TYPE on $FOLLOWER_PORT, leader on $LEADER_PORT. Ctrl-C stops and keeps finished episodes."
docker compose run --rm teleop lerobot-record \
  --robot.type="$FOLLOWER_TYPE" --robot.port="$FOLLOWER_PORT" --robot.id="$FOLLOWER_ID" \
  --robot.max_relative_target="$MAX_STEP_DEG" \
  --robot.cameras="$REC_CAMERAS" \
  --teleop.type="$LEADER_TYPE" --teleop.port="$LEADER_PORT" --teleop.id="$LEADER_ID" \
  --dataset.repo_id="$REPO_ID" --dataset.single_task="$TASK" \
  --dataset.num_episodes="$EPISODES" --dataset.episode_time_s="${EPISODE_S:-30}" \
  --dataset.reset_time_s="${RESET_S:-15}" --dataset.fps="$REC_FPS" \
  --dataset.push_to_hub="${PUSH:-false}" --dataset.no_stamp=true --resume="${RESUME:-false}"
echo "--- saved to ~/.cache/huggingface/lerobot/$REPO_ID"
echo "    replay:    ./scripts/replay.sh $REPO_ID 0"
echo "    visualize: ./scripts/viz.sh $REPO_ID 0"
