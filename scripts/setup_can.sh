#!/usr/bin/env bash
# Bring up the socketcan interface for the B601-RS (RobStride motors, classic CAN 1 Mbit/s).
# Usage: sudo ./scripts/setup_can.sh [iface] [bitrate]
set -euo pipefail
IF=${1:-can0}; BR=${2:-1000000}
ip link set "$IF" down 2>/dev/null || true
ip link set "$IF" type can bitrate "$BR" restart-ms 100
ip link set "$IF" up
ip -details link show "$IF" | sed -n '1p;3,4p'
