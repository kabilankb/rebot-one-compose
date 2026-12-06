#!/usr/bin/env bash
# Ask every RobStride motor (IDs 1-7) for its device ID. A powered, wired motor answers with
# CAN id 0x0000<id>FE. Runs inside the container (has can-utils), so nothing to install on the host.
#   ./scripts/ping_motors.sh [iface]
IF=${1:-can0}
docker compose exec -T teleop sh -c "
  (timeout 2 candump -t d $IF > /tmp/ping.txt &) ; sleep 0.3
  for i in 1 2 3 4 5 6 7; do cansend $IF 0000FD0\$i#0000000000000000; sleep 0.05; done
  sleep 1.8
  for i in 1 2 3 4 5 6 7; do
    if grep -q \"00000\${i}FE\" /tmp/ping.txt 2>/dev/null; then echo \"motor \$i: OK\"; else echo \"motor \$i: no reply\"; fi
  done"
