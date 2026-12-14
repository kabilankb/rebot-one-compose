#!/usr/bin/env bash
# Build and install the CH340/CH341 USB-serial driver (ch341.ko) for kernels that don't include it,
# for example the 6.8 Tegra kernel on Jetson AGX Thor. The reBot Arm 102 leader's CH340 (1a86:7523)
# then shows up as /dev/ttyUSB0. Needs the kernel headers (/lib/modules/$(uname -r)/build) and sudo.
set -euo pipefail
K=$(uname -r)
if modinfo ch341 >/dev/null 2>&1; then echo "ch341 is already available: sudo modprobe ch341"; exit 0; fi
[ -d "/lib/modules/$K/build" ] || { echo "no kernel headers at /lib/modules/$K/build"; exit 1; }
V=$(echo "$K" | grep -oE '^[0-9]+\.[0-9]+(\.[0-9]+)?')
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
curl -fsSL -o "$W/ch341.c" "https://git.kernel.org/pub/scm/linux/kernel/git/stable/linux.git/plain/drivers/usb/serial/ch341.c?h=v$V"
echo "obj-m += ch341.o" > "$W/Makefile"
make -s -C "/lib/modules/$K/build" M="$W" modules
sudo install -D -m 0644 "$W/ch341.ko" "/lib/modules/$K/updates/ch341.ko"
sudo depmod -a
sudo modprobe ch341
sleep 1
ls /dev/ttyUSB* 2>/dev/null || echo "driver loaded; replug the leader if /dev/ttyUSB* doesn't appear"
