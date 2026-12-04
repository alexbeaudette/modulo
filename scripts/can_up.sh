#!/usr/bin/env bash
# Bring up the Hunter's CAN bus (500 kbit/s) on the PCAN-USB adapter.
#   ./scripts/can_up.sh          # can1
#   ./scripts/can_up.sh can0     # laptop override
set -euo pipefail
IFACE="${1:-can1}"

if ! ip link show "$IFACE" &>/dev/null; then
  echo "No $IFACE. Is the PCAN-USB adapter plugged in? CAN interfaces present:"
  ip -br link | grep -i can || echo "  (none)"
  exit 1
fi
sudo ip link set "$IFACE" down 2>/dev/null || true
sudo ip link set "$IFACE" up type can bitrate 500000
ip -br link show "$IFACE"
echo "With the Hunter powered on, 'candump $IFACE' should show frames 0x211, 0x221, ..."
echo "NO-CARRIER or no frames: wrong bitrate, or the Hunter is off."
