#!/usr/bin/env bash
# Live, interactive Ariadne demo: Gazebo + Nav2 + Ariadne, driven from a browser at http://127.0.0.1:8765
#   demo.sh <mission> [out_dir]      tunnel | reactor | mine | metro
#   DEMO_AUTO=1  presses the buttons by itself (repeatable run)     DEMO_FRAMES=1  also saves the camera frames
# Needs a ROS 2 Jazzy + Nav2 + Gazebo Harmonic environment with ariadne_ros built: docs/MACOS.md.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
M=${1:-tunnel}; OUT=${2:-/tmp/ariadne_demo/$M}
case $M in  # seed, world, room to drive (m), safety limit (m), scripted buttons
  tunnel)  A="23 service_tunnel 34 3.0"; S='[{"at_m":13,"do":"spoof_on"},{"at_m":30,"do":"cut"},{"at_m":30,"in_mode":"HOLD_SAFE","after_s":1,"do":"spoof_off"},{"at_m":30,"in_mode":"HOLD_SAFE","after_s":5,"do":"finish"}]' ;;
  reactor) A="3 reactor_building 26 3.0"; S='[{"at_m":20,"do":"cut"},{"at_m":20,"in_mode":"HOLD_SAFE","after_s":4,"do":"finish"}]' ;;
  mine)    A="9 mine_collapse 26 3.0"; S='[{"at_m":20,"do":"cut"},{"at_m":20,"in_mode":"RETURNING","after_s":18,"do":"restore"},{"at_m":20,"in_mode":"NOMINAL","after_s":6,"do":"finish"}]' ;;
  metro)   A="1 flooded_metro 30 3.0"; S='[{"at_m":25,"do":"cut"},{"at_m":25,"in_mode":"HOLD_SAFE","after_s":4,"do":"finish"}]' ;;
  *) echo "missions: tunnel reactor mine metro"; exit 2 ;;
esac
if pgrep -f "gz sim -s" > /dev/null; then echo "Gazebo is already running on this computer: one mission at a time"; exit 3; fi
set -- $A
export E2E_NAV2=1 E2E_GZ_CAMS=1 E2E_HD=1 E2E_SHOWCASE=1 E2E_FRAME_DT=0.08 E2E_NODES="$HERE/demo_nodes.py" DEMO_LIMIT=$4
export E2E_FRAMES=console E2E_SPOOF=1 E2E_TIMEOUT=${E2E_TIMEOUT:-1800} DEMO_SCRIPT="[]"
[ -n "${DEMO_FRAMES:-}" ] && export E2E_FRAMES=1
[ -n "${DEMO_AUTO:-}" ] && export DEMO_SCRIPT="$S"
rm -f "$OUT/result.json"
echo "Starting. Open http://127.0.0.1:8765 in about 15 s. Ctrl-C ends the demo."
exec bash "$HERE/../gazebo_e2e/run_e2e.sh" "$OUT" "$1" "$2" "$3" "$4"
