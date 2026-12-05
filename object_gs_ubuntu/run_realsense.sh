#!/usr/bin/env bash
# Real-time 3DGS + ArUco marker with a RealSense (fixed camera). Extra args go to main.py.
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || PY=../.venv/bin/python
[ -x "$PY" ] || { echo "No virtualenv found. Run: bash setup_ubuntu.sh"; exit 1; }
# OpenCV windows (Qt) do not work on native Wayland; force X11/XWayland
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec "$PY" main.py --source realsense "$@"
