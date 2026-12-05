#!/usr/bin/env bash
# No hardware needed: rendered test scene (checks the whole pipeline). Extra args go to main.py,
# e.g.  ./run_synthetic.sh --headless --duration 60
cd "$(dirname "$0")"
PY=.venv/bin/python
[ -x "$PY" ] || PY=../.venv/bin/python
[ -x "$PY" ] || { echo "No virtualenv found. Run: bash setup_ubuntu.sh"; exit 1; }
export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-xcb}"
exec "$PY" main.py --source synthetic "$@"
