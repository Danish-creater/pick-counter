#!/bin/bash
cd "$(dirname "$0")" || exit 1
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
python -c "import flask, ultralytics" 2>/dev/null || pip install -r requirements.txt || exit 1
(sleep 20; open http://127.0.0.1:5050) &
python live_app.py --port 5050
