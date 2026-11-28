#!/bin/bash
# Double-click to start the CosmicWatch helper (USB recording in Safari or Firefox).
# Leave the window open while recording; close it (or press Ctrl+C) to stop.
cd "$(dirname "$0")"
if ! python3 -c "import serial" 2>/dev/null; then
  echo "Installing pyserial (needed once)..."
  python3 -m pip install --user pyserial || { echo; echo "Could not install pyserial. Run:  pip3 install pyserial"; read -r -p "Press Enter to close."; exit 1; }
fi
python3 cosmicwatch_helper.py
read -r -p "Press Enter to close."
