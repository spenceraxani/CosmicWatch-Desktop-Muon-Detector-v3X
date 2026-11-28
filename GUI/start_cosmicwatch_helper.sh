#!/bin/sh
# Start the CosmicWatch helper on Linux (USB recording in browsers without Web Serial).
# Run it from a terminal:  ./start_cosmicwatch_helper.sh   Leave it running; Ctrl+C stops it.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
  echo "Python 3 is needed (e.g.  sudo apt install python3)."; exit 1
fi
if ! python3 -c "import serial" 2>/dev/null; then
  echo "pyserial is needed. Install it with your package manager, for example:"
  echo "    sudo apt install python3-serial      (Debian, Ubuntu, Raspberry Pi OS)"
  echo "    sudo dnf install python3-pyserial    (Fedora)"
  echo "    sudo pacman -S python-pyserial       (Arch)"
  echo "or:  python3 -m pip install --user pyserial"
  exit 1
fi
if ! id -nG | grep -qwE 'dialout|uucp'; then
  echo "Note: you are not in the 'dialout' group, so the detector's port may not open."
  echo "      Fix once with:  sudo usermod -aG dialout \$USER   then log out and back in."
  echo
fi
exec python3 cosmicwatch_helper.py "$@"
