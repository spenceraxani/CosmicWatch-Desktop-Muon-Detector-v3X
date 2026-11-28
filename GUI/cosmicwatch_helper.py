#!/usr/bin/env python3
"""CosmicWatch helper: lets the CosmicWatch Observatory page record from a detector in any
browser (Safari, Firefox, ...), not only Chrome/Edge.

Browsers other than Chrome and Edge cannot open USB serial ports. This program does that
for them: it reads the detector's serial port and passes the data to the page over a local
connection (http://127.0.0.1:8765). Nothing is reachable from other computers.

Run it, leave it running while you record, then in the page pick the port marked "helper":

    python3 cosmicwatch_helper.py            (installs pyserial itself the first time)

or double-click the launcher for your system: "Start CosmicWatch Helper.command" (macOS),
"Start CosmicWatch Helper (Windows).bat" or start_cosmicwatch_helper.sh (Linux).

It also saves recordings: the page sends the data here and it is written to the Data
folder next to this file (Data/CW_data_<date>_<time>.txt), as GUI.py does.

Options: --port N     local port (default 8765)
         --data DIR    folder for recordings (default: Data next to this file)
         --also PATH   also list this serial device (if it is not detected)
"""
import argparse
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    # First run: install pyserial for this user, then carry on.
    import subprocess
    print("Installing pyserial (needed once)...")
    subprocess.call([sys.executable, "-m", "pip", "install", "--user", "-q", "pyserial"])
    import site
    import importlib
    importlib.invalidate_caches()
    if site.getusersitepackages() not in sys.path:
        sys.path.append(site.getusersitepackages())
    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        print("\nCould not install pyserial. Install it yourself, then run this again:\n\n"
              "    python3 -m pip install --user pyserial\n"
              "    (Linux: sudo apt install python3-serial   Windows: py -m pip install pyserial)\n")
        sys.exit(1)

VERSION = "1.1"
BAUD = 115200
PICO_VID = 0x2E8A  # Raspberry Pi

# One recording at a time: a new stream closes the previous one (a port opens only once).
current = {"serial": None, "lock": threading.Lock()}
extra_ports = []
data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data")
SAFE_NAME = re.compile(r"^[\w.\- ]+\.txt$")
saving = set()


def ports():
    out = []
    for p in list_ports.comports():
        if p.device.startswith("/dev/cu.Bluetooth") or "debug-console" in p.device:
            continue
        name = p.description if p.description and p.description != "n/a" else p.device
        if p.vid == PICO_VID:
            name = f"Raspberry Pi Pico ({p.device})"
        out.append({"path": p.device, "description": name, "pico": p.vid == PICO_VID})
    for path in extra_ports:
        out.append({"path": path, "description": path, "pico": False})
    out.sort(key=lambda d: (not d["pico"], d["path"]))
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"CosmicWatchHelper/{VERSION}"

    def log_message(self, fmt, *args):  # keep the window quiet
        pass

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Cache-Control", "no-store")

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.send_header("Access-Control-Allow-Methods", "GET")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.cors()
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/":
            self.send_json({"app": "cosmicwatch-helper", "version": VERSION, "data_dir": data_dir})
        elif url.path == "/ports":
            self.send_json(ports())
        elif url.path == "/stream":
            path = parse_qs(url.query).get("path", [""])[0]
            self.stream(path)
        elif url.path == "/events":
            path = parse_qs(url.query).get("path", [""])[0]
            self.stream(path, events=True)
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        url = urlparse(self.path)
        if url.path != "/save":
            self.send_json({"error": "not found"}, 404)
            return
        name = os.path.basename(parse_qs(url.query).get("name", [""])[0])
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else b""
        if not SAFE_NAME.match(name):
            self.send_json({"error": "bad file name"}, 400)
            return
        try:
            os.makedirs(data_dir, exist_ok=True)
            target = os.path.join(data_dir, name)
            with open(target, "ab") as f:
                f.write(body)
        except OSError as err:
            self.send_json({"error": str(err)}, 500)
            print(f"  ! could not save {name}: {err}")
            return
        if name not in saving:
            saving.add(name)
            print(f"  > saving to {target}")
        self.send_json({"path": target, "bytes": len(body)})

    def stream(self, path, events=False):
        """Serial data to the page. events=True: server-sent events, one message per line
        (delivered immediately by every browser); otherwise a plain chunked text stream."""
        with current["lock"]:
            old = current["serial"]
            if old is not None:
                try:
                    old.close()
                except Exception:
                    pass
                current["serial"] = None
                time.sleep(0.2)
            try:
                ser = serial.Serial(path, BAUD, timeout=0.2)
                ser.reset_input_buffer()  # drop data left over from before
            except Exception as err:
                self.send_json({"error": f"Could not open {path}: {err}"}, 409)
                print(f"  ! could not open {path}: {err}")
                if sys.platform.startswith("linux") and "ermission" in str(err):
                    print("    On Linux, serial ports need the 'dialout' group (Arch: 'uucp'). Run once:\n"
                          "        sudo usermod -aG dialout $USER\n"
                          "    then log out and back in.")
                return
            current["serial"] = ser
        print(f"  > recording from {path}")
        self.send_response(200)
        self.cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8" if events else "text/plain; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        def send(data):
            self.wfile.write(b"%X\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        pending = b""
        last_sent = time.time()
        try:
            if events:
                send(b": connected\n\n")
            while current["serial"] is ser:
                data = ser.read(ser.in_waiting or 1)
                if events:
                    if data:
                        pending += data
                        *lines, pending = pending.split(b"\n")
                        out = b"".join(b"data: " + ln.rstrip(b"\r") + b"\n\n" for ln in lines)
                        if out:
                            send(out)
                            last_sent = time.time()
                    if time.time() - last_sent > 15:
                        send(b": keep-alive\n\n")  # so the connection is not dropped when quiet
                        last_sent = time.time()
                elif data:
                    send(data)
        except (BrokenPipeError, ConnectionResetError, OSError, serial.SerialException):
            pass
        finally:
            with current["lock"]:
                if current["serial"] is ser:
                    current["serial"] = None
            try:
                ser.close()
            except Exception:
                pass
            try:
                self.wfile.write(b"0\r\n\r\n")
            except Exception:
                pass
            self.close_connection = True
            print(f"  < stopped {path}")


def main():
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description="CosmicWatch helper (USB serial for any browser)")
    ap.add_argument("--port", type=int, default=8765, help="local port (default 8765)")
    ap.add_argument("--also", action="append", default=[], metavar="PATH", help="also list this serial device")
    ap.add_argument("--data", default=None, metavar="DIR", help="folder for recordings (default: Data next to this file)")
    args = ap.parse_args()
    extra_ports.extend(args.also)
    global data_dir
    if args.data:
        data_dir = os.path.abspath(os.path.expanduser(args.data))
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError as err:
        print(f"Could not start on port {args.port}: {err}\n(Is the helper already running?)")
        sys.exit(1)
    httpd.daemon_threads = True
    print(f"CosmicWatch helper {VERSION} is running (http://127.0.0.1:{args.port}).")
    print(f"Recordings are saved in {data_dir}")
    print("Leave this window open while recording. Press Ctrl+C to stop.\n")
    found = ports()
    if found:
        print("Serial ports:")
        for p in found:
            print(f"  {p['description']}")
    else:
        print("No serial ports found yet; plug in the detector, then refresh the page's port list.")
    print()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
