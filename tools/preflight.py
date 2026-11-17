import argparse
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_DIR))

DEPTHAI_VERSION = "3.12.0"
MIN_PYTHON = (3, 10)
WARN_FREE_GB = 20
FAIL_FREE_GB = 2
ALL_SENSORS_MB_PER_S = 9.0
BROADCAST_WAIT_S = 5.0
DISCOVER_TRIES = 3
DISCOVER_WAIT_S = 1.0
PING_TIMEOUT_S = 1
LINK_LOCAL = "169.254."
OAK_HINT = ("check PoE power and the cable, that the PC Ethernet port has a 169.254.x.x address, that OAK Viewer "
            "is closed, and the firewall (UDP 11491, TCP 11490)")
MID40_HINT = ("check power and the cable, that the PC Ethernet port has the static address from the config "
              "(mask 255.255.255.0), and that the firewall (Norton) lets python receive UDP")
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


# Every check ends in one or more lines of PASS, WARN or FAIL. A check that throws becomes a
# FAIL line, so this script always runs to the end.
class Report:
    def __init__(self):
        self.counts = {PASS: 0, WARN: 0, FAIL: 0}

    def add(self, level, name, text):
        self.counts[level] += 1
        print(f"{level}  {name}: {text}")

    def run(self, name, check, *args):
        try:
            return check(self, *args)
        except Exception as e:
            self.add(FAIL, name, f"the check itself failed ({type(e).__name__}: {e})")
            return None


def checkPython(report):
    version = ".".join(str(v) for v in sys.version_info[:3])
    ok = sys.version_info[:2] >= MIN_PYTHON
    report.add(PASS if ok else FAIL, "python", version if ok else f"{version}, need {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer")
    if sys.prefix == sys.base_prefix:
        report.add(FAIL, "venv", "not active. Run .venv\\Scripts\\Activate.ps1 first, or start this with "
                                 ".venv\\Scripts\\python.exe")
    elif Path(sys.prefix).resolve() != (REPO_DIR / ".venv").resolve():
        report.add(WARN, "venv", f"active, but it is {sys.prefix}, not this repo's .venv")
    else:
        report.add(PASS, "venv", f"active ({sys.prefix})")


def checkPackages(report):
    try:
        import depthai
        same = depthai.__version__ == DEPTHAI_VERSION
        report.add(PASS if same else WARN, "depthai",
                   depthai.__version__ if same else f"{depthai.__version__}, the surveys ran on {DEPTHAI_VERSION}")
    except Exception as e:
        report.add(FAIL, "depthai", f"does not import ({e}). Run python -m pip install -r requirements.txt")
    try:
        import cv2
        import numpy
        report.add(PASS, "numpy and opencv", f"{numpy.__version__} and {cv2.__version__}")
    except Exception as e:
        report.add(FAIL, "numpy and opencv", f"do not import ({e}). Run python -m pip install -r requirements.txt")


def checkConfig(report):
    from mobius.config import LOCAL_PATH, loadConfig
    try:
        config = loadConfig()
        report.add(PASS, "config", "default.json + local.json" if LOCAL_PATH.exists() else "default.json (no config/local.json)")
    except Exception as e:
        report.add(FAIL, "config", f"config/local.json could not be read ({e}). Checking with the defaults instead")
        config = loadConfig(localPath=None)
    return config


def inOneDrive(path):
    roots = [os.environ.get(name) for name in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")]
    resolved = path.resolve()
    for root in roots:
        if root and Path(root).resolve() in (resolved, *resolved.parents):
            return True
    return any("onedrive" in part.lower() for part in resolved.parts)


def checkRecordings(report, config):
    from mobius.config import recordingsDir
    folder = recordingsDir(config)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / f"preflight_{os.getpid()}.tmp"
        probe.write_bytes(b"ok")
        probe.unlink()
    except Exception as e:
        report.add(FAIL, "recordingsDir", f"{folder} can't be written ({e}). Set recordingsDir in config/local.json")
        return
    report.add(PASS, "recordingsDir", f"{folder} is writable")
    freeGb = shutil.disk_usage(folder).free / 1e9
    minutes = freeGb * 1000 / ALL_SENSORS_MB_PER_S / 60
    level = FAIL if freeGb < FAIL_FREE_GB else (WARN if freeGb < WARN_FREE_GB else PASS)
    report.add(level, "disk space", f"{freeGb:.0f} GB free there, about {minutes:.0f} minutes of all three sensors recording")
    if inOneDrive(folder):
        report.add(WARN, "OneDrive", f"{folder} is inside a OneDrive folder, which will try to upload every recording. "
                                     "Set recordingsDir in config/local.json to a folder outside it")
    else:
        report.add(PASS, "OneDrive", "recordingsDir is not in a OneDrive folder")


# Addresses from the socket library, plus whatever ipconfig shows on Windows: an adapter
# with a self-assigned 169.254 address is not always in the first list.
def localAddresses():
    found = set()
    try:
        found.update(socket.gethostbyname_ex(socket.gethostname())[2])
    except OSError:
        pass
    disconnected = []
    if platform.system() == "Windows":
        try:
            text = subprocess.run(["ipconfig"], capture_output=True, text=True, timeout=10).stdout
            adapter = None
            for line in text.splitlines():
                if line and not line.startswith(" ") and line.rstrip().endswith(":"):
                    adapter = line.rstrip(" :").split("adapter ")[-1]
                elif "IPv4" in line:
                    found.update(re.findall(r"\d+\.\d+\.\d+\.\d+", line))
                elif "Media disconnected" in line and adapter and "*" not in adapter:
                    disconnected.append(adapter)
        except Exception:
            pass
    return sorted(a for a in found if not a.startswith("127.")), disconnected


def checkNetwork(report, config, sensors):
    addresses, disconnected = localAddresses()
    unplugged = f" Adapters with no cable or no link: {', '.join(disconnected)}." if disconnected else ""
    report.add(PASS if addresses else FAIL, "IPv4 addresses", ", ".join(addresses) or "none found")
    if {"oakt", "oak4"} & set(sensors):
        linkLocal = [a for a in addresses if a.startswith(LINK_LOCAL)]
        if linkLocal:
            report.add(PASS, "OAK network", f"this PC has {', '.join(linkLocal)}")
        else:
            report.add(FAIL, "OAK network", "no 169.254.x.x address, the OAK cameras need one. Plug the cable in and "
                                            "wait a minute (an unplugged port has no address), or give the port "
                                            f"169.254.1.10 / 255.255.0.0.{unplugged}")
    if "mid40" in sensors:
        hostIp, sensorIp = config["mid40"]["hostIp"], config["mid40"]["sensorIp"]
        subnet = sensorIp.rsplit(".", 1)[0] + "."
        sameSubnet = [a for a in addresses if a.startswith(subnet)]
        if hostIp in addresses:
            report.add(PASS, "Mid-40 network", f"this PC has {hostIp}, the host address in the config")
        elif sameSubnet:
            report.add(WARN, "Mid-40 network", f"this PC has {sameSubnet[0]} on the sensor's subnet, but the config says "
                                               f"hostIp {hostIp}. Set mid40.hostIp in config/local.json or pass "
                                               f"--hostIp {sameSubnet[0]}")
        else:
            report.add(FAIL, "Mid-40 network", f"no address on {subnet}x. Give the Ethernet port the static address "
                                               f"{hostIp} / 255.255.255.0.{unplugged}")


def ping(ip):
    if platform.system() == "Windows":
        command = ["ping", "-n", "1", "-w", str(PING_TIMEOUT_S * 1000), ip]
    else:
        command = ["ping", "-c", "1", "-W", str(PING_TIMEOUT_S), ip]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=PING_TIMEOUT_S + 5)
    except Exception:
        return False
    return result.returncode == 0 and "ttl=" in result.stdout.lower()


def shortName(value):
    return str(value).split(".")[-1]


# What depthai's own discovery sees, asked a few times because a camera that was just
# plugged in can take a moment to show up.
def discoverOaks(wanted):
    import depthai as dai
    found = []
    for attempt in range(DISCOVER_TRIES):
        found = dai.Device.getAllAvailableDevices()
        if wanted(found):
            break
        if attempt < DISCOVER_TRIES - 1:
            time.sleep(DISCOVER_WAIT_S)
    return found


def checkOakt(report, config):
    ip = config["oakt"]["ip"]
    found = discoverOaks(lambda devices: any(d.name == ip for d in devices))
    here = [d for d in found if d.name == ip]
    others = [d.name for d in found if d.name != ip and "RVC4" not in shortName(d.platform)]
    if here:
        report.add(PASS, "OAK-T", f"found at {ip} ({shortName(here[0].platform)}, {shortName(here[0].state)})")
    elif ping(ip):
        report.add(WARN, "OAK-T", f"{ip} answers ping but depthai does not list it. Close OAK Viewer and anything "
                                  "else connected to the camera, then run this again")
    elif others:
        report.add(FAIL, "OAK-T", f"nothing at {ip}, but depthai sees a camera at {', '.join(others)}. "
                                  "Set oakt.ip in config/local.json or pass --ip")
    else:
        report.add(FAIL, "OAK-T", f"no answer at {ip}: {OAK_HINT}")


def checkOak4(report, config):
    import depthai as dai
    from mobius.sources import oak4
    found = discoverOaks(lambda devices: any(d.platform == dai.XLinkPlatform.X_LINK_RVC4 for d in devices))
    rvc4 = [d for d in found if d.platform == dai.XLinkPlatform.X_LINK_RVC4]
    ip = config["oak4"]["ip"]
    if not rvc4:
        report.add(FAIL, "OAK 4", f"not found by discovery: {OAK_HINT}. If 'oakctl list' shows the camera, "
                                  "peripheral mode is off on it")
    elif ip and ip != rvc4[0].name:
        report.add(WARN, "OAK 4", f"found at {rvc4[0].name}, but the config says oak4.ip {ip}. Its address changes, "
                                  "set oak4.ip back to null")
    else:
        report.add(PASS, "OAK 4", f"found by discovery at {rvc4[0].name} ({shortName(rvc4[0].state)})")

    paths = oak4.localModels(config["oak4"])
    loaded = []
    for path in paths:
        try:
            width, height = dai.NNArchive(str(path)).getInputSize()
            loaded.append(f"{path.name} ({width}x{height})")
        except Exception:
            pass
    if loaded:
        report.add(PASS, "OAK 4 model", ", ".join(loaded))
    else:
        report.add(WARN, "OAK 4 model", "no model archive on this PC that loads. Run python tools/run_oak4.py --fetchModel "
                                        "while online, or the OAK 4 records without person detections")


def checkMid40(report, config, waitS):
    from mobius.sources import mid40
    port = mid40.PORTS["broadcast"]
    try:
        heard = mid40.discover(port, threading.Event(), timeout=waitS)
    except RuntimeError as e:
        report.add(FAIL, "Mid-40", str(e))
        return
    if heard is None:
        report.add(FAIL, "Mid-40", f"no broadcast heard on UDP {port} in {waitS:.0f} s: {MID40_HINT}")
    elif heard["ip"] != config["mid40"]["sensorIp"]:
        report.add(WARN, "Mid-40", f"heard a {heard['deviceType']} at {heard['ip']}, but the config says sensorIp "
                                   f"{config['mid40']['sensorIp']}. Set mid40.sensorIp in config/local.json or run with --discover")
    else:
        report.add(PASS, "Mid-40", f"heard the {heard['deviceType']} at {heard['ip']} (broadcast code {heard['broadcastCode']})")


def main():
    ap = argparse.ArgumentParser(description="Checks to run before touching a sensor. One PASS, WARN or FAIL line each.")
    ap.add_argument("--oakt", action="store_true", help="check only the OAK-T")
    ap.add_argument("--oak4", action="store_true", help="check only the OAK 4")
    ap.add_argument("--mid40", action="store_true", help="check only the Mid-40")
    ap.add_argument("--noSensors", action="store_true", help="only the PC checks: python, packages, config, disk")
    ap.add_argument("--wait", type=float, default=BROADCAST_WAIT_S, help="seconds to listen for the Mid-40 broadcast")
    args = ap.parse_args()
    chosen = [name for name in ("oakt", "oak4", "mid40") if getattr(args, name)]
    sensors = [] if args.noSensors else (chosen or ["oakt", "oak4", "mid40"])

    report = Report()
    report.run("python", checkPython)
    report.run("packages", checkPackages)
    config = report.run("config", checkConfig)
    if config is not None:
        report.run("recordingsDir", checkRecordings, config)
        if sensors:
            report.run("network", checkNetwork, config, sensors)
        if "oakt" in sensors:
            report.run("OAK-T", checkOakt, config)
        if "oak4" in sensors:
            report.run("OAK 4", checkOak4, config)
        if "mid40" in sensors:
            report.run("Mid-40", checkMid40, config, args.wait)
    c = report.counts
    print(f"\n{c[PASS]} passed, {c[WARN]} warnings, {c[FAIL]} failed")
    sys.exit(1 if c[FAIL] else 0)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nstopped")
        sys.exit(1)
