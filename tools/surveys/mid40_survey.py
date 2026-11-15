import argparse
import csv
import json
import socket
import struct
import time
import zlib
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

IP = None
HOST_IP = None
SECONDS = 30
SAVE_EVERY = 1.0
FRAME_TIME = 0.1
INTEGRATE = 1.0
VIEW_SIZE = 600
VIEW_HALF_DEG = 20.0
FOV_HALF_DEG = 19.2
RETRO_REFL = 150
BROADCAST_PORT = 55000
SENSOR_PORT = 65000
CMD_PORT = 56001
DATA_PORT = 57001
IMU_PORT = 58001
RANGE_BINS = np.arange(0.0, 300.1, 0.1)
TARGET_SIZE_M = 0.25
TARGET_RANGES_M = [5, 10, 25, 50, 100, 200]
JUMP_NS = 1e9
OUT_ROOT = Path(__file__).resolve().parents[2] / "data" / "surveys"

WHAT = {
    "point_cloud": "x, y, z (mm) plus reflectivity 0-255 for every laser shot, the real measurement",
    "status": "sensor health from the 1 Hz heartbeat: work state, temperature, voltage, motor, window, fan",
    "imu": "gyroscope (rad/s) and accelerometer (g), only sent by Livox models that have an IMU",
}

DEVICE_TYPES = {0: "Hub", 1: "Mid-40", 2: "Tele-15", 3: "Horizon", 6: "Mid-70", 7: "Avia"}
NO_IMU = ("Mid-40", "Mid-70")
WORK_STATES = {0: "Initializing", 1: "Normal", 2: "Power-Saving", 3: "Standby", 4: "Error"}
TIME_TYPES = {0: "no sync, ns since power-on", 1: "PTP", 3: "GPS (UTC)", 4: "PPS"}
STATUS_BITS = [("temp", 0, 3), ("volt", 2, 3), ("motor", 4, 3), ("dirty", 6, 3), ("firmware", 8, 1),
               ("pps", 9, 1), ("device", 10, 1), ("fan", 11, 1), ("selfHeat", 12, 1), ("ptp", 13, 1),
               ("timeSync", 14, 7), ("system", 30, 3)]

XYZ = [("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("refl", "u1")]
SPH = [("depth", "<u4"), ("theta", "<u2"), ("phi", "<u2"), ("refl", "u1")]
POINT_TYPES = {
    0: ("Cartesian, single return", np.dtype(XYZ)),
    1: ("spherical, single return", np.dtype(SPH)),
    2: ("Cartesian + tag, single return", np.dtype(XYZ + [("tag", "u1")])),
    3: ("spherical + tag, single return", np.dtype(SPH + [("tag", "u1")])),
}
IMU_TYPE = 6
PACKET_HEAD = struct.Struct("<BBBBIBB8s")


def crc16(data):
    crc = 0x4C49
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0x8408 if crc & 1 else crc >> 1
    return crc


def crc32(data):
    return zlib.crc32(data, 0x564F580A)


def packFrame(cmdSet, cmdId, payload=b"", seq=0):
    head = struct.pack("<BBHBH", 0xAA, 1, 15 + len(payload), 0, seq)
    body = head + struct.pack("<H", crc16(head)) + bytes([cmdSet, cmdId]) + payload
    return body + struct.pack("<I", crc32(body))


def parseFrame(buf):
    if len(buf) < 15 or buf[0] != 0xAA:
        return None
    length = struct.unpack_from("<H", buf, 2)[0]
    if length < 15 or length > len(buf):
        return None
    if struct.unpack_from("<H", buf, 7)[0] != crc16(buf[:7]):
        return None
    if struct.unpack_from("<I", buf, length - 4)[0] != crc32(buf[:length - 4]):
        return None
    return {"type": buf[4], "seq": struct.unpack_from("<H", buf, 5)[0], "set": buf[9], "id": buf[10],
            "data": bytes(buf[11:length - 4])}


def decodeStatus(code):
    return {name: (code >> shift) & mask for name, shift, mask in STATUS_BITS}


def timeNs(raw, tsType):
    if tsType == 3:
        return raw[3] * 3_600_000_000_000 + struct.unpack_from("<I", raw, 4)[0] * 1000
    return int.from_bytes(raw, "little")


def openSocket(hostIp, port, bufBytes=0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    if bufBytes:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, bufBytes)
    s.bind((hostIp, port))
    s.setblocking(False)
    return s


def discover(timeout=6.0):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("", BROADCAST_PORT))
    except OSError as e:
        s.close()
        print(f"could not listen on UDP {BROADCAST_PORT}: {e}")
        print("close Livox Viewer first, it holds that port")
        return None
    s.settimeout(0.5)
    tEnd = time.monotonic() + timeout
    try:
        while time.monotonic() < tEnd:
            try:
                buf, addr = s.recvfrom(2048)
            except OSError:
                continue
            f = parseFrame(buf)
            if f and f["set"] == 0 and f["id"] == 0 and len(f["data"]) >= 17:
                code = f["data"][:16].split(b"\0")[0].decode(errors="replace")
                return {"ip": addr[0], "broadcastCode": code,
                        "deviceType": DEVICE_TYPES.get(f["data"][16], f"unknown ({f['data'][16]})")}
    finally:
        s.close()
    return None


def findHostIp(sensorIp):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((sensorIp, SENSOR_PORT))
        return s.getsockname()[0]
    finally:
        s.close()


class Sensor:
    def __init__(self, sensorIp, hostIp):
        self.addr = (sensorIp, SENSOR_PORT)
        self.seq = 0
        self.tBeat = 0.0
        self.pushed = []
        self.cmd = openSocket(hostIp, CMD_PORT)
        self.data = openSocket(hostIp, DATA_PORT, 8 << 20)
        self.imu = openSocket(hostIp, IMU_PORT)

    def send(self, cmdSet, cmdId, payload=b""):
        self.seq = (self.seq + 1) & 0xFFFF
        self.cmd.sendto(packFrame(cmdSet, cmdId, payload, self.seq), self.addr)

    def beat(self):
        now = time.monotonic()
        if now - self.tBeat >= 1.0:
            self.tBeat = now
            self.send(0, 3)

    def poll(self):
        frames = []
        while True:
            try:
                buf, _ = self.cmd.recvfrom(2048)
            except BlockingIOError:
                break
            except ConnectionResetError:
                continue
            except OSError:
                break
            f = parseFrame(buf)
            if f:
                frames.append(f)
        return frames

    def ask(self, cmdSet, cmdId, payload=b"", timeout=1.0, keepAlive=True):
        self.send(cmdSet, cmdId, payload)
        tEnd = time.monotonic() + timeout
        while time.monotonic() < tEnd:
            for f in self.poll():
                if f["type"] == 1 and f["set"] == cmdSet and f["id"] == cmdId:
                    return f["data"]
                self.pushed.append(f)
            if keepAlive and not (cmdSet == 0 and cmdId == 3):
                self.beat()
            time.sleep(0.005)
        return None

    def close(self):
        for s in (self.cmd, self.data, self.imu):
            s.close()


def handshake(sensor, hostIp):
    ipBytes = socket.inet_aton(hostIp)
    for ports in (struct.pack("<HHH", DATA_PORT, CMD_PORT, IMU_PORT), struct.pack("<HH", DATA_PORT, CMD_PORT)):
        ack = sensor.ask(0, 1, ipBytes + ports, keepAlive=False)
        if ack:
            return ack[0]
    return None


def heartbeat(sensor):
    ack = sensor.ask(0, 3)
    if not ack or len(ack) < 7:
        return None
    ret, state, feature, msg = struct.unpack_from("<BBBI", ack)
    return {"state": state, "feature": feature, "msg": msg}


def waitNormal(sensor, timeout=30.0):
    tEnd = time.monotonic() + timeout
    asked = False
    state = None
    while time.monotonic() < tEnd:
        hb = heartbeat(sensor)
        if hb:
            state = hb["state"]
            if state == 1:
                break
            if state == 4:
                print(f"sensor is in Error state: {decodeStatus(hb['msg'])}")
                break
            if state == 0:
                print(f"  sensor initializing ({hb['msg']} %)")
            elif not asked:
                print(f"  sensor is in {WORK_STATES.get(state, state)}, switching it to Normal")
                sensor.ask(1, 0, b"\x01")
                asked = True
        time.sleep(1.0)
    return state


def probe(sensor, cmdSet, cmdId, fmt, names):
    ack = sensor.ask(cmdSet, cmdId, timeout=0.6)
    if ack is None:
        return "no answer"
    if not ack or ack[0] != 0:
        return f"rejected (retCode {ack[0] if ack else '?'})"
    if len(ack) < struct.calcsize(fmt):
        return f"short answer ({len(ack)} bytes)"
    return dict(zip(names, struct.unpack_from(fmt, ack)[1:]))


def getInventory(sensor, found, hostIp):
    inv = {
        "broadcastCode": found.get("broadcastCode", "unknown (discovery skipped)"),
        "deviceType": found.get("deviceType", "unknown (discovery skipped)"),
        "sensorIp": found["ip"],
        "hostIp": hostIp,
        "ports": f"cmd {CMD_PORT}, data {DATA_PORT}, imu {IMU_PORT}",
        "firmware": "no answer",
        "probes": {},
    }
    ack = sensor.ask(0, 2)
    if ack and len(ack) >= 5:
        inv["firmware"] = f"{ack[1]:02d}.{ack[2]:02d}.{ack[3]:02d}{ack[4]:02d}"

    p = inv["probes"]
    p["extrinsics"] = probe(sensor, 1, 2, "<Bfffiii",
                            ["rollDeg", "pitchDeg", "yawDeg", "xMm", "yMm", "zMm"])
    p["fanState"] = probe(sensor, 1, 5, "<BB", ["on"])
    p["returnMode"] = probe(sensor, 1, 7, "<BB", ["mode"])
    p["imuPushFrequency"] = probe(sensor, 1, 9, "<BB", ["code"])
    ipInfo = probe(sensor, 0, 9, "<BB4s", ["mode", "ip"])
    if isinstance(ipInfo, dict):
        ipInfo = {"mode": "static" if ipInfo["mode"] else "dynamic (DHCP)", "ip": socket.inet_ntoa(ipInfo["ip"])}
    p["ipInfo"] = ipInfo
    return inv


class StreamLog:
    def __init__(self, name):
        self.name = name
        self.count = 0
        self.bytes = 0
        self.tFirst = None
        self.tLast = None
        self.meta = {}
        self.notes = []

    def add(self, nBytes=0, n=1):
        now = time.monotonic()
        if self.tFirst is None:
            self.tFirst = now
        self.tLast = now
        self.count += n
        self.bytes += nBytes

    def summary(self):
        span = (self.tLast - self.tFirst) if self.count > 1 else 0
        s = {"messages": self.count}
        if span > 0:
            s["ratePerSec"] = round((self.count - 1) / span, 2)
            if self.bytes:
                s["mbitPerSec"] = round(self.bytes * 8 / span / 1e6, 2)
        if self.count and self.bytes:
            s["bytesEach"] = int(self.bytes / self.count)
        return s


def toCloud(points, dataType):
    refl = points["refl"].astype(np.float32)
    if dataType in (0, 2):
        xyz = [points[k].astype(np.float32) / 1000 for k in ("x", "y", "z")]
    else:
        d = points["depth"].astype(np.float32) / 1000
        theta = np.radians(points["theta"].astype(np.float32) / 100)
        phi = np.radians(points["phi"].astype(np.float32) / 100)
        xyz = [d * np.sin(theta) * np.cos(phi), d * np.sin(theta) * np.sin(phi), d * np.cos(theta)]
    return np.stack(xyz + [refl], axis=1)


def frontView(cloud, size=VIEW_SIZE):
    img = np.zeros((size, size, 3), np.uint8)
    c = size // 2
    cv2.circle(img, (c, c), int(c * FOV_HALF_DEG / VIEW_HALF_DEG), (70, 70, 70), 1)
    if len(cloud) == 0:
        return img
    x, y, z = cloud[:, 0], cloud[:, 1], cloud[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    az = np.degrees(np.arctan2(y, x))
    el = np.degrees(np.arctan2(z, np.hypot(x, y)))
    u = ((0.5 - az / VIEW_HALF_DEG / 2) * (size - 1)).astype(np.int32)
    v = ((0.5 - el / VIEW_HALF_DEG / 2) * (size - 1)).astype(np.int32)
    ok = (u >= 0) & (u < size) & (v >= 0) & (v < size)
    near, far = np.percentile(r, [1, 99])
    norm = 0.25 + 0.75 * np.clip((far - r) / max(far - near, 1e-3), 0, 1)
    colors = cv2.applyColorMap((norm * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_INFERNO)
    img[v[ok], u[ok]] = colors.reshape(-1, 3)[ok]
    return img


def record(sensor, outDir, args):
    logs = {name: StreamLog(name) for name in WHAT}
    sampleDir = outDir / "samples"
    sampleDir.mkdir(parents=True, exist_ok=True)

    files = {}
    writers = {}

    def openCsv(name, header):
        files[name] = open(outDir / f"{name}.csv", "w", newline="")
        writers[name] = csv.writer(files[name])
        writers[name].writerow(header)

    openCsv("cloud_frames", ["frame", "tDevice", "tHost", "packets", "points", "returns", "returnPct",
                             "nearestM", "farthestM", "meanM", "medianM", "p01M", "p99M", "meanRefl",
                             "maxRefl", "retroPoints", "nearX", "nearY", "nearZ", "statusCode"])
    openCsv("status", ["tHost", "workState", "rainFog", "statusCode"] + [b[0] for b in STATUS_BITS])

    rangeHist = np.zeros(len(RANGE_BINS) - 1, dtype=np.int64)
    reflHist = np.zeros(256, dtype=np.int64)
    scene = {"shots": 0, "returns": 0, "retro": 0, "near": None, "far": None, "offAxis": 0.0}
    statusSeen = set()
    pktTimes = []
    imuRows = []
    pending = []
    recent = deque()
    frame = {"idx": 0, "type": None, "tDevice": None, "status": 0}
    latest = {"returnPct": 0.0, "nearest": None}
    buf = bytearray(2048)
    view = memoryview(buf)
    sampleIdx = 0
    warned = False
    tStart = time.monotonic()
    tFrame = tStart
    tLastSave = tStart
    tView = 0.0
    sensor.pushed.clear()

    def onImu(n, tsNs):
        if n < 18 + 24:
            return
        g = struct.unpack_from("<6f", buf, 18)
        logs["imu"].add(n)
        if "imu" not in writers:
            openCsv("imu", ["tDevice", "gx", "gy", "gz", "ax", "ay", "az"])
        row = [round(tsNs / 1e9, 6), *g]
        imuRows.append(row)
        writers["imu"].writerow(row)

    def onPacket(n):
        if n < 18:
            return
        ver, slot, lidarId, _, status, tsType, dataType, raw = PACKET_HEAD.unpack_from(buf)
        tsNs = timeNs(raw, tsType)
        if dataType == IMU_TYPE:
            onImu(n, tsNs)
            return
        log = logs["point_cloud"]
        if dataType not in POINT_TYPES:
            note = f"data type {dataType} arrived but is not decoded by this script"
            if note not in log.notes:
                log.notes.append(note)
            return
        log.add(n)
        name, dtype = POINT_TYPES[dataType]
        if not log.meta:
            log.meta = {"dataType": f"{dataType} ({name})", "pointBytes": dtype.itemsize,
                        "pointsPerPacket": (n - 18) // dtype.itemsize,
                        "timestampType": f"{tsType} ({TIME_TYPES.get(tsType, 'reserved')})",
                        "packetVersion": ver, "slot": slot, "lidarId": lidarId}
        if frame["tDevice"] is None:
            frame["tDevice"] = tsNs
        frame["type"] = dataType
        frame["status"] = status
        statusSeen.add(status)
        pktTimes.append(tsNs)
        usable = (n - 18) // dtype.itemsize * dtype.itemsize
        pending.append(bytes(view[18:18 + usable]))

    def closeFrame(now):
        dataType = frame["type"]
        points = np.frombuffer(b"".join(pending), dtype=POINT_TYPES[dataType][1])
        cloud = toCloud(points, dataType)
        r = np.linalg.norm(cloud[:, :3], axis=1)
        hit = r > 0
        cloud, r = cloud[hit], r[hit]
        nShots, nHit = len(points), int(hit.sum())
        scene["shots"] += nShots
        scene["returns"] += nHit
        row = [frame["idx"], round(frame["tDevice"] / 1e9, 6), round(now - tStart, 3), len(pending),
               nShots, nHit, round(100 * nHit / max(nShots, 1), 1)]
        if nHit:
            refl = cloud[:, 3]
            rangeHist[:] += np.histogram(r, RANGE_BINS)[0]
            reflHist[:] += np.bincount(refl.astype(np.uint8), minlength=256)
            p01, med, p99 = np.percentile(r, [1, 50, 99])
            iNear = int(r.argmin())
            nRetro = int((refl > RETRO_REFL).sum())
            scene["retro"] += nRetro
            scene["near"] = float(r.min()) if scene["near"] is None else min(scene["near"], float(r.min()))
            scene["far"] = float(r.max()) if scene["far"] is None else max(scene["far"], float(r.max()))
            offAxis = np.degrees(np.arccos(np.clip(cloud[:, 0] / r, -1, 1)))
            scene["offAxis"] = max(scene["offAxis"], float(offAxis.max()))
            latest["nearest"] = float(r.min())
            row += [round(float(r.min()), 3), round(float(r.max()), 3), round(float(r.mean()), 3),
                    round(float(med), 3), round(float(p01), 3), round(float(p99), 3),
                    round(float(refl.mean()), 1), int(refl.max()), nRetro,
                    *[round(float(v), 3) for v in cloud[iNear, :3]]]
        else:
            row += [""] * 12
        row.append(f"0x{frame['status']:08X}")
        writers["cloud_frames"].writerow(row)
        latest["returnPct"] = 100 * nHit / max(nShots, 1)
        recent.append((now, cloud))
        while recent and now - recent[0][0] > INTEGRATE:
            recent.popleft()
        pending.clear()
        frame["idx"] += 1
        frame["tDevice"] = None

    def onCommand(f, now):
        if f["type"] == 1 and f["set"] == 0 and f["id"] == 3 and len(f["data"]) >= 7:
            ret, state, feature, msg = struct.unpack_from("<BBBI", f["data"])
            logs["status"].add()
            code = msg if state != 0 else 0
            bits = decodeStatus(code)
            writers["status"].writerow([round(now - tStart, 2), WORK_STATES.get(state, state), feature & 1,
                                        f"0x{code:08X}"] + [bits[b[0]] for b in STATUS_BITS])
            logs["status"].meta = {"workState": WORK_STATES.get(state, state), "rainFogSuppression": feature & 1,
                                   **{k: v for k, v in bits.items()}}
        elif f["type"] == 2 and f["set"] == 0 and f["id"] == 7 and len(f["data"]) >= 4:
            code = struct.unpack_from("<I", f["data"])[0]
            note = f"sensor pushed an abnormal status 0x{code:08X}: {decodeStatus(code)}"
            if note not in logs["status"].notes:
                logs["status"].notes.append(note)

    try:
        while time.monotonic() - tStart < args.seconds:
            now = time.monotonic()
            sensor.beat()
            gotAny = False
            for sock, handler in ((sensor.data, onPacket), (sensor.imu, onPacket)):
                for _ in range(4000):
                    try:
                        n = sock.recv_into(buf)
                    except BlockingIOError:
                        break
                    except OSError:
                        break
                    gotAny = True
                    handler(n)
            for f in sensor.poll() + sensor.pushed:
                onCommand(f, now)
            sensor.pushed.clear()

            if pending and now - tFrame >= FRAME_TIME:
                tFrame = now
                closeFrame(now)

            if not warned and now - tStart > 3 and logs["point_cloud"].count == 0:
                warned = True
                print(f"no point packets yet. the firewall is probably blocking python on UDP {DATA_PORT}")

            if recent and now - tLastSave >= args.saveEvery:
                tLastSave = now
                cloud = np.concatenate([c for _, c in recent])
                tag = f"{sampleIdx:04d}"
                np.save(sampleDir / f"{tag}_cloud.npy", cloud.astype(np.float32))
                cv2.imwrite(str(sampleDir / f"{tag}_front.png"), frontView(cloud))
                sampleIdx += 1

            if not args.noShow:
                if now - tView >= 0.1:
                    tView = now
                    cloud = np.concatenate([c for _, c in recent]) if recent else np.zeros((0, 4), np.float32)
                    img = frontView(cloud)
                    left = max(args.seconds - (now - tStart), 0)
                    near = f"{latest['nearest']:.2f} m" if latest["nearest"] is not None else "none"
                    cv2.putText(img, f"returns {latest['returnPct']:.0f} %  nearest {near}  {left:.0f} s left",
                                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.imshow("mid40 front view", img)
                if cv2.waitKey(1) == ord("q"):
                    break
            elif not gotAny:
                time.sleep(0.001)
        if pending:
            closeFrame(time.monotonic())
    except KeyboardInterrupt:
        pass
    finally:
        for f in files.values():
            f.close()
        if not args.noShow:
            cv2.destroyAllWindows()

    with open(outDir / "range_histogram.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["binStartM", "returnCount"])
        for b, c in zip(RANGE_BINS[:-1], rangeHist):
            if c:
                w.writerow([round(float(b), 1), int(c)])
    with open(outDir / "reflectivity_histogram.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["reflectivity", "returnCount"])
        for b, c in enumerate(reflHist):
            if c:
                w.writerow([b, int(c)])

    result = {"seconds": round(time.monotonic() - tStart, 1), "samplesSaved": sampleIdx,
              "streams": {}, "cloudScene": {}, "imu": {}, "onTarget": {}}
    cloudLog = logs["point_cloud"]
    pointsPerSec = 0
    extra = {}
    if len(pktTimes) > 2:
        dts = np.diff(np.array(pktTimes, dtype=np.float64))
        nominal = float(np.median(dts))
        if nominal > 0:
            jump = (dts < 0) | (dts > JUMP_NS)
            gaps = dts[(dts > 1.5 * nominal) & ~jump]
            pointsPerSec = cloudLog.meta.get("pointsPerPacket", 0) / (nominal / 1e9)
            extra["dropped"] = int(np.round(gaps / nominal).sum() - len(gaps))
            extra["packetSpacingMs"] = round(nominal / 1e6, 3)
            extra["pointsPerSec"] = int(round(pointsPerSec))
            extra["deviceSpanSec"] = round(float(dts[~jump].sum()) / 1e9, 3)
            if jump.any():
                extra["timestampJumps"] = int(jump.sum())
                for i in np.flatnonzero(jump)[:5]:
                    cloudLog.notes.append(f"device timestamp jumped {dts[i] / 1e9:+.3f} s after packet "
                                          f"{i + 1} of {len(pktTimes)}, not counted as dropped")
    if statusSeen:
        cloudLog.meta["statusCodesSeen"] = ", ".join(f"0x{s:08X}" for s in sorted(statusSeen))
    if cloudLog.count and str(cloudLog.meta.get("timestampType", "")).startswith("0"):
        cloudLog.notes.append("timestamps count from sensor power-on (no PPS/GPS/PTP sync), so latency "
                              "against the laptop clock can not be measured")
    for name, log in logs.items():
        s = log.summary()
        if name == "point_cloud":
            s.update(extra)
        result["streams"][name] = {"what": WHAT[name], **s, "fields": log.meta, "notes": log.notes}

    if rangeHist.sum() > 0:
        cdf = np.cumsum(rangeHist) / rangeHist.sum()
        pct = {p: round(float(RANGE_BINS[int(np.searchsorted(cdf, p / 100))]) + 0.05, 2) for p in (1, 50, 99)}
        reflCdf = np.cumsum(reflHist) / reflHist.sum()
        result["cloudScene"] = {
            "shots": scene["shots"], "returns": scene["returns"],
            "returnPct": round(100 * scene["returns"] / max(scene["shots"], 1), 1),
            "nearestM": round(scene["near"], 3), "farthestM": round(scene["far"], 3),
            "p01M": pct[1], "medianM": pct[50], "p99M": pct[99],
            "reflMean": round(float((reflHist * np.arange(256)).sum() / reflHist.sum()), 1),
            "reflP99": int(np.searchsorted(reflCdf, 0.99)),
            "retroPct": round(100 * scene["retro"] / max(scene["returns"], 1), 2),
            "maxOffAxisDeg": round(scene["offAxis"], 2)}
    elif scene["shots"]:
        result["cloudScene"] = {"shots": scene["shots"], "returns": 0, "returnPct": 0.0}
    if imuRows:
        arr = np.array(imuRows, dtype=np.float64)
        span = arr[-1, 0] - arr[0, 0]
        result["imu"] = {
            "samples": len(imuRows),
            "ratePerSec": round((len(imuRows) - 1) / span, 1) if span > 0 else None,
            "gyroStd": [round(float(v), 4) for v in arr[:, 1:4].std(axis=0)],
            "accelMean": [round(float(v), 3) for v in arr[:, 4:7].mean(axis=0)],
            "accelMagnitude": round(float(np.linalg.norm(arr[:, 4:7], axis=1).mean()), 3)}
    if pointsPerSec:
        for rng in TARGET_RANGES_M:
            area = np.pi * (rng * np.tan(np.radians(FOV_HALF_DEG))) ** 2
            result["onTarget"][f"{rng} m"] = round(pointsPerSec * TARGET_SIZE_M ** 2 / area, 1)
    return result


def imuCheck(inv, result):
    answer = inv["probes"].get("imuPushFrequency")
    n = result["streams"]["imu"]["messages"]
    if n:
        return f"WORKING, {n} IMU samples received"
    if inv["deviceType"] in NO_IMU:
        return (f"no IMU data, which is expected: the {inv['deviceType']} has no IMU on board "
                f"(IMU frequency query: {answer})")
    return f"no IMU data received (IMU frequency query: {answer})"


def writeReport(outDir, inv, result):
    L = [f"MID-40 DATA SURVEY   {datetime.now():%Y-%m-%d %H:%M:%S}",
         f"recorded {result['seconds']} s, {result['samplesSaved']} sample sets saved", "", "DEVICE"]
    for k, v in inv.items():
        if k != "probes":
            L.append(f"  {k}: {v}")
    L += ["", "ASKED THE SENSOR"]
    for k, v in inv["probes"].items():
        L.append(f"  {k}: {v}")

    L += ["", "STREAMS RECEIVED"]
    for name, s in result["streams"].items():
        L.append(f"  {name}")
        for k, v in s.items():
            if k == "fields":
                for fk, fv in v.items():
                    L.append(f"      {fk}: {fv}")
            elif k == "notes":
                for n in v:
                    L.append(f"    note: {n}")
            else:
                L.append(f"    {k}: {v}")
        if not s.get("messages"):
            L.append("    NOTHING RECEIVED on this stream")
        L.append("")

    L.append("CLOUD SCENE (all frames, ranges in m, reflectivity 0-255)")
    for k, v in result["cloudScene"].items():
        L.append(f"  {k}: {v}")
    L += ["", "IMU", f"  check: {result['imuCheck']}"]
    for k, v in result["imu"].items():
        L.append(f"  {k}: {v}")
    L += ["", f"SHOTS PER SECOND ON A {TARGET_SIZE_M} m TARGET (head sized, assumes even coverage of the FOV)"]
    for k, v in result["onTarget"].items():
        L.append(f"  {k}: {v}")
    names = sorted({p.name for p in outDir.iterdir()} | {"report.txt", "report.json"})
    L += ["", "FILES"] + [f"  {n}" for n in names]

    text = "\n".join(L)
    (outDir / "report.txt").write_text(text)
    (outDir / "report.json").write_text(json.dumps({"device": inv, **result}, indent=2, default=str))
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ip", default=IP)
    ap.add_argument("--hostIp", default=HOST_IP)
    ap.add_argument("--seconds", type=float, default=SECONDS)
    ap.add_argument("--saveEvery", type=float, default=SAVE_EVERY)
    ap.add_argument("--noShow", action="store_true")
    args = ap.parse_args()

    if args.ip:
        found = {"ip": args.ip}
    else:
        print(f"listening for the sensor broadcast on UDP {BROADCAST_PORT} ...")
        found = discover()
        if not found:
            print("no sensor found. check power, the Ethernet cable, the firewall, and that Livox Viewer is closed")
            print("if you know the sensor address you can skip this step with --ip")
            return
        print(f"found {found['deviceType']} {found['broadcastCode']} at {found['ip']}")

    hostIp = args.hostIp or findHostIp(found["ip"])
    print(f"connecting to {found['ip']} from {hostIp} ...")
    try:
        sensor = Sensor(found["ip"], hostIp)
    except OSError as e:
        print(f"could not open the UDP ports on {hostIp}: {e}")
        return

    try:
        ret = handshake(sensor, hostIp)
        if ret != 0:
            print("handshake failed" + (f" (retCode {ret})" if ret is not None else ", no answer"))
            print("close Livox Viewer, allow python through the firewall, then try again")
            return
        state = waitNormal(sensor)
        inv = getInventory(sensor, found, hostIp)
        inv["workState"] = WORK_STATES.get(state, state)

        outDir = OUT_ROOT / f"mid40_survey_{datetime.now():%Y%m%d_%H%M%S}"
        outDir.mkdir(parents=True)
        (outDir / "device_info.json").write_text(json.dumps(inv, indent=2, default=str))

        sensor.ask(0, 5, b"\x00")
        if sensor.ask(0, 4, b"\x01") is None:
            print("sensor did not answer the start sampling command, recording anyway")
        print(f"recording {', '.join(WHAT)} for {args.seconds:.0f} s (press q in the window to stop early)")
        result = record(sensor, outDir, args)
        result["imuCheck"] = imuCheck(inv, result)
    finally:
        try:
            sensor.ask(0, 4, b"\x00", timeout=0.5)
            sensor.ask(0, 6, timeout=0.5, keepAlive=False)
        except OSError:
            pass
        sensor.close()

    print()
    print(writeReport(outDir, inv, result))
    print(f"\nsaved to {outDir}")


if __name__ == "__main__":
    main()
