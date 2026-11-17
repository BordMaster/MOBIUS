import queue
import socket
import struct
import threading
import time
import zlib

import numpy as np

from mobius.sources.frame import LIDAR_POINT_DTYPE, LidarFrame, lidarPoints

# The protocol code here (framing, CRCs, discovery, handshake, heartbeat, start and stop
# sampling, point packets) is copied from tools/surveys/mid40_survey.py, which ran on the
# real sensor. tests/test_mid40_source.py checks the two still agree. Change the wire format
# in neither without the sensor on the bench.
PORTS = {"broadcast": 55000, "sensor": 65000, "cmd": 56001, "data": 57001, "imu": 58001}
HEARTBEAT_S = 1.0
ASK_TIMEOUT_S = 1.0
ASK_SLEEP = 0.005
DISCOVER_TIMEOUT_S = 6.0
NORMAL_TIMEOUT_S = 30.0
DATA_TIMEOUT_S = 5.0
STOP_TIMEOUT_S = 0.5
DATA_BUFFER_BYTES = 8 << 20
MAX_PACKETS_PER_LOOP = 4000
POLL_SLEEP = 0.001
WAIT_STEP = 0.2
JOIN_TIMEOUT = 5.0

STATE_INITIALIZING = 0
STATE_NORMAL = 1
STATE_ERROR = 4
WORK_STATES = {0: "Initializing", 1: "Normal", 2: "Power-Saving", 3: "Standby", 4: "Error"}
DEVICE_TYPES = {0: "Hub", 1: "Mid-40", 2: "Tele-15", 3: "Horizon", 6: "Mid-70", 7: "Avia"}
STATUS_BITS = [("temp", 0, 3), ("volt", 2, 3), ("motor", 4, 3), ("dirty", 6, 3), ("firmware", 8, 1),
               ("pps", 9, 1), ("device", 10, 1), ("fan", 11, 1), ("selfHeat", 12, 1), ("ptp", 13, 1),
               ("timeSync", 14, 7), ("system", 30, 3)]
PACKET_HEAD = struct.Struct("<BBBBIBB8s")
# point data types that carry x, y, z in mm: 0 is what the Mid-40 sends, 2 adds a tag byte
CARTESIAN_TYPES = {0: LIDAR_POINT_DTYPE,
                   2: np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("refl", "u1"), ("tag", "u1")])}
SETUP_HINT = ("Check power and the cable, that the PC Ethernet port has a static address on the sensor's "
              "subnet, that Livox Viewer is closed, and that the firewall lets python use UDP.")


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
    try:
        if bufBytes:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, bufBytes)
        s.bind((hostIp, port))
        s.setblocking(False)
    except OSError:
        s.close()
        raise
    return s


def discover(port, stop, timeout=None):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.bind(("", port))
    except OSError as e:
        s.close()
        raise RuntimeError(f"could not listen for the sensor on UDP {port}: {e}. "
                           "Close Livox Viewer, it holds that port.") from e
    s.settimeout(0.5)
    tEnd = time.monotonic() + (DISCOVER_TIMEOUT_S if timeout is None else timeout)
    try:
        while time.monotonic() < tEnd and not stop.is_set():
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


def findHostIp(sensorIp, sensorPort):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect((sensorIp, sensorPort))
        return s.getsockname()[0]
    finally:
        s.close()


class Sensor:
    def __init__(self, sensorIp, hostIp, ports):
        self.addr = (sensorIp, ports["sensor"])
        self.seq = 0
        self.tBeat = 0.0
        self.sockets = []
        try:
            self.cmd = self.open(hostIp, ports["cmd"])
            self.data = self.open(hostIp, ports["data"], DATA_BUFFER_BYTES)
            self.imu = self.open(hostIp, ports["imu"])
        except OSError:
            self.close()
            raise

    def open(self, hostIp, port, bufBytes=0):
        self.sockets.append(openSocket(hostIp, port, bufBytes))
        return self.sockets[-1]

    def send(self, cmdSet, cmdId, payload=b""):
        self.seq = (self.seq + 1) & 0xFFFF
        self.cmd.sendto(packFrame(cmdSet, cmdId, payload, self.seq), self.addr)

    def beat(self):
        now = time.monotonic()
        if now - self.tBeat >= HEARTBEAT_S:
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

    def ask(self, cmdSet, cmdId, payload=b"", timeout=None, keepAlive=True):
        self.send(cmdSet, cmdId, payload)
        tEnd = time.monotonic() + (ASK_TIMEOUT_S if timeout is None else timeout)
        while time.monotonic() < tEnd:
            for f in self.poll():
                if f["type"] == 1 and f["set"] == cmdSet and f["id"] == cmdId:
                    return f["data"]
            if keepAlive and not (cmdSet == 0 and cmdId == 3):
                self.beat()
            time.sleep(ASK_SLEEP)
        return None

    def close(self):
        for s in self.sockets:
            s.close()


def handshake(sensor, hostIp, ports):
    ipBytes = socket.inet_aton(hostIp)
    for payload in (struct.pack("<HHH", ports["data"], ports["cmd"], ports["imu"]),
                    struct.pack("<HH", ports["data"], ports["cmd"])):
        ack = sensor.ask(0, 1, ipBytes + payload, keepAlive=False)
        if ack:
            return ack[0]
    return None


def heartbeat(sensor):
    ack = sensor.ask(0, 3)
    if not ack or len(ack) < 7:
        return None
    ret, state, feature, msg = struct.unpack_from("<BBBI", ack)
    return {"state": state, "feature": feature, "msg": msg}


def waitNormal(sensor, stop):
    tEnd = time.monotonic() + NORMAL_TIMEOUT_S
    asked = False
    state = None
    while time.monotonic() < tEnd and not stop.is_set():
        hb = heartbeat(sensor)
        if hb:
            state = hb["state"]
            if state == STATE_NORMAL:
                return
            if state == STATE_ERROR:
                raise RuntimeError(f"the sensor is in Error state: {decodeStatus(hb['msg'])}")
            if state != STATE_INITIALIZING and not asked:
                sensor.ask(1, 0, b"\x01")
                asked = True
        stop.wait(HEARTBEAT_S)
    if not stop.is_set():
        last = "no heartbeat answer" if state is None else f"last state {WORK_STATES.get(state, state)}"
        raise RuntimeError(f"the sensor did not reach Normal state ({last})")


def connect(sensorIp, hostIp, ports, stop):
    if not sensorIp:
        found = discover(ports["broadcast"], stop)
        if found is None:
            if stop.is_set():
                return None
            raise RuntimeError(f"no sensor broadcast heard on UDP {ports['broadcast']}. {SETUP_HINT}")
        sensorIp = found["ip"]
    hostIp = hostIp or findHostIp(sensorIp, ports["sensor"])
    try:
        sensor = Sensor(sensorIp, hostIp, ports)
    except OSError as e:
        raise RuntimeError(f"could not open the UDP ports on {hostIp}: {e}. {SETUP_HINT}") from e
    try:
        ret = handshake(sensor, hostIp, ports)
        if ret != 0:
            answer = "no answer" if ret is None else f"retCode {ret}"
            raise RuntimeError(f"handshake with {sensorIp} from {hostIp} failed ({answer}). {SETUP_HINT}")
        waitNormal(sensor, stop)
        if not stop.is_set():
            sensor.ask(0, 5, b"\x00")
            sensor.ask(0, 4, b"\x01")
    except BaseException:
        disconnect(sensor)
        raise
    return sensor


def disconnect(sensor):
    try:
        sensor.ask(0, 4, b"\x00", timeout=STOP_TIMEOUT_S)
        sensor.ask(0, 6, timeout=STOP_TIMEOUT_S, keepAlive=False)
    except OSError:
        pass
    sensor.close()


def parsePacket(view, n):
    if n < PACKET_HEAD.size:
        return None
    ver, slot, lidarId, _, status, tsType, dataType, raw = PACKET_HEAD.unpack_from(view)
    dtype = CARTESIAN_TYPES.get(dataType)
    if dtype is None:
        return None
    usable = (n - PACKET_HEAD.size) // dtype.itemsize * dtype.itemsize
    return status, timeNs(raw, tsType), dataType, bytes(view[PACKET_HEAD.size:PACKET_HEAD.size + usable])


def makeFrame(seq, tHost, tDeviceNs, status, dataType, chunks):
    raw = np.frombuffer(b"".join(chunks), dtype=CARTESIAN_TYPES[dataType])
    hit = (raw["x"] != 0) | (raw["y"] != 0) | (raw["z"] != 0)
    return LidarFrame(seq, tHost, round(tDeviceNs / 1e9, 6), lidarPoints(raw[hit]), len(raw), int(hit.sum()), status)


# One thread does everything that talks to the sensor: the 1 Hz heartbeat, reading point
# packets and cutting them into slices. A slow consumer can't make the sensor time out.
def readLoop(sensorIp, hostIp, sliceS, ports, out, stop):
    sensor = None
    try:
        sensor = connect(sensorIp, hostIp, ports, stop)
        buf = bytearray(2048)
        view = memoryview(buf)
        chunks = []
        seq = 0
        sliceType = None
        tDeviceNs = None
        status = 0
        tSlice = tData = time.monotonic()
        while sensor is not None and not stop.is_set():
            now = time.monotonic()
            sensor.beat()
            gotAny = False
            for _ in range(MAX_PACKETS_PER_LOOP):
                try:
                    n = sensor.data.recv_into(buf)
                except OSError:
                    break
                gotAny = True
                packet = parsePacket(view, n)
                if packet is None or (chunks and packet[2] != sliceType):
                    continue
                tData = now
                if not chunks:
                    tSlice = now
                    tDeviceNs = packet[1]
                    sliceType = packet[2]
                status = packet[0]
                chunks.append(packet[3])
            sensor.poll()
            if chunks and now - tSlice >= sliceS:
                out.put(makeFrame(seq, now, tDeviceNs, status, sliceType, chunks))
                chunks = []
                seq += 1
            if now - tData > DATA_TIMEOUT_S:
                raise RuntimeError(f"no point packets for {DATA_TIMEOUT_S:.0f} s. The firewall is probably blocking "
                                   f"python on UDP {ports['data']}, or the sensor lost power.")
            if not gotAny:
                time.sleep(POLL_SLEEP)
    except Exception as e:
        out.put(e)
    finally:
        if sensor is not None:
            disconnect(sensor)
        out.put(None)


# Yields LidarFrame slices of about sliceS seconds. sensorIp None means find the sensor by
# its broadcast, hostIp None means let the OS pick the adapter that reaches the sensor.
# With yieldIdle the generator yields None whenever WAIT_STEP passes without a slice.
def mid40Frames(sensorIp, hostIp=None, sliceS=0.1, yieldIdle=False, ports=None):
    out = queue.Queue()
    stop = threading.Event()
    args = (sensorIp, hostIp, sliceS, {**PORTS, **(ports or {})}, out, stop)
    thread = threading.Thread(target=readLoop, args=args, daemon=True)
    thread.start()
    try:
        while True:
            try:
                item = out.get(timeout=WAIT_STEP)
            except queue.Empty:
                if yieldIdle:
                    yield None
                continue
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        stop.set()
        thread.join(JOIN_TIMEOUT)
