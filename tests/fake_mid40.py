import importlib.util
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np

from mobius.sources.frame import LIDAR_POINT_DTYPE

SURVEY_SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "surveys" / "mid40_survey.py"
LOCALHOST = "127.0.0.1"
POINTS_PER_PACKET = 100
PACKET_GAP_S = 0.001
BROADCAST_GAP_S = 0.05
BROADCAST_CODE = b"0TFDFAKE0000001"
STATE_NORMAL = 1


# The survey script's framing and CRC code ran on the real sensor, so the fake sensor is
# built from that code and the source under test from the copy in mobius/sources/mid40.py.
def loadSurvey():
    spec = importlib.util.spec_from_file_location("mid40_survey", SURVEY_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def freePorts(count):
    socks = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(count)]
    for s in socks:
        s.bind((LOCALHOST, 0))
    ports = [s.getsockname()[1] for s in socks]
    for s in socks:
        s.close()
    return ports


# packet k: every 4th shot has no return (0, 0, 0), the others are different in every packet
def makeShots(packets=30):
    shots = np.zeros((packets, POINTS_PER_PACKET), LIDAR_POINT_DTYPE)
    for k in range(packets):
        j = np.arange(POINTS_PER_PACKET)
        hit = j % 4 != 0
        shots[k]["x"][hit] = 20000 + k * 10 + j[hit]
        shots[k]["y"][hit] = -500 + j[hit]
        shots[k]["z"][hit] = 100 + k
        shots[k]["refl"][hit] = (k + j[hit]) % 256
    return shots


# Speaks enough of the Livox protocol on localhost for the live source: broadcast, handshake,
# heartbeat, start and stop sampling, point packets. After its own packets it keeps sending
# packets of no-return shots, like a sensor looking at open water, unless goQuiet is set.
class FakeMid40:
    def __init__(self, shots=None, broadcastPort=None, state=STATE_NORMAL, sendData=True, ackDelayS=0.0,
                 status=0, tDeviceNs=5_000_000_000, goQuiet=False):
        self.survey = loadSurvey()
        self.shots = makeShots() if shots is None else shots
        self.broadcastPort = broadcastPort
        self.state = state
        self.sendData = sendData
        self.ackDelayS = ackDelayS
        self.status = status
        self.goQuiet = goQuiet
        self.tDeviceNs = tDeviceNs
        self.commands = []
        self.badFrames = 0
        self.host = None
        self.sampling = False
        self.sent = 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((LOCALHOST, 0))
        self.sock.settimeout(0.001)
        self.port = self.sock.getsockname()[1]
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def frame(self, cmdType, cmdSet, cmdId, payload, seq=0):
        head = struct.pack("<BBHBH", 0xAA, 1, 15 + len(payload), cmdType, seq)
        body = head + struct.pack("<H", self.survey.crc16(head)) + bytes([cmdSet, cmdId]) + payload
        return body + struct.pack("<I", self.survey.crc32(body))

    def pointPacket(self, k):
        shots = self.shots[k] if k < len(self.shots) else np.zeros(POINTS_PER_PACKET, LIDAR_POINT_DTYPE)
        stamp = (self.tDeviceNs + k * 1_000_000).to_bytes(8, "little")
        return self.survey.PACKET_HEAD.pack(5, 1, 1, 0, self.status, 0, 0, stamp) + shots.tobytes()

    def answer(self, f, addr):
        key = (f["set"], f["id"])
        self.commands.append((f["set"], f["id"], f["data"]))
        if self.ackDelayS:
            time.sleep(self.ackDelayS)
        if key == (0, 1):
            ip = socket.inet_ntoa(f["data"][:4])
            dataPort, cmdPort = struct.unpack_from("<HH", f["data"], 4)
            self.host = {"ip": ip, "data": dataPort, "cmd": cmdPort}
            data = b"\x00"
        elif key == (0, 3):
            data = struct.pack("<BBBI", 0, self.state, 0, 0)
        elif key == (0, 4):
            self.sampling = f["data"] == b"\x01"
            self.tStart = time.monotonic()
            self.sent = 0
            data = b"\x00"
        else:
            data = b"\x00"
        to = (self.host["ip"], self.host["cmd"]) if self.host else addr
        self.sock.sendto(self.frame(1, f["set"], f["id"], data, f["seq"]), to)

    def run(self):
        tBroadcast = 0.0
        while not self.stop.is_set():
            now = time.monotonic()
            if self.broadcastPort and self.host is None and now - tBroadcast >= BROADCAST_GAP_S:
                tBroadcast = now
                payload = BROADCAST_CODE.ljust(16, b"\0") + bytes([1, 0, 0])
                self.sock.sendto(self.frame(2, 0, 0, payload), (LOCALHOST, self.broadcastPort))
            try:
                buf, addr = self.sock.recvfrom(2048)
            except OSError:
                buf = None
            if buf:
                f = self.survey.parseFrame(buf)
                if f is None:
                    self.badFrames += 1
                else:
                    self.answer(f, addr)
            if self.sampling and self.sendData:
                due = int((time.monotonic() - self.tStart) / PACKET_GAP_S)
                if self.goQuiet:
                    due = min(due, len(self.shots))
                while self.sent < due:
                    self.sock.sendto(self.pointPacket(self.sent), (self.host["ip"], self.host["data"]))
                    self.sent += 1

    def count(self, cmdSet, cmdId, data=None):
        return sum(1 for s, i, d in self.commands if (s, i) == (cmdSet, cmdId) and (data is None or d == data))

    def close(self):
        self.stop.set()
        self.thread.join(2.0)
        self.sock.close()
