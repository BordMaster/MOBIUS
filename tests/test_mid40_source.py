import socket
import struct
import time

import numpy as np
import pytest

from fake_mid40 import LOCALHOST, POINTS_PER_PACKET, FakeMid40, freePorts, loadSurvey, makeShots
from mobius.sources import mid40
from mobius.sources.frame import lidarPoints

# No sensor here. The fake sensor speaks the protocol on localhost, so these cover the source's
# own logic and that both ends agree on the framing. They do not prove the real Mid-40 accepts it.

SLICE_S = 0.05
WAIT_S = 10.0


@pytest.fixture
def fast(monkeypatch):
    monkeypatch.setattr(mid40, "HEARTBEAT_S", 0.05)
    monkeypatch.setattr(mid40, "ASK_TIMEOUT_S", 0.3)
    monkeypatch.setattr(mid40, "STOP_TIMEOUT_S", 0.3)
    monkeypatch.setattr(mid40, "WAIT_STEP", 0.05)


def makePorts(fake=None, broadcast=None):
    cmd, data, imu = freePorts(3)
    return {"broadcast": broadcast, "sensor": fake.port if fake else freePorts(1)[0], "cmd": cmd, "data": data, "imu": imu}


def collect(frames, done):
    got = []
    tEnd = time.monotonic() + WAIT_S
    for frame in frames:
        if frame is not None:
            got.append(frame)
        if done(got) or time.monotonic() > tEnd:
            break
    frames.close()
    return got


def expectedPoints(shots):
    flat = shots.reshape(-1)
    return lidarPoints(flat[(flat["x"] != 0) | (flat["y"] != 0) | (flat["z"] != 0)])


def testProtocolCodeMatchesTheSurveyScript():
    survey = loadSurvey()
    for payload in (b"", b"\x01", socket.inet_aton("192.168.1.230") + struct.pack("<HHH", 57001, 56001, 58001)):
        for cmdSet, cmdId, seq in ((0, 1, 1), (0, 3, 2), (0, 4, 65535), (1, 0, 300)):
            packed = mid40.packFrame(cmdSet, cmdId, payload, seq)
            assert packed == survey.packFrame(cmdSet, cmdId, payload, seq)
            assert mid40.parseFrame(packed) == survey.parseFrame(packed)
            assert mid40.parseFrame(packed) == {"type": 0, "seq": seq, "set": cmdSet, "id": cmdId, "data": payload}
            broken = bytearray(packed)
            broken[-5 if payload else 9] ^= 0x01
            assert mid40.parseFrame(bytes(broken)) is None
    data = bytes(range(256))
    assert mid40.crc16(data) == survey.crc16(data)
    assert mid40.crc32(data) == survey.crc32(data)
    assert mid40.PACKET_HEAD.format == survey.PACKET_HEAD.format
    assert mid40.STATUS_BITS == survey.STATUS_BITS
    assert mid40.decodeStatus(0x40004A15) == survey.decodeStatus(0x40004A15)
    assert mid40.PORTS == {"broadcast": survey.BROADCAST_PORT, "sensor": survey.SENSOR_PORT, "cmd": survey.CMD_PORT,
                           "data": survey.DATA_PORT, "imu": survey.IMU_PORT}
    assert mid40.CARTESIAN_TYPES[0] == survey.POINT_TYPES[0][1]
    assert mid40.CARTESIAN_TYPES[2] == survey.POINT_TYPES[2][1]
    stamp = (123456789012).to_bytes(8, "little")
    assert mid40.timeNs(stamp, 0) == survey.timeNs(stamp, 0) == 123456789012
    assert mid40.timeNs(stamp, 3) == survey.timeNs(stamp, 3)


def testLiveSourceConnectsAndYieldsSlicesWithTheRightPoints(fast):
    shots = makeShots()
    fake = FakeMid40(shots, status=0x00000100)
    ports = makePorts(fake)
    want = expectedPoints(shots)
    try:
        frames = mid40.mid40Frames(LOCALHOST, LOCALHOST, SLICE_S, ports=ports)
        got = collect(frames, lambda got: sum(f.nReturns for f in got) >= len(want) and len(got) >= 3)
    finally:
        fake.close()

    assert fake.badFrames == 0
    points = np.concatenate([f.points for f in got])
    assert points.dtype == np.float32 and points.shape[1] == 4
    assert np.array_equal(points, want)
    assert [f.seq for f in got] == list(range(len(got)))
    assert all(f.nReturns == len(f.points) for f in got)
    assert all(f.nShots % POINTS_PER_PACKET == 0 and f.nShots >= f.nReturns for f in got)
    assert all(f.status == 0x00000100 for f in got)
    assert all(b.tHost > a.tHost and b.tDevice > a.tDevice for a, b in zip(got, got[1:]))
    assert got[0].tDevice == 5.0
    assert got[0].points[0].tolist() == pytest.approx([20.001, -0.499, 0.1, 1.0])

    handshake = [d for s, i, d in fake.commands if (s, i) == (0, 1)][0]
    assert handshake == socket.inet_aton(LOCALHOST) + struct.pack("<HHH", ports["data"], ports["cmd"], ports["imu"])
    assert fake.count(0, 5, b"\x00") == 1
    assert fake.count(0, 4, b"\x01") == 1
    assert fake.count(0, 3) >= 3
    assert [(s, i, d) for s, i, d in fake.commands[-2:]] == [(0, 4, b"\x00"), (0, 6, b"")]
    for port in (ports["cmd"], ports["data"], ports["imu"]):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind((LOCALHOST, port))
        s.close()


def testFindsTheSensorByItsBroadcast(fast):
    broadcast = freePorts(1)[0]
    fake = FakeMid40(broadcastPort=broadcast)
    try:
        frames = mid40.mid40Frames(None, None, SLICE_S, ports=makePorts(fake, broadcast))
        got = collect(frames, lambda got: len(got) >= 2)
    finally:
        fake.close()
    assert len(got) >= 2 and got[0].nShots > 0
    assert fake.host["ip"] == LOCALHOST


def testYieldIdleGivesNoneWhileConnecting(fast):
    fake = FakeMid40(ackDelayS=0.15)
    try:
        frames = mid40.mid40Frames(LOCALHOST, LOCALHOST, SLICE_S, yieldIdle=True, ports=makePorts(fake))
        first = next(frames)
        got = collect(frames, lambda got: len(got) >= 1)
    finally:
        fake.close()
    assert first is None
    assert len(got) >= 1


def testNoSensorIsAnError(fast):
    with pytest.raises(RuntimeError, match="handshake .* failed \\(no answer\\)"):
        list(mid40.mid40Frames(LOCALHOST, LOCALHOST, SLICE_S, ports=makePorts()))


def testNoBroadcastIsAnError(fast, monkeypatch):
    monkeypatch.setattr(mid40, "DISCOVER_TIMEOUT_S", 0.3)
    with pytest.raises(RuntimeError, match="no sensor broadcast"):
        list(mid40.mid40Frames(None, None, SLICE_S, ports=makePorts(broadcast=freePorts(1)[0])))


def testSensorInErrorStateIsAnError(fast):
    fake = FakeMid40(state=4)
    try:
        with pytest.raises(RuntimeError, match="Error state"):
            list(mid40.mid40Frames(LOCALHOST, LOCALHOST, SLICE_S, ports=makePorts(fake)))
    finally:
        fake.close()
    assert fake.count(0, 4, b"\x01") == 0


def testNoPointPacketsIsAnError(fast, monkeypatch):
    monkeypatch.setattr(mid40, "DATA_TIMEOUT_S", 0.3)
    fake = FakeMid40(sendData=False)
    try:
        with pytest.raises(RuntimeError, match="no point packets"):
            list(mid40.mid40Frames(LOCALHOST, LOCALHOST, SLICE_S, ports=makePorts(fake)))
    finally:
        fake.close()
    assert fake.count(0, 4, b"\x00") == 1


def testPortInUseIsAnError(fast):
    fake = FakeMid40()
    ports = makePorts(fake)
    held = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    held.bind((LOCALHOST, ports["data"]))
    try:
        with pytest.raises(RuntimeError, match="could not open the UDP ports"):
            list(mid40.mid40Frames(LOCALHOST, LOCALHOST, SLICE_S, ports=ports))
    finally:
        held.close()
        fake.close()
