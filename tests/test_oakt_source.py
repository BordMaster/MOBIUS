import time
from datetime import timedelta

import numpy as np
import pytest

pytest.importorskip("depthai")

from mobius.sources import oakt

# No camera here: these only cover the frame conversion, not the connection or the stream.


class FakeMsg:
    def __init__(self, temps, width=None, height=None):
        self.temps = temps
        self.width = temps.shape[1] if width is None else width
        self.height = temps.shape[0] if height is None else height

    def getWidth(self):
        return self.width

    def getHeight(self):
        return self.height

    def getData(self):
        return np.frombuffer(self.temps.tobytes(), dtype=np.uint8)


def testToTempsDecodesFloat16():
    temps = np.linspace(-30.0, 45.0, 192 * 256).reshape((192, 256)).astype(np.float16)
    out = oakt.toTemps(FakeMsg(temps))
    assert out.dtype == np.float32
    assert out.shape == (192, 256)
    assert np.array_equal(out, temps.astype(np.float32))


def testToTempsRejectsWrongSize():
    temps = np.zeros((192, 256), np.float16)
    assert oakt.toTemps(FakeMsg(temps, width=320)) is None


def testSecs():
    assert oakt.secs(timedelta(seconds=12, microseconds=345678)) == 12.345678
    assert oakt.secs(None) is None


def fakeReadLoop(frames, delayS):
    def readLoop(ip, out, stop):
        time.sleep(delayS)
        for frame in frames:
            out.put(frame)
        out.put(None)
    return readLoop


def testFramesWithoutYieldIdleOnlyGivesFrames(monkeypatch):
    monkeypatch.setattr(oakt, "WAIT_STEP", 0.02)
    monkeypatch.setattr(oakt, "readLoop", fakeReadLoop(["a", "b"], 0.1))
    assert list(oakt.oaktFrames("x")) == ["a", "b"]


def testYieldIdleGivesNoneWhileWaiting(monkeypatch):
    monkeypatch.setattr(oakt, "WAIT_STEP", 0.02)
    monkeypatch.setattr(oakt, "readLoop", fakeReadLoop(["a", "b"], 0.1))
    got = list(oakt.oaktFrames("x", yieldIdle=True))
    assert got[0] is None
    assert [g for g in got if g is not None] == ["a", "b"]


def testReaderErrorIsRaisedToTheCaller(monkeypatch):
    def readLoop(ip, out, stop):
        out.put(RuntimeError("no device"))
        out.put(None)
    monkeypatch.setattr(oakt, "readLoop", readLoop)
    with pytest.raises(RuntimeError, match="no device"):
        list(oakt.oaktFrames("x", yieldIdle=True))
