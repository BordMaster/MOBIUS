import json
import os
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF
from PySide6.QtWidgets import QApplication

from app.window import MainWindow
from mobius import specs
from mobius.config import loadConfig
from mobius.sources.frame import ThermalFrame
from mobius.sources.replay import readMarkers

# Runs the real window without a screen. It checks that the parts are wired together, not
# how the window looks.

W = specs.OAKT_THERMAL_WIDTH
H = specs.OAKT_THERMAL_HEIGHT
WAIT_S = 10.0


def makeFrames(count=8):
    frames = []
    for i in range(count):
        temps = (27.0 + 0.05 * np.random.default_rng(i).standard_normal((H, W))).astype(np.float32)
        temps[60:62, 180:182] += 5.0
        frames.append(ThermalFrame(i, 50.0 + i * 0.06, None, temps))
    return frames


def pump(qtApp, done):
    tEnd = time.monotonic() + WAIT_S
    while not done() and time.monotonic() < tEnd:
        qtApp.processEvents()
        time.sleep(0.005)
    assert done()


def openWindow(tmp_path):
    qtApp = QApplication.instance() or QApplication([])
    config = loadConfig(localPath=None)
    config["recordingsDir"] = str(tmp_path / "recordings")
    window = MainWindow(config, localPath=tmp_path / "local.json")
    window.show()
    return qtApp, window, window.thermal


def testWindowShowsFramesAppliesSettingsAndCloses(tmp_path):
    qtApp, window, panel = openWindow(tmp_path)
    assert window.tabs.count() == 1 and window.tabs.tabText(0) == "Thermal"
    assert panel.startButton.isEnabled() and not panel.stopButton.isEnabled()

    panel.speedBox.setCurrentText("max")
    panel.command.emit("startClip", (makeFrames(), "clip", "synthetic"))
    pump(qtApp, lambda: panel.last is not None and panel.last.stats["frames"] == 8 and panel.status["paused"])
    assert panel.statusLine.text().startswith("synthetic  |")
    assert "frames 8  |  invalid 0  |  detections 1" in panel.statusLine.text()
    assert panel.positionLabel.text() == "8 / 8"
    assert panel.replayGroup.isEnabled() and not panel.recordGroup.isEnabled()
    assert panel.stopButton.isEnabled() and not panel.startButton.isEnabled()
    assert panel.pauseButton.isChecked()
    assert panel.view.image is not None and panel.view.detections[0].trackId == 1
    assert panel.view.pixelAt(QPointF(panel.view.width() / 2, panel.view.height() / 2)) == (W // 2, H // 2)

    panel.minDeltaBox.setValue(10.0)
    pump(qtApp, lambda: panel.last.stats["detections"] == 0)
    assert panel.last.stats["frames"] == 8
    panel.saveButton.click()
    assert json.loads((tmp_path / "local.json").read_text()) == {"thermal": {"minDeltaC": 10.0}}
    panel.resetButton.click()
    pump(qtApp, lambda: panel.last.stats["detections"] == 1)
    assert panel.minDeltaBox.value() == 2.0

    panel.slider.setValue(2)
    pump(qtApp, lambda: panel.last.stats["index"] == 2)
    panel.stepButton.click()
    pump(qtApp, lambda: panel.positionLabel.text() == "4 / 8")

    png = tmp_path / "window.png"
    assert window.grab().save(str(png))
    assert png.stat().st_size > 1000

    window.close()
    assert not panel.workerThread.isRunning()


def testFailedCameraShowsTheErrorAndLeavesTheAppUsable(tmp_path):
    def broken():
        raise RuntimeError("Cannot find any device with given deviceInfo")
        yield

    qtApp, window, panel = openWindow(tmp_path)
    panel.command.emit("startStream", (broken(), "live", "live 169.254.1.222"))
    pump(qtApp, lambda: "camera error" in panel.messageLine.text())
    assert "Cannot find any device" in panel.messageLine.text()
    assert panel.startButton.isEnabled() and not panel.stopButton.isEnabled()

    panel.command.emit("startClip", (makeFrames(3), "clip", "synthetic"))
    pump(qtApp, lambda: panel.last is not None and panel.last.stats["frames"] >= 1)
    panel.stopButton.click()
    pump(qtApp, lambda: panel.startButton.isEnabled())
    assert panel.statusLine.text().startswith("stopped  |")
    window.close()
    assert not panel.workerThread.isRunning()


def testSessionRunsOffTheWindowThreadAndClosingSavesTheRecording(tmp_path):
    pulledOn = set()

    def fakeCamera():
        for frame in makeFrames(200):
            pulledOn.add(threading.get_ident())
            time.sleep(0.02)
            yield frame

    qtApp, window, panel = openWindow(tmp_path)
    panel.command.emit("startStream", (fakeCamera(), "live", "live fake"))
    pump(qtApp, lambda: panel.last is not None)
    assert panel.recordGroup.isEnabled() and not panel.replayGroup.isEnabled()
    assert not panel.markerButton.isEnabled()
    panel.nameEdit.setText("pool 10m")
    panel.recordButton.click()
    pump(qtApp, lambda: panel.last.stats["recorded"] >= 3)
    assert panel.recordLabel.text().startswith("pool_10m_")
    panel.noteEdit.setText("person at 10 m")
    panel.markerButton.click()
    pump(qtApp, lambda: "marker saved" in panel.messageLine.text())
    window.close()
    assert not panel.workerThread.isRunning()
    assert pulledOn and threading.get_ident() not in pulledOn

    folder = next((tmp_path / "recordings").iterdir())
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["frames"] >= 3
    assert meta["frames"] == (folder / "thermal.f16").stat().st_size // (W * H * 2)
    assert [note for _, note in readMarkers(folder)] == ["person at 10 m"]
