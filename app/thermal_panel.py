import copy
import time
from pathlib import Path

from PySide6.QtCore import QSignalBlocker, Qt, QThread, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGridLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QScrollArea, QSizePolicy,
                               QSlider, QSpinBox, QVBoxLayout, QWidget)

from app.session import ThermalSession
from app.settings import saveLocal
from app.thermal_view import ThermalView
from app.worker import SessionWorker
from mobius import specs
from mobius.config import LOCAL_PATH, REPO_DIR, loadConfig, recordingsDir
from mobius.geometry import pixelToBearing

CONTROLS_WIDTH = 440
SPACING = 6
MESSAGE_LINES = 2
MARGIN = 8
SHUTDOWN_WAIT_MS = 10000
SURVEYS_DIR = REPO_DIR / "data" / "surveys"
SOURCES = (("Live camera", "live"), ("Replay a recording", "replay"), ("Survey samples", "samples"))
PATH_LABELS = {"live": "Address", "replay": "Folder", "samples": "Folder"}
SPEEDS = (("0.5x", 0.5), ("1x", 1.0), ("2x", 2.0), ("max", None))
DEFAULT_SPEED = "1x"
POLARITIES = ("hot", "cold", "both")
MAX_AREA_PX = specs.OAKT_THERMAL_WIDTH * specs.OAKT_THERMAL_HEIGHT
EDGE_EL_DEG = round(specs.OAKT_THERMAL_VFOV_DEG / 2, 1)


def doubleBox(low, high, step, decimals, suffix=""):
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


def intBox(low, high, suffix=""):
    box = QSpinBox()
    box.setRange(low, high)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


def row(*widgets):
    layout = QHBoxLayout()
    layout.setSpacing(SPACING)
    for widget in widgets:
        layout.addWidget(widget, 1 if isinstance(widget, (QLineEdit, QSlider, QComboBox)) else 0)
    return layout


def tighten(layout):
    layout.setSpacing(SPACING)
    layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
    return layout


# rows of (label, widget or layout) pairs, two pairs to a row
def pairGrid(group, rows):
    grid = tighten(QGridLayout(group))
    for r, pairs in enumerate(rows):
        for c, (label, item) in enumerate(pairs):
            grid.addWidget(QLabel(label), r, 2 * c)
            if isinstance(item, QWidget):
                grid.addWidget(item, r, 2 * c + 1)
            else:
                grid.addLayout(item, r, 2 * c + 1)
    grid.setColumnStretch(1, 1)
    grid.setColumnStretch(3, 1)
    return grid


def textLine():
    label = QLabel()
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


def newestSurvey():
    found = [p for p in sorted(SURVEYS_DIR.glob("oakt_survey_*")) if any((p / "samples").glob("*_thermal.npy"))]
    return str(found[-1]) if found else ""


# One sensor, one panel: the panel owns its session and the worker thread that runs it.
# The window only needs a panel to be a QWidget with shutdown().
class ThermalPanel(QWidget):
    command = Signal(str, object)
    closing = Signal()

    def __init__(self, config, localPath=LOCAL_PATH):
        super().__init__()
        self.config = copy.deepcopy(config)
        self.localPath = localPath
        self.paths = {"live": self.config["oakt"]["ip"], "replay": "", "samples": newestSurvey()}
        self.kind = "live"
        self.last = None
        self.status = {}
        self.statsText = ""
        self.loading = False
        self.connecting = False

        layout = QHBoxLayout(self)
        layout.addLayout(self.buildView(), 1)
        layout.addWidget(self.buildControls())
        self.showSettings()
        self.sourceChanged()

        self.workerThread = QThread(self)
        self.worker = SessionWorker(ThermalSession(self.config))
        self.worker.moveToThread(self.workerThread)
        self.command.connect(self.worker.call)
        self.closing.connect(self.worker.shutdown)
        self.worker.result.connect(self.onResult)
        self.worker.status.connect(self.onStatus)
        self.worker.failed.connect(self.showMessage)
        self.onStatus(self.worker.session.status())
        self.workerThread.start()

    def buildView(self):
        self.view = ThermalView(specs.OAKT_THERMAL_WIDTH, specs.OAKT_THERMAL_HEIGHT)
        self.view.hovered.connect(self.showReadout)
        self.statusLine = textLine()
        self.readout = textLine()
        self.messageLine = textLine()
        self.messageLine.setWordWrap(True)
        self.messageLine.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.messageLine.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum)
        self.messageLine.setMinimumHeight(MESSAGE_LINES * self.messageLine.fontMetrics().lineSpacing())
        self.statusLine.setText("no source running")
        layout = QVBoxLayout()
        layout.addWidget(self.view, 1)
        for line in (self.statusLine, self.readout, self.messageLine):
            layout.addWidget(line)
        return layout

    def buildControls(self):
        inner = QWidget()
        layout = tighten(QVBoxLayout(inner))
        for group in (self.buildSource(), self.buildReplay(), self.buildRecording(), *self.buildSettings()):
            layout.addWidget(group)
        layout.addLayout(row(self.saveButton, self.resetButton))
        layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFixedWidth(CONTROLS_WIDTH)
        scroll.setWidget(inner)
        return scroll

    def buildSource(self):
        self.sourceBox = QComboBox()
        for text, kind in SOURCES:
            self.sourceBox.addItem(text, kind)
        self.sourceBox.currentIndexChanged.connect(self.sourceChanged)
        self.pathLabel = QLabel()
        self.pathEdit = QLineEdit(self.paths[self.kind])
        self.browseButton = QPushButton("Browse...")
        self.browseButton.clicked.connect(self.browse)
        self.startButton = QPushButton("Start")
        self.startButton.clicked.connect(self.start)
        self.stopButton = QPushButton("Stop")
        self.stopButton.clicked.connect(lambda: self.command.emit("stop", ()))
        group = QGroupBox("Source")
        form = tighten(QFormLayout(group))
        form.addRow("Source", row(self.sourceBox, self.startButton, self.stopButton))
        form.addRow(self.pathLabel, row(self.pathEdit, self.browseButton))
        return group

    def buildReplay(self):
        self.pauseButton = QPushButton("Pause")
        self.pauseButton.setCheckable(True)
        self.pauseButton.toggled.connect(lambda on: self.command.emit("setPaused", (on,)))
        self.stepButton = QPushButton("Step")
        self.stepButton.clicked.connect(lambda: self.command.emit("stepOnce", ()))
        self.speedBox = QComboBox()
        for text, speed in SPEEDS:
            self.speedBox.addItem(text, speed)
        self.speedBox.setCurrentText(DEFAULT_SPEED)
        self.speedBox.currentIndexChanged.connect(lambda: self.command.emit("setSpeed", (self.speedBox.currentData(),)))
        self.loopBox = QCheckBox("Loop")
        self.loopBox.toggled.connect(lambda on: self.command.emit("setLoop", (on,)))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(lambda value: self.command.emit("seek", (value,)))
        self.positionLabel = QLabel("0 / 0")
        self.replayGroup = QGroupBox("Replay")
        layout = tighten(QVBoxLayout(self.replayGroup))
        layout.addLayout(row(self.pauseButton, self.stepButton, QLabel("Speed"), self.speedBox, self.loopBox))
        layout.addLayout(row(self.slider, self.positionLabel))
        return self.replayGroup

    def buildRecording(self):
        self.nameEdit = QLineEdit()
        self.nameEdit.setPlaceholderText("for example pool_10m")
        self.recordButton = QPushButton("Record")
        self.recordButton.setCheckable(True)
        self.recordButton.toggled.connect(self.recordToggled)
        self.recordLabel = QLabel("not recording")
        self.noteEdit = QLineEdit()
        self.noteEdit.setPlaceholderText("for example person at 10 m")
        self.noteEdit.returnPressed.connect(self.addMarker)
        self.markerButton = QPushButton("Marker")
        self.markerButton.clicked.connect(self.addMarker)
        self.recordGroup = QGroupBox("Recording (live camera)")
        form = tighten(QFormLayout(self.recordGroup))
        form.addRow("Name", row(self.nameEdit, self.recordButton))
        form.addRow("Note", row(self.noteEdit, self.markerButton))
        form.addRow(self.recordLabel)
        return self.recordGroup

    def buildSettings(self):
        self.minDeltaBox = doubleBox(0.0, 50.0, 0.1, 2, " C")
        self.kSigmaBox = doubleBox(0.0, 50.0, 0.5, 1)
        self.polarityBox = QComboBox()
        self.polarityBox.addItems(POLARITIES)
        self.minAreaBox = intBox(1, MAX_AREA_PX, " px")
        self.maxAreaBox = intBox(1, MAX_AREA_PX, " px")
        self.minElCheck = QCheckBox("ignore below")
        self.minElBox = doubleBox(-90.0, 90.0, 0.5, 1, " deg")
        self.maxElCheck = QCheckBox("ignore above")
        self.maxElBox = doubleBox(-90.0, 90.0, 0.5, 1, " deg")
        self.gateBox = doubleBox(0.1, 90.0, 0.5, 1, " deg")
        self.hitsBox = intBox(1, 100)
        self.dropBox = doubleBox(0.0, 60.0, 0.1, 2, " s")
        self.saveButton = QPushButton("Save settings to config/local.json")
        self.saveButton.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.saveButton.clicked.connect(self.saveSettings)
        self.resetButton = QPushButton("Reset to defaults")
        self.resetButton.clicked.connect(self.resetSettings)

        for box in (self.minDeltaBox, self.kSigmaBox, self.minAreaBox, self.maxAreaBox, self.minElBox,
                    self.maxElBox, self.gateBox, self.hitsBox, self.dropBox):
            box.valueChanged.connect(self.settingsChanged)
        self.polarityBox.currentIndexChanged.connect(self.settingsChanged)
        self.minElCheck.toggled.connect(self.settingsChanged)
        self.maxElCheck.toggled.connect(self.settingsChanged)

        thermal = QGroupBox("Thermal detector settings")
        grid = pairGrid(thermal, [[("minDeltaC", self.minDeltaBox), ("kSigma", self.kSigmaBox)],
                                  [("minAreaPx", self.minAreaBox), ("maxAreaPx", self.maxAreaBox)],
                                  [("polarity", self.polarityBox)]])
        grid.addWidget(QLabel("minElDeg"), 3, 0)
        grid.addWidget(self.minElCheck, 3, 1)
        grid.addWidget(self.minElBox, 3, 2, 1, 2)
        grid.addWidget(QLabel("maxElDeg"), 4, 0)
        grid.addWidget(self.maxElCheck, 4, 1)
        grid.addWidget(self.maxElBox, 4, 2, 1, 2)
        tracker = QGroupBox("Tracker settings")
        pairGrid(tracker, [[("gateDeg", self.gateBox), ("confirmHits", self.hitsBox)],
                           [("dropAfterS", self.dropBox)]])
        return thermal, tracker

    def showSettings(self):
        thermal, tracker = self.config["thermal"], self.config["tracker"]
        self.loading = True
        self.minDeltaBox.setValue(thermal["minDeltaC"])
        self.kSigmaBox.setValue(thermal["kSigma"])
        self.polarityBox.setCurrentText(thermal["polarity"])
        self.minAreaBox.setValue(thermal["minAreaPx"])
        self.maxAreaBox.setValue(thermal["maxAreaPx"])
        self.minElCheck.setChecked(thermal["minElDeg"] is not None)
        self.minElBox.setValue(-EDGE_EL_DEG if thermal["minElDeg"] is None else thermal["minElDeg"])
        self.maxElCheck.setChecked(thermal["maxElDeg"] is not None)
        self.maxElBox.setValue(EDGE_EL_DEG if thermal["maxElDeg"] is None else thermal["maxElDeg"])
        self.gateBox.setValue(tracker["gateDeg"])
        self.hitsBox.setValue(tracker["confirmHits"])
        self.dropBox.setValue(tracker["dropAfterS"])
        self.minElBox.setEnabled(self.minElCheck.isChecked())
        self.maxElBox.setEnabled(self.maxElCheck.isChecked())
        self.loading = False

    def readSettings(self):
        thermal = {"minDeltaC": self.minDeltaBox.value(),
                   "kSigma": self.kSigmaBox.value(),
                   "polarity": self.polarityBox.currentText(),
                   "minAreaPx": self.minAreaBox.value(),
                   "maxAreaPx": self.maxAreaBox.value(),
                   "minElDeg": self.minElBox.value() if self.minElCheck.isChecked() else None,
                   "maxElDeg": self.maxElBox.value() if self.maxElCheck.isChecked() else None}
        tracker = {"gateDeg": self.gateBox.value(),
                   "confirmHits": self.hitsBox.value(),
                   "dropAfterS": self.dropBox.value()}
        return thermal, tracker

    def settingsChanged(self):
        if self.loading:
            return
        self.minElBox.setEnabled(self.minElCheck.isChecked())
        self.maxElBox.setEnabled(self.maxElCheck.isChecked())
        thermal, tracker = self.readSettings()
        self.config["thermal"].update(thermal)
        self.config["tracker"].update(tracker)
        self.command.emit("setSettings", (thermal, tracker))

    def saveSettings(self):
        try:
            saveLocal(self.config, localPath=self.localPath)
        except OSError as e:
            self.showMessage(f"could not save settings: {e}")
            return
        self.showMessage(f"settings saved to {self.localPath}")

    def resetSettings(self):
        default = loadConfig(localPath=None)
        self.config["thermal"] = default["thermal"]
        self.config["tracker"] = default["tracker"]
        self.showSettings()
        self.command.emit("setSettings", (dict(default["thermal"]), dict(default["tracker"])))
        self.showMessage("settings reset to config/default.json (not saved)")

    def sourceChanged(self):
        self.paths[self.kind] = self.pathEdit.text()
        self.kind = self.sourceBox.currentData()
        self.pathLabel.setText(PATH_LABELS[self.kind])
        self.pathEdit.setText(self.paths[self.kind])
        self.browseButton.setVisible(self.kind != "live")

    def browse(self):
        start = self.pathEdit.text() or str(recordingsDir(self.config) if self.kind == "replay" else SURVEYS_DIR)
        while start and not Path(start).is_dir() and Path(start).parent != Path(start):
            start = str(Path(start).parent)
        folder = QFileDialog.getExistingDirectory(self, "Pick a folder", start)
        if folder:
            self.pathEdit.setText(folder)

    def startSource(self, kind, text):
        self.sourceBox.setCurrentIndex(self.sourceBox.findData(kind))
        if text:
            self.pathEdit.setText(str(text))
        self.start()

    def start(self):
        text = self.pathEdit.text().strip()
        self.connecting = False
        self.showMessage("")
        if self.kind == "live":
            self.connecting = True
            self.showMessage(f"connecting to {text or self.config['oakt']['ip']} ...")
            self.command.emit("startLive", (text or None,))
        elif not text:
            self.showMessage("pick a folder first")
        elif self.kind == "replay":
            self.command.emit("startReplay", (text,))
        else:
            self.command.emit("startSamples", (text,))

    def recordToggled(self, on):
        if on:
            self.command.emit("startRecording", (self.nameEdit.text(),))
        else:
            self.command.emit("stopRecording", ())

    def addMarker(self):
        if self.status.get("recording"):
            self.command.emit("addMarker", (time.monotonic(), self.noteEdit.text().strip()))

    def showMessage(self, text):
        self.messageLine.setText(text)

    def showStatusLine(self):
        if self.status.get("running"):
            self.statusLine.setText(self.statsText or f"{self.status['label']}  |  waiting for the first frame")
        else:
            self.statusLine.setText(f"stopped  |  {self.statsText}" if self.statsText else "no source running")

    def showReadout(self):
        if self.last is None:
            return
        temps, info = self.last.frame.temps, self.last.info
        h, w = temps.shape
        text = "cursor -"
        if self.view.cursorPx is not None:
            x, y = self.view.cursorPx
            az, el = pixelToBearing(x + 0.5, y + 0.5, w, h, specs.OAKT_THERMAL_HFOV_DEG, specs.OAKT_THERMAL_VFOV_DEG)
            text = f"cursor {temps[y, x]:.1f} C at az {az:+.1f} el {el:+.1f}"
        text += f"  |  min {temps.min():.1f} C  max {temps.max():.1f} C"
        if not info["valid"]:
            text += "  |  invalid frame (sensor warm-up)"
        elif info["thresholdC"] is not None:
            text += f"  |  threshold {info['thresholdC']:.2f} C  noise {info['noiseC']:.2f} C"
        self.readout.setText(text)

    def onResult(self, result):
        self.last = result
        stats = result.stats
        if self.connecting:
            self.connecting = False
            self.showMessage("")
        self.view.setResult(result)
        self.statsText = (f"{stats['source']}  |  {stats['fps']:.1f} fps  |  frames {stats['frames']}  |  "
                          f"invalid {stats['invalid']}  |  detections {stats['detections']}")
        if stats["marker"] is not None:
            self.statsText += f"  |  marker: {stats['marker']}"
        if stats["count"]:
            self.positionLabel.setText(f"{stats['index'] + 1} / {stats['count']}")
            if not self.slider.isSliderDown():
                with QSignalBlocker(self.slider):
                    self.slider.setValue(stats["index"])
        if self.status.get("recording"):
            self.recordLabel.setText(f"{self.status['recording']}: {stats['recorded']} frames")
        self.showStatusLine()
        self.showReadout()

    def onStatus(self, status):
        old = self.status
        self.status = status
        running = status["running"]
        isClip = status["count"] > 0
        recording = status["recording"] is not None
        if running and not old.get("running"):
            self.statsText = ""
        if not running:
            self.connecting = False
        for widget in (self.sourceBox, self.pathEdit, self.browseButton, self.startButton):
            widget.setEnabled(not running)
        self.stopButton.setEnabled(running)
        self.replayGroup.setEnabled(isClip)
        with QSignalBlocker(self.pauseButton):
            self.pauseButton.setChecked(status["paused"])
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, max(status["count"] - 1, 0))
        if not isClip:
            self.positionLabel.setText("0 / 0")
        self.recordGroup.setEnabled(status["canRecord"])
        self.nameEdit.setEnabled(not recording)
        self.markerButton.setEnabled(recording)
        with QSignalBlocker(self.recordButton):
            self.recordButton.setChecked(recording)
        if not recording:
            self.recordLabel.setText("not recording")
        elif not old.get("recording"):
            self.recordLabel.setText(f"{status['recording']}: 0 frames")
        if status["message"] and status["message"] != old.get("message"):
            self.showMessage(status["message"])
        self.showStatusLine()

    def shutdown(self):
        if self.workerThread.isRunning():
            self.closing.emit()
            self.workerThread.wait(SHUTDOWN_WAIT_MS)
