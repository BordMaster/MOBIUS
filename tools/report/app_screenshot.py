import argparse
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.window import MainWindow
from mobius.config import loadConfig

LEAD_FRAMES = 120
WAIT_S = 60.0

parser = argparse.ArgumentParser(description="Screenshot of the desktop app replaying a thermal recording, paused on one frame")
parser.add_argument("outPath")
parser.add_argument("--recording", default="oakt_dummy_chair_20261117_143914")
parser.add_argument("--frame", type=int, default=600)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=800)
args = parser.parse_args()

qtApp = QApplication([])
window = MainWindow(loadConfig())
window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
window.resize(args.width, args.height)
window.show()
panel = window.thermal


def pump(done):
    tEnd = time.monotonic() + WAIT_S
    while not done():
        if time.monotonic() > tEnd:
            sys.exit("timed out waiting for the app")
        qtApp.processEvents()
        time.sleep(0.005)


def index():
    return panel.last.stats["index"] if panel.last is not None else -1


panel.speedBox.setCurrentText("max")
panel.startSource("replay", args.recording)
pump(lambda: index() >= args.frame - LEAD_FRAMES)
panel.pauseButton.setChecked(True)
pump(lambda: panel.status.get("paused"))
if index() > args.frame:
    sys.exit(f"overshot: paused at frame {index()}")
while index() < args.frame:
    before = index()
    panel.stepButton.click()
    pump(lambda: index() > before)
for _ in range(20):
    qtApp.processEvents()
    time.sleep(0.01)
window.grab().save(args.outPath)
print(f"paused on frame {index()} of {panel.last.stats['count']}, detections {len(panel.last.detections)}, "
      f"tracked {sum(1 for d in panel.last.detections if d.trackId is not None)}")
print(f"status line: {panel.statusLine.text()}")
window.close()
