from PySide6.QtWidgets import QMainWindow, QTabWidget

from app.thermal_panel import ThermalPanel
from mobius.config import LOCAL_PATH

TITLE = "MOBIUS"
START_SIZE = (1280, 800)
SCREEN_FRACTION = 0.92


# One tab per sensor. A new sensor is a new panel class with its own session, added here
# with addPanel. A panel is a QWidget with a shutdown() that stops its source.
class MainWindow(QMainWindow):
    def __init__(self, config, localPath=LOCAL_PATH):
        super().__init__()
        self.setWindowTitle(TITLE)
        screen = self.screen().availableGeometry()
        self.resize(min(START_SIZE[0], int(screen.width() * SCREEN_FRACTION)),
                    min(START_SIZE[1], int(screen.height() * SCREEN_FRACTION)))
        self.panels = []
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        self.thermal = ThermalPanel(config, localPath)
        self.addPanel("Thermal", self.thermal)

    def addPanel(self, title, panel):
        self.panels.append(panel)
        self.tabs.addTab(panel, title)

    def closeEvent(self, event):
        self.hide()
        for panel in self.panels:
            panel.shutdown()
        event.accept()
