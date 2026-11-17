import cv2
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

MIN_SCALE = 1.5
TRACK_COLOR = QColor(0, 255, 0)
LOOSE_COLOR = QColor(170, 170, 170)
TEXT_COLOR = QColor(255, 255, 255)
BACKGROUND = QColor(0, 0, 0)
BOX_PAD = 2
EMPTY_TEXT = "No frames yet. Pick a source and press Start."
INVALID_TEXT = "INVALID FRAME (sensor warm-up)"


class ThermalView(QWidget):
    hovered = Signal()

    def __init__(self, width, height):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(int(width * MIN_SCALE), int(height * MIN_SCALE))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.image = None
        self.temps = None
        self.detections = []
        self.valid = True
        self.mousePos = None
        self.cursorPx = None

    def setResult(self, result):
        self.temps = result.frame.temps
        self.detections = result.detections
        self.valid = result.info["valid"]
        h, w = self.temps.shape
        norm = cv2.normalize(self.temps, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        colored = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
        self.image = QImage(colored.data, w, h, 3 * w, QImage.Format.Format_BGR888).copy()
        self.cursorPx = self.pixelAt(self.mousePos)
        self.update()

    def imageRect(self):
        h, w = self.temps.shape
        scale = min(self.width() / w, self.height() / h)
        return QRectF((self.width() - w * scale) / 2, (self.height() - h * scale) / 2, w * scale, h * scale)

    def pixelAt(self, pos):
        if pos is None or self.temps is None:
            return None
        rect = self.imageRect()
        if not rect.contains(pos):
            return None
        h, w = self.temps.shape
        x = min(int((pos.x() - rect.x()) / rect.width() * w), w - 1)
        y = min(int((pos.y() - rect.y()) / rect.height() * h), h - 1)
        return x, y

    def mouseMoveEvent(self, event):
        self.mousePos = event.position()
        self.cursorPx = self.pixelAt(self.mousePos)
        self.hovered.emit()

    def leaveEvent(self, event):
        self.mousePos = None
        self.cursorPx = None
        self.hovered.emit()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), BACKGROUND)
        painter.setPen(TEXT_COLOR)
        if self.image is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, EMPTY_TEXT)
            return
        rect = self.imageRect()
        painter.drawImage(rect, self.image)
        if not self.valid:
            painter.drawText(rect.adjusted(8, 6, -8, -6), Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft,
                             INVALID_TEXT)
        scale = rect.width() / self.image.width()
        for det in self.detections:
            x, y, w, h = det.extra["boxPx"]
            box = QRectF(rect.x() + x * scale, rect.y() + y * scale, w * scale, h * scale)
            box.adjust(-BOX_PAD, -BOX_PAD, BOX_PAD, BOX_PAD)
            if det.trackId is None:
                painter.setPen(QPen(LOOSE_COLOR, 1))
                painter.drawRect(box)
            else:
                painter.setPen(QPen(TRACK_COLOR, 2))
                painter.drawRect(box)
                textY = box.top() - 4 if box.top() - rect.top() > 16 else box.bottom() + 14
                painter.drawText(QPointF(box.left(), textY), str(det.trackId))
