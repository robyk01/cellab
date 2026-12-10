"""A small spinning arc that shows a long computation is still running."""
from __future__ import annotations
from typing import Optional

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget

from .style import ACCENT


class Spinner(QWidget):
    """Rotating arc. Call start() / stop(); it is hidden while stopped."""

    def __init__(self, size: int = 18, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._timer = QTimer(self)
        self._timer.setInterval(16)  # ~60 frames per second
        self._timer.timeout.connect(self._advance)
        self.hide()

    def start(self) -> None:
        self._angle = 0
        self.show()
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()
        self.hide()

    def _advance(self) -> None:
        self._angle = (self._angle + 8) % 360
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        width = 2.5
        rect = QRectF(width, width, self.width() - 2 * width, self.height() - 2 * width)
        # faint full circle, then the bright moving arc on top
        painter.setPen(QPen(QColor(255, 255, 255, 30), width))
        painter.drawEllipse(rect)
        pen = QPen(QColor(ACCENT), width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        painter.drawArc(rect, -self._angle * 16, 100 * 16)  # Qt angles are in 1/16 degree
