"""3B gorunum: sahne goruntuye cizilir, Qt pencerede gosterir (isletim sistemi farki olmaz).
Sol tus dondur, sag/orta tus kaydir, teker yakinlastir, cift tik sigdir."""
import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtGui, QtWidgets


class Gorunum(QtWidgets.QWidget):
    def __init__(self, ust=None):
        super().__init__(ust)
        self.p = pv.Plotter(off_screen=True, window_size=(800, 600))
        self.p.set_background('#eef1f4')
        self.im = None; self.kirli = True; self.son = None
        self.setMinimumSize(320, 240); self.setCursor(QtCore.Qt.OpenHandCursor)

    def render(self):
        self.kirli = True; self.update()

    def paintEvent(self, _):
        o = self.devicePixelRatioF(); b = (max(2, int(self.width() * o)), max(2, int(self.height() * o)))
        if self.kirli or self.im is None or (self.im.width(), self.im.height()) != b:
            self.p.window_size = b
            self.p.render()
            a = np.ascontiguousarray(self.p.screenshot(return_img=True)[:, :, :3])
            self.im = QtGui.QImage(a.tobytes(), a.shape[1], a.shape[0], 3 * a.shape[1], QtGui.QImage.Format_RGB888)
            self.kirli = False
        QtGui.QPainter(self).drawImage(self.rect(), self.im)

    def mousePressEvent(self, e):
        self.son = e.position()

    def mouseMoveEvent(self, e):
        if self.son is None:
            return
        d = e.position() - self.son; self.son = e.position(); c = self.p.camera
        if e.buttons() & QtCore.Qt.LeftButton:
            c.Azimuth(-d.x() * 0.4); c.Elevation(d.y() * 0.4); c.OrthogonalizeViewUp()
        else:
            k = 2 * c.distance * np.tan(np.radians(c.view_angle / 2)) / self.height()
            f, u = np.array(c.focal_point), np.array(c.up)
            y = f - np.array(c.position); s = np.cross(y / np.linalg.norm(y), u)
            t = (-d.x() * s + d.y() * u) * k
            c.focal_point = tuple(f + t); c.position = tuple(np.array(c.position) + t)
        self.p.renderer.ResetCameraClippingRange(); self.render()

    def mouseReleaseEvent(self, _):
        self.son = None

    def wheelEvent(self, e):
        self.p.camera.Dolly(1.0015 ** e.angleDelta().y()); self.p.renderer.ResetCameraClippingRange(); self.render()

    def mouseDoubleClickEvent(self, _):
        self.sigdir()

    def sigdir(self):
        self.p.view_isometric(); self.p.reset_camera(); self.render()
