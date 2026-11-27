"""PySide6 window: drop rejection maps in, get one trails overlay out."""
import os
import sys
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__, imageio, pipeline, detect, compose, stretch
from . import geometry as G

APP_NAME = 'Satellite Rejection Overlay'


# ---------------------------------------------------------------------------------------------
class Worker(QtCore.QObject):
    progress = QtCore.Signal(float, str)
    log = QtCore.Signal(str)
    done = QtCore.Signal(object, str, object)   # finished image (float32 0..1), output path, stack geometry
    failed = QtCore.Signal(str)
    cancelled = QtCore.Signal()

    def __init__(self, files, out_path, fmt, params, combine, masters):
        super().__init__()
        self.files, self.out_path, self.fmt, self.params = files, out_path, fmt, params
        self.combine = combine
        self.masters = masters
        self._cancel = False

    def cancel(self):
        self._cancel = True

    @QtCore.Slot()
    def run(self):
        try:
            res, _, geo = pipeline.run(self.files, self.out_path, self.fmt, params=self.params,
                                  combine=self.combine, masters=self.masters,
                                  progress=lambda f, m: self.progress.emit(f, m),
                                  cancel=lambda: self._cancel,
                                  log=lambda m: self.log.emit(m))
            self.done.emit(res, self.out_path, geo)
        except detect.Cancelled:
            self.cancelled.emit()
        except Exception as e:  # noqa: BLE001  (shown to the user)
            self.failed.emit(f'{e}\n\n{traceback.format_exc()}')


# ---------------------------------------------------------------------------------------------
class FileList(QtWidgets.QListWidget):
    """List that accepts dropped FITS/XISF files (and folders containing them)."""
    changed = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.setAlternatingRowColors(True)

    def paths(self):
        return [self.item(i).data(QtCore.Qt.UserRole) for i in range(self.count())]

    def add_paths(self, paths):
        have = set(os.path.normcase(p) for p in self.paths())
        added = 0
        for p in paths:
            if os.path.isdir(p):
                sub = [os.path.join(p, f) for f in sorted(os.listdir(p))]
                added += self.add_paths([s for s in sub if os.path.isfile(s)])
                continue
            if os.path.splitext(p)[1].lower() not in imageio.INPUT_EXT:
                continue
            if os.path.normcase(p) in have:
                continue
            it = QtWidgets.QListWidgetItem(os.path.basename(p))
            it.setData(QtCore.Qt.UserRole, p)
            it.setToolTip(p)
            self.addItem(it)
            have.add(os.path.normcase(p)); added += 1
        if added:
            self.changed.emit()
        return added

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragEnterEvent(e)

    def dragMoveEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
        else:
            super().dragMoveEvent(e)

    def dropEvent(self, e):
        if e.mimeData().hasUrls():
            self.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])
            e.acceptProposedAction()
        else:
            super().dropEvent(e)

    def paintEvent(self, e):
        super().paintEvent(e)
        if self.count() == 0:
            p = QtGui.QPainter(self.viewport())
            p.setPen(self.palette().color(QtGui.QPalette.PlaceholderText))
            p.drawText(self.viewport().rect(), QtCore.Qt.AlignCenter,
                       'Drop linear FITS / XISF\nrejection maps here')


# ---------------------------------------------------------------------------------------------
class Preview(QtWidgets.QGraphicsView):
    """Zoomable (wheel) / pannable (drag) preview. Double-click = fit.

    Anti-aliased at every zoom: a mipmap pyramid of area-averaged 1/2, 1/4, 1/8 ... levels is
    built once, and the level matching the current zoom is shown. Plain bilinear minification
    of the full-res image skips over thin diagonal trails and makes them look dashed."""

    def __init__(self):
        super().__init__()
        self.setScene(QtWidgets.QGraphicsScene(self))
        self.item = QtWidgets.QGraphicsPixmapItem()
        self.item.setTransformationMode(QtCore.Qt.SmoothTransformation)
        self.scene().addItem(self.item)
        self.setBackgroundBrush(QtGui.QColor(18, 18, 18))
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setRenderHints(QtGui.QPainter.SmoothPixmapTransform)
        self._levels = []          # [(factor, QPixmap)] factor 1, 2, 4, ...
        self._cur = None
        self._size = None

    @staticmethod
    def _to_pixmap(a01):
        u8 = np.ascontiguousarray((np.clip(a01, 0, 1) * 255 + 0.5).astype(np.uint8))
        h, w = u8.shape[:2]
        if u8.ndim == 3:
            q = QtGui.QImage(u8.data, w, h, 3 * w, QtGui.QImage.Format_RGB888)
        else:
            q = QtGui.QImage(u8.data, w, h, w, QtGui.QImage.Format_Grayscale8)
        return QtGui.QPixmap.fromImage(q.copy())

    def set_image(self, img01, keep_view=False):
        """Grey (HxW) or colour (HxWx3) image in [0, 1]. keep_view: don't reset zoom/pan
        (used when the same-size image is re-rendered, e.g. while sliders move)."""
        a = np.asarray(img01, np.float32)
        h, w = a.shape[:2]
        same = keep_view and self._size == (w, h)
        self._size = (w, h)
        self._levels = [(1, self._to_pixmap(a))]
        f = 1
        while max(a.shape[:2]) > 400:
            hh, ww = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
            blk = a[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2, *a.shape[2:])
            # area average keeps lines continuous; blending in max-pooling keeps thin trails
            # from fading out at small zoom
            a = 0.5 * blk.mean(axis=(1, 3)) + 0.5 * blk.max(axis=(1, 3))
            f *= 2
            self._levels.append((f, self._to_pixmap(a)))
        self._cur = None
        self.scene().setSceneRect(0, 0, w, h)
        if same:
            self._update_level()
        else:
            self.fit()

    def clear(self):
        self.item.setPixmap(QtGui.QPixmap())
        self._levels = []; self._cur = None; self._size = None

    def _update_level(self):
        """Show the pyramid level whose resolution best matches the current zoom."""
        if not self._levels:
            return
        m = abs(self.transform().m11()) or 1.0          # screen px per full-res px
        want = 1.0 / m                                   # full-res px per screen px
        f, pm = self._levels[0]
        for lf, lpm in self._levels:
            if lf <= want * 1.41:                        # level shown at 0.71x..1.41x
                f, pm = lf, lpm
        if self._cur != f:
            self._cur = f
            self.item.setPixmap(pm)
            self.item.setScale(f)                        # keep scene coords = full-res px

    def fit(self):
        if self._size is not None:
            self.fitInView(QtCore.QRectF(0, 0, *self._size), QtCore.Qt.KeepAspectRatio)
            self._update_level()

    def one_to_one(self):
        self.resetTransform()
        self._update_level()

    def wheelEvent(self, e):
        f = 1.25 if e.angleDelta().y() > 0 else 0.8
        self.scale(f, f)
        self._update_level()

    def mouseDoubleClickEvent(self, e):
        self.fit()


# ---------------------------------------------------------------------------------------------
class SaveWorker(QtCore.QObject):
    done = QtCore.Signal(str)
    failed = QtCore.Signal(str)

    def __init__(self, image, overlay, A, opacity, color, path, icc):
        super().__init__()
        self.args = (image, overlay, A, opacity, color, path, icc)

    @QtCore.Slot()
    def run(self):
        image, overlay, A, opacity, color, path, icc = self.args
        try:
            out = compose.composite(image, overlay, A, opacity, color)
            imageio.write_color(path, out, icc)
            self.done.emit(path)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f'{e}\n\n{traceback.format_exc()}')


class StretchWorker(QtCore.QObject):
    progress = QtCore.Signal(float, str)
    done = QtCore.Signal(object, object, str)
    failed = QtCore.Signal(str)

    def __init__(self, paths):
        super().__init__()
        self.paths = paths

    @QtCore.Slot()
    def run(self):
        try:
            rgb, meta, desc = stretch.from_masters(self.paths, lambda f, m: self.progress.emit(f, m))
            self.done.emit(rgb, meta, desc)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f'{e}\n\n{traceback.format_exc()}')


def _is_trails_file(path):
    """A file this app wrote (carries our stack geometry) or named like one."""
    if 'trails_overlay' in os.path.basename(path).lower():
        return True
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == '.png':
            from PIL import Image
            return imageio.GEOM_KEY in getattr(Image.open(path), 'text', {})
        if ext in ('.tif', '.tiff'):
            import tifffile
            with tifffile.TiffFile(path) as t:
                return imageio.GEOM_KEY in (t.pages[0].description or '')
    except Exception:  # noqa: BLE001
        pass
    return False


class OverlayTab(QtWidgets.QWidget):
    """Step 2: linear-add the trails onto a finished image, auto-aligned via metadata."""
    FORMATS = [('16-bit TIFF', '.tif'), ('16-bit PNG', '.png'), ('JPEG (8-bit)', '.jpg')]

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.image = None; self.image_meta = None; self.image_path = None
        self.save_base = None                               # default output name stem
        self.ov_step1 = None; self.ov_file = None          # (array, geometry)
        self.masters = []                                   # masters used in step 1
        self.cache = None; self.A = None
        self.color = (1.0, 1.0, 1.0)
        self.thread = None
        self._timer = QtCore.QTimer(self); self._timer.setSingleShot(True); self._timer.setInterval(120)
        self._timer.timeout.connect(self._render)

        # --- finished image
        self.img_edit = QtWidgets.QLineEdit(); self.img_edit.setReadOnly(True)
        self.img_edit.setPlaceholderText('Drop your finished image here (TIFF, PNG, JPG, XISF, FITS)')
        b_img = QtWidgets.QPushButton('Browse...'); b_img.clicked.connect(self._browse_image)
        self.b_auto = QtWidgets.QPushButton('Use autostretched masters')
        self.b_auto.setEnabled(False)
        self.b_auto.setToolTip('No finished image yet? Build a quick auto-stretched image from the masters\n'
                               'used in step 1 (R/G/B -> colour, Ha/OIII/SII -> SHO/HOO, otherwise mono)\n'
                               'and overlay the trails on it. Placement is exact: it is the same stack.')
        self.b_auto.clicked.connect(self._use_autostretch)
        self.img_info = QtWidgets.QLabel(''); self.img_info.setWordWrap(True)
        self.img_info.setStyleSheet('color: #9aa0a6')
        g_img = QtWidgets.QGroupBox('Finished image')
        vi = QtWidgets.QVBoxLayout(g_img)
        r = QtWidgets.QHBoxLayout(); r.addWidget(self.img_edit); r.addWidget(b_img); vi.addLayout(r)
        vi.addWidget(self.b_auto); vi.addWidget(self.img_info)

        # --- trails source
        self.r_step1 = QtWidgets.QRadioButton('From step 1 (last run)')
        self.r_step1.setEnabled(False)
        self.r_file = QtWidgets.QRadioButton('From file:')
        self.r_file.setChecked(True)
        self.ov_edit = QtWidgets.QLineEdit(); self.ov_edit.setReadOnly(True)
        self.ov_edit.setPlaceholderText('trails overlay PNG/TIFF saved by step 1')
        b_ov = QtWidgets.QPushButton('Browse...'); b_ov.clicked.connect(self._browse_overlay)
        self.ov_info = QtWidgets.QLabel(''); self.ov_info.setWordWrap(True); self.ov_info.setStyleSheet('color: #9aa0a6')
        for rb in (self.r_step1, self.r_file):
            rb.toggled.connect(self._sources_changed)
        g_ov = QtWidgets.QGroupBox('Trails')
        vo = QtWidgets.QVBoxLayout(g_ov); vo.addWidget(self.r_step1)
        r2 = QtWidgets.QHBoxLayout(); r2.addWidget(self.r_file); r2.addWidget(self.ov_edit, 1); r2.addWidget(b_ov)
        vo.addLayout(r2); vo.addWidget(self.ov_info)

        # --- alignment + orientation
        self.align_info = QtWidgets.QLabel('Load a finished image and trails.'); self.align_info.setWordWrap(True)
        self.cb_rot = QtWidgets.QComboBox()
        for lbl in ('Not rotated', 'Rotated 90° clockwise', 'Rotated 180°', 'Rotated 90° counter-clockwise'):
            self.cb_rot.addItem(lbl)
        self.chk_mh = QtWidgets.QCheckBox('Mirrored ↔'); self.chk_mv = QtWidgets.QCheckBox('Mirrored ↕')
        tip = ('If you rotated or flipped the image during processing, set it here so the trails\n'
               'are turned the same way (rotation is applied first, then mirroring).\n'
               'Not needed when both files carry a plate solution.')
        for w_ in (self.cb_rot, self.chk_mh, self.chk_mv):
            w_.setToolTip(tip)
        g_al = QtWidgets.QGroupBox('Alignment')
        va = QtWidgets.QVBoxLayout(g_al); va.addWidget(self.align_info)
        ro = QtWidgets.QHBoxLayout(); ro.addWidget(QtWidgets.QLabel('Image was:')); ro.addWidget(self.cb_rot, 1)
        va.addLayout(ro)
        rm = QtWidgets.QHBoxLayout(); rm.addSpacing(70); rm.addWidget(self.chk_mh); rm.addWidget(self.chk_mv); rm.addStretch()
        va.addLayout(rm)

        # --- blend
        self.sl_op = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sl_op.setRange(0, 200); self.sl_op.setValue(100)
        self.lb_op = QtWidgets.QLabel('100%'); self.lb_op.setMinimumWidth(40)
        self.b_color = QtWidgets.QPushButton(); self.b_color.setFixedWidth(46); self.b_color.clicked.connect(self._pick_color)
        self.b_color.setToolTip('Trail colour')
        b_white = QtWidgets.QPushButton('White'); b_white.clicked.connect(lambda: self._set_color((1.0, 1.0, 1.0)))
        self._set_color((1.0, 1.0, 1.0), render=False)
        g_bl = QtWidgets.QGroupBox('Blend: Linear Dodge (Add)')
        fb = QtWidgets.QFormLayout(g_bl)
        ro2 = QtWidgets.QHBoxLayout(); ro2.addWidget(self.sl_op, 1); ro2.addWidget(self.lb_op)
        fb.addRow('Opacity', ro2)
        rc = QtWidgets.QHBoxLayout(); rc.addWidget(self.b_color); rc.addWidget(b_white); rc.addStretch()
        fb.addRow('Trail colour', rc)

        # --- advanced
        self.g_adv = QtWidgets.QGroupBox('Advanced'); self.g_adv.setCheckable(True); self.g_adv.setChecked(False)
        fa = QtWidgets.QFormLayout()
        self.cb_mode = QtWidgets.QComboBox()
        for k, lbl in G.MODES.items():
            self.cb_mode.addItem(lbl, k)
        def spin(lo, hi, step, dec, val=0.0, suffix=''):
            s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setSingleStep(step); s.setDecimals(dec)
            s.setValue(val); s.setSuffix(suffix); s.setKeyboardTracking(False); return s
        self.sp_dx = spin(-20000, 20000, 1, 1, suffix=' px'); self.sp_dy = spin(-20000, 20000, 1, 1, suffix=' px')
        self.sp_rot = spin(-180, 180, 0.05, 2, suffix=' °'); self.sp_scale = spin(5, 1000, 0.1, 2, 100.0, ' %')
        b_reset = QtWidgets.QPushButton('Reset manual adjustments'); b_reset.clicked.connect(self._reset_adjust)
        fa.addRow('Alignment method', self.cb_mode)
        fa.addRow('X offset', self.sp_dx); fa.addRow('Y offset', self.sp_dy)
        fa.addRow('Fine rotation', self.sp_rot); fa.addRow('Scale', self.sp_scale)
        fa.addRow('', b_reset)
        adv_inner = QtWidgets.QWidget(); adv_inner.setLayout(fa)
        QtWidgets.QVBoxLayout(self.g_adv).addWidget(adv_inner)
        self.g_adv.toggled.connect(adv_inner.setVisible); adv_inner.setVisible(False)

        # --- output
        self.cb_fmt = QtWidgets.QComboBox()
        for lbl, _ in self.FORMATS:
            self.cb_fmt.addItem(lbl)
        self.cb_fmt.currentIndexChanged.connect(self._fmt_changed)
        self.out_edit = QtWidgets.QLineEdit(); self.out_edit.setPlaceholderText('Choose where to save (Browse...)')
        b_out = QtWidgets.QPushButton('Browse...'); b_out.clicked.connect(self._browse_out)
        self.b_save = QtWidgets.QPushButton('Save image with trails')
        f = self.b_save.font(); f.setBold(True); self.b_save.setFont(f); self.b_save.setMinimumHeight(34)
        self.b_save.clicked.connect(self._save); self.b_save.setEnabled(False)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1); self.bar.setValue(0); self.bar.setTextVisible(False)
        self.status = QtWidgets.QLabel(''); self.status.setWordWrap(True)
        g_out = QtWidgets.QGroupBox('Output')
        vo2 = QtWidgets.QVBoxLayout(g_out)
        ro3 = QtWidgets.QHBoxLayout(); ro3.addWidget(self.cb_fmt); ro3.addWidget(self.out_edit, 1); ro3.addWidget(b_out)
        vo2.addLayout(ro3)

        left_inner = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(left_inner)
        for g in (g_img, g_ov, g_al, g_bl, self.g_adv, g_out):
            vl.addWidget(g)
        vl.addWidget(self.b_save); vl.addWidget(self.bar); vl.addWidget(self.status); vl.addStretch()
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(left_inner); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setMinimumWidth(400); scroll.setMaximumWidth(500)

        # --- preview
        self.preview = Preview()
        self.chk_hide = QtWidgets.QCheckBox('Hide trails'); self.chk_hide.toggled.connect(self._schedule)
        b_fit = QtWidgets.QPushButton('Fit'); b_fit.clicked.connect(self.preview.fit)
        prow = QtWidgets.QHBoxLayout()
        prow.addWidget(QtWidgets.QLabel('Preview  (wheel = zoom, drag = pan, double-click = fit)'))
        prow.addStretch(); prow.addWidget(self.chk_hide); prow.addWidget(b_fit)
        right = QtWidgets.QWidget(); vr = QtWidgets.QVBoxLayout(right); vr.addLayout(prow); vr.addWidget(self.preview, 1)

        split = QtWidgets.QSplitter(); split.addWidget(scroll); split.addWidget(right); split.setStretchFactor(1, 1)
        QtWidgets.QVBoxLayout(self).addWidget(split)

        # live updates
        self.sl_op.valueChanged.connect(lambda v: (self.lb_op.setText(f'{v}%'), self._schedule()))
        for w_ in (self.cb_rot, self.cb_mode):
            w_.currentIndexChanged.connect(self._replace)
        for w_ in (self.chk_mh, self.chk_mv):
            w_.toggled.connect(self._replace)
        for w_ in (self.sp_dx, self.sp_dy, self.sp_rot, self.sp_scale):
            w_.valueChanged.connect(self._replace)
        self.g_adv.toggled.connect(self._replace)

    # ---- inputs -----------------------------------------------------------------------------
    def set_step1_result(self, overlay, geo, masters=None):
        self.ov_step1 = (overlay, geo)
        self.r_step1.setEnabled(True)
        self.r_step1.setChecked(True)
        self.masters = list(masters or [])
        self.b_auto.setEnabled(bool(self.masters))
        self.b_auto.setText(f'Use autostretched masters ({len(self.masters)})' if self.masters
                            else 'Use autostretched masters')
        self._sources_changed()

    def _use_autostretch(self):
        if not self.masters or (self.thread is not None and self._thread_running()):
            return
        self.b_auto.setEnabled(False); self.bar.setRange(0, 0)
        self.status.setText('Building autostretched image from the masters...')
        self._busy(True)
        self.thread = QtCore.QThread(self)
        self.sworker = StretchWorker(self.masters)
        self.sworker.moveToThread(self.thread)
        self.thread.started.connect(self.sworker.run)
        self.sworker.progress.connect(lambda f, m: self.status.setText(m))
        self.sworker.done.connect(self._autostretch_done); self.sworker.failed.connect(self._autostretch_failed)
        for s in (self.sworker.done, self.sworker.failed):
            s.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _thread_running(self):
        try:
            return self.thread.isRunning()
        except RuntimeError:
            return False

    def _autostretch_done(self, rgb, meta, desc):
        self._busy(False); self.bar.setRange(0, 1); self.bar.setValue(1); self.b_auto.setEnabled(True)
        self.image, self.image_meta = rgb, dict(meta or {}, icc=None)
        self.image_meta['shape'] = rgb.shape[:2]
        self.image_path = self.masters[0]
        self.save_base = os.path.join(os.path.dirname(self.masters[0]), 'autostretch_trails')
        self.img_edit.setText(f'Autostretch: {desc}')
        h, w = rgb.shape[:2]
        self.img_info.setText(f'{w}×{h} · {desc} · quick preview stretch, not a processed image')
        self.status.setText('Autostretched image ready.')
        self._sources_changed()

    def _autostretch_failed(self, msg):
        self._busy(False); self.bar.setRange(0, 1); self.bar.setValue(0); self.b_auto.setEnabled(True)
        self.status.setText('Autostretch failed.')
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Critical, APP_NAME, msg.split('\n\n')[0], parent=self)
        box.setDetailedText(msg); box.exec()

    def handle_drop(self, paths):
        for p in paths:
            if os.path.splitext(p)[1].lower() not in imageio.FINISHED_EXT:
                continue
            if _is_trails_file(p):
                self._load_overlay(p)
            else:
                self._load_image(p)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.handle_drop([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

    def _browse_image(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Open finished image', '', 'Images (*.tif *.tiff *.png *.jpg *.jpeg *.xisf *.fit *.fits *.fts);;All files (*)')
        if p:
            self._load_image(p)

    def _browse_overlay(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Open trails overlay', '', 'Trails overlay (*.png *.tif *.tiff);;All files (*)')
        if p:
            self._load_overlay(p)

    def _busy(self, on):
        if on:
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        else:
            QtWidgets.QApplication.restoreOverrideCursor()

    def _load_image(self, p):
        self._busy(True)
        try:
            self.image, self.image_meta = imageio.read_color(p)
        except Exception as e:  # noqa: BLE001
            self._busy(False)
            QtWidgets.QMessageBox.critical(self, APP_NAME, f'Could not open {os.path.basename(p)}:\n{e}')
            return
        self._busy(False)
        self.image_path = p
        self.save_base = None
        self.img_edit.setText(p)
        h, w = self.image.shape[:2]
        bits = [f'{w}×{h}']
        if G.astrometry(self.image_meta) is not None:
            bits.append('plate solved')
        ps = G.pixscale(self.image_meta)
        if ps:
            bits.append(f'{ps:.3f}″/px')
        if self.image_meta.get('icc'):
            bits.append('colour profile kept')
        self.img_info.setText(' · '.join(bits))
        self._sources_changed()

    def _load_overlay(self, p):
        self._busy(True)
        try:
            self.ov_file = imageio.read_overlay(p)
        except Exception as e:  # noqa: BLE001
            self._busy(False)
            QtWidgets.QMessageBox.critical(self, APP_NAME, f'Could not open {os.path.basename(p)}:\n{e}')
            return
        self._busy(False)
        self.ov_edit.setText(p)
        self.r_file.setChecked(True)
        self._sources_changed()

    def _overlay(self):
        if self.r_step1.isChecked() and self.ov_step1 is not None:
            return self.ov_step1
        return self.ov_file

    def _sources_changed(self):
        ov = self._overlay()
        if ov is not None:
            a, geo = ov
            bits = [f'{a.shape[1]}×{a.shape[0]}']
            if geo and G.astrometry(geo) is not None:
                bits.append('plate solution included')
            if geo and G.pixscale(geo):
                bits.append(f'{G.pixscale(geo):.3f}″/px')
            if not geo:
                bits.append('no stack metadata (older file): centred placement')
            self.ov_info.setText(' · '.join(bits))
        else:
            self.ov_info.setText('')
        if self.image is not None and ov is not None:
            self.cache = compose.PreviewCache(self.image, ov[0])
            self._replace(fit=True)
        elif self.image is not None:
            self.preview.set_image(compose.block_mean(self.image, max(1, int(np.ceil(max(self.image.shape[:2]) / 1600)))))
        self.b_save.setEnabled(self.image is not None and ov is not None)

    # ---- placement + preview -----------------------------------------------------------------
    def _adjust(self):
        a = dict(rot90=self.cb_rot.currentIndex(), mirror_h=self.chk_mh.isChecked(), mirror_v=self.chk_mv.isChecked())
        if self.g_adv.isChecked():
            a.update(fine_deg=self.sp_rot.value(), scale_pct=self.sp_scale.value(),
                     dx=self.sp_dx.value(), dy=self.sp_dy.value())
        return a

    def _replace(self, *_, fit=False):
        ov = self._overlay()
        if self.image is None or ov is None:
            return
        mode = self.cb_mode.currentData() if self.g_adv.isChecked() else 'auto'
        self.A, method, detail = compose.placement(ov[0].shape, ov[1], self.image.shape[:2], self.image_meta,
                                                   mode, self._adjust())
        icon = {'astrometric': '✔ ', 'scale': '◐ ', 'centre': '◯ ', 'none': '◯ '}.get(method, '')
        hint = '' if method == 'astrometric' else '  (use Advanced → offsets if it needs nudging)'
        self.align_info.setText(icon + detail + hint)
        self._fit_next = fit
        self._schedule()

    def _schedule(self, *_):
        self._timer.start()

    def _render(self):
        if self.cache is None or self.A is None:
            return
        if self.chk_hide.isChecked():
            img = self.cache.img
        else:
            img = self.cache.render(self.A, self.sl_op.value() / 100.0, self.color)
        self.preview.set_image(img, keep_view=not getattr(self, '_fit_next', False))
        self._fit_next = False

    def _set_color(self, c, render=True):
        self.color = tuple(float(x) for x in c)
        r, g, b = (int(255 * x) for x in self.color)
        self.b_color.setStyleSheet(f'background-color: rgb({r},{g},{b}); border: 1px solid #555; min-height: 18px;')
        if render:
            self._schedule()

    def _pick_color(self):
        r, g, b = (int(255 * x) for x in self.color)
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(r, g, b), self, 'Trail colour')
        if c.isValid():
            self._set_color((c.redF(), c.greenF(), c.blueF()))

    def _reset_adjust(self):
        for s, v in ((self.sp_dx, 0.0), (self.sp_dy, 0.0), (self.sp_rot, 0.0), (self.sp_scale, 100.0)):
            s.blockSignals(True); s.setValue(v); s.blockSignals(False)
        self.cb_mode.setCurrentIndex(0)
        self._replace()

    # ---- output ------------------------------------------------------------------------------
    def _ext(self):
        return self.FORMATS[self.cb_fmt.currentIndex()][1]

    def _fmt_changed(self):
        t = self.out_edit.text().strip()
        if t:
            self.out_edit.setText(os.path.splitext(t)[0] + self._ext())

    def _browse_out(self):
        start = self.out_edit.text().strip()
        if not start and self.save_base:
            start = self.save_base + self._ext()
        elif not start and self.image_path:
            base = os.path.splitext(os.path.basename(self.image_path))[0]
            start = os.path.join(os.path.dirname(self.image_path), base + '_trails' + self._ext())
        lbl, ext = self.FORMATS[self.cb_fmt.currentIndex()]
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save image with trails', start, f'{lbl} (*{ext})')
        if p:
            if os.path.splitext(p)[1].lower() not in (ext, '.tiff', '.jpeg'):
                p = os.path.splitext(p)[0] + ext
            self.out_edit.setText(p)
        return bool(p)

    def _save(self):
        ov = self._overlay()
        if self.image is None or ov is None or self.A is None:
            return
        if not self.out_edit.text().strip() and not self._browse_out():
            return
        out = self.out_edit.text().strip()
        if self.image_path and os.path.abspath(out) == os.path.abspath(self.image_path):
            QtWidgets.QMessageBox.warning(self, APP_NAME, 'Choose a different file name. The original image is never overwritten.')
            return
        self.b_save.setEnabled(False); self.bar.setRange(0, 0); self.status.setText('Saving...')
        self.thread = QtCore.QThread(self)
        self.worker = SaveWorker(self.image, ov[0], self.A, self.sl_op.value() / 100.0, self.color, out,
                                 self.image_meta.get('icc'))
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.done.connect(self._saved); self.worker.failed.connect(self._save_failed)
        for s in (self.worker.done, self.worker.failed):
            s.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _saved(self, path):
        self.bar.setRange(0, 1); self.bar.setValue(1); self.b_save.setEnabled(True)
        self.status.setText(f'Saved {path}')

    def _save_failed(self, msg):
        self.bar.setRange(0, 1); self.bar.setValue(0); self.b_save.setEnabled(True)
        self.status.setText('Saving failed.')
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Critical, APP_NAME, msg.split('\n\n')[0], parent=self)
        box.setDetailedText(msg); box.exec()


# ---------------------------------------------------------------------------------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, initial_files=()):
        super().__init__()
        self.setWindowTitle(f'{APP_NAME} {__version__}')
        self.resize(1280, 800)
        self.thread = None
        self.worker = None
        self.last_output = None
        self._out_user_set = False

        # --- inputs
        self.files = FileList()
        self.files.changed.connect(self._inputs_changed)
        b_add = QtWidgets.QPushButton('Add files...')
        b_add.clicked.connect(self._browse_inputs)
        b_rem = QtWidgets.QPushButton('Remove')
        b_rem.clicked.connect(self._remove_selected)
        b_clr = QtWidgets.QPushButton('Clear')
        b_clr.clicked.connect(self._clear)
        row = QtWidgets.QHBoxLayout(); row.addWidget(b_add); row.addWidget(b_rem); row.addWidget(b_clr)
        self.cb_combine = QtWidgets.QComboBox()
        for key, label in pipeline.COMBINE.items():
            self.cb_combine.addItem(label, key)
        self.cb_combine.setToolTip('How trails from several files are merged into one overlay.')
        crow = QtWidgets.QHBoxLayout(); crow.addWidget(QtWidgets.QLabel('Combine:')); crow.addWidget(self.cb_combine, 1)
        self.chk_masters = QtWidgets.QCheckBox('Inputs are masters (use embedded rejection map)')
        self.chk_masters.setToolTip('Load integrated masters directly. The high-rejection map that\n'
                                    'ImageIntegration / WBPP embeds in the file is extracted and used.\n'
                                    '(Masters are also recognised automatically when this is off.)')
        g_in = QtWidgets.QGroupBox('Rejection maps or masters')
        v = QtWidgets.QVBoxLayout(g_in); v.addWidget(self.files); v.addLayout(row); v.addWidget(self.chk_masters); v.addLayout(crow)

        # --- output
        self.r_tiff = QtWidgets.QRadioButton('16-bit TIFF (linear)')
        self.r_png = QtWidgets.QRadioButton('16-bit PNG (stretched)')
        self.r_png.setChecked(True)
        self.r_tiff.toggled.connect(self._format_changed)
        self.out_edit = QtWidgets.QLineEdit()
        self.out_edit.setPlaceholderText('Choose where to save (Browse...)')
        self._confirmed_by_dialog = False
        self.out_edit.textEdited.connect(self._out_typed)
        b_out = QtWidgets.QPushButton('Browse...')
        b_out.clicked.connect(self._browse_output)
        orow = QtWidgets.QHBoxLayout(); orow.addWidget(self.out_edit); orow.addWidget(b_out)
        g_out = QtWidgets.QGroupBox('Output')
        vo = QtWidgets.QVBoxLayout(g_out)
        frow = QtWidgets.QHBoxLayout(); frow.addWidget(self.r_png); frow.addWidget(self.r_tiff); frow.addStretch()
        vo.addLayout(frow); vo.addLayout(orow)

        # --- advanced
        self.g_adv = QtWidgets.QGroupBox('Advanced')
        self.g_adv.setCheckable(True); self.g_adv.setChecked(False)
        fa = QtWidgets.QFormLayout()
        self.sp_sig = QtWidgets.QDoubleSpinBox(); self.sp_sig.setRange(1.5, 8.0); self.sp_sig.setSingleStep(0.5)
        self.sp_sig.setValue(detect.DEFAULTS['real_sigma'])
        self.sp_sig.setToolTip('Lower finds fainter trails (and more false ones); higher is stricter.')
        self.sp_len = QtWidgets.QSpinBox(); self.sp_len.setRange(100, 3000); self.sp_len.setSingleStep(50)
        self.sp_len.setSuffix(' px'); self.sp_len.setValue(detect.DEFAULTS['min_seg_px'])
        self.sp_len.setToolTip('Shortest trail segment that is kept.')
        self.sp_gap = QtWidgets.QSpinBox(); self.sp_gap.setRange(0, 5000); self.sp_gap.setSingleStep(100)
        self.sp_gap.setSuffix(' px'); self.sp_gap.setValue(detect.DEFAULTS['gap_px'])
        self.sp_gap.setToolTip('Gaps along a trail up to this length are bridged in normal sky.\n'
                               'Bright nebula cores (where trails leave no mark) are bridged automatically.')
        fa.addRow('Detection threshold (sigma)', self.sp_sig)
        fa.addRow('Minimum trail length', self.sp_len)
        fa.addRow('Bridge gaps up to', self.sp_gap)
        inner = QtWidgets.QWidget(); inner.setLayout(fa)
        va = QtWidgets.QVBoxLayout(self.g_adv); va.addWidget(inner)
        self.g_adv.toggled.connect(inner.setVisible); inner.setVisible(False)

        # --- run controls
        self.b_run = QtWidgets.QPushButton('Run')
        self.b_run.setDefault(True)
        f = self.b_run.font(); f.setBold(True); self.b_run.setFont(f)
        self.b_run.setMinimumHeight(34)
        self.b_run.clicked.connect(self._run)
        self.b_cancel = QtWidgets.QPushButton('Cancel')
        self.b_cancel.setEnabled(False)
        self.b_cancel.clicked.connect(self._cancel)
        rrow = QtWidgets.QHBoxLayout(); rrow.addWidget(self.b_run, 2); rrow.addWidget(self.b_cancel, 1)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000); self.bar.setTextVisible(False)
        self.status = QtWidgets.QLabel('Add one or more rejection maps to start.')
        self.status.setWordWrap(True)
        self.logbox = QtWidgets.QPlainTextEdit(); self.logbox.setReadOnly(True)
        self.logbox.setMaximumBlockCount(500)
        self.logbox.setFixedHeight(110)

        left = QtWidgets.QWidget()
        vl = QtWidgets.QVBoxLayout(left)
        vl.addWidget(g_in, 1); vl.addWidget(g_out); vl.addWidget(self.g_adv)
        vl.addLayout(rrow); vl.addWidget(self.bar); vl.addWidget(self.status); vl.addWidget(self.logbox)
        left.setMinimumWidth(380); left.setMaximumWidth(480)

        # --- preview
        self.preview = Preview()
        self.b_fit = QtWidgets.QPushButton('Fit')
        self.b_fit.clicked.connect(self.preview.fit)
        self.b_100 = QtWidgets.QPushButton('1:1')
        self.b_100.clicked.connect(self.preview.one_to_one)
        self.b_open = QtWidgets.QPushButton('Show in folder')
        self.b_open.setEnabled(False)
        self.b_open.clicked.connect(self._show_in_folder)
        self.prev_note = QtWidgets.QLabel('')
        prow = QtWidgets.QHBoxLayout()
        prow.addWidget(QtWidgets.QLabel('Preview  (wheel = zoom, drag = pan, double-click = fit)'))
        self.b_to2 = QtWidgets.QPushButton('Add to image →')
        self.b_to2.setEnabled(False)
        self.b_to2.setToolTip('Linear-add these trails onto your finished image (step 2)')
        self.b_to2.clicked.connect(lambda: self.tabs.setCurrentIndex(1))
        prow.addStretch(); prow.addWidget(self.prev_note); prow.addWidget(self.b_fit); prow.addWidget(self.b_100)
        prow.addWidget(self.b_open); prow.addWidget(self.b_to2)
        right = QtWidgets.QWidget()
        vr = QtWidgets.QVBoxLayout(right); vr.addLayout(prow); vr.addWidget(self.preview, 1)

        split = QtWidgets.QSplitter()
        split.addWidget(left); split.addWidget(right); split.setStretchFactor(1, 1)
        self.overlay_tab = OverlayTab()
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(split, '1 · Extract trails')
        self.tabs.addTab(self.overlay_tab, '2 · Add to image')
        self.setCentralWidget(self.tabs)
        self.setAcceptDrops(True)

        if initial_files:
            self.files.add_paths(list(initial_files))

    # window-level drop (anywhere in the window)
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if self.tabs.currentIndex() == 1:
            self.overlay_tab.handle_drop(paths)
        else:
            self.files.add_paths(paths)

    # --- helpers
    def _fmt(self):
        return 'tiff' if self.r_tiff.isChecked() else 'png'

    def _inputs_changed(self):
        n = self.files.count()
        self.status.setText(f'{n} file(s) ready.' if n else 'Add one or more rejection maps to start.')

    def _out_typed(self, _text):
        self._out_user_set = True
        self._confirmed_by_dialog = False

    def _format_changed(self):
        t = self.out_edit.text().strip()
        if t:
            base, ext = os.path.splitext(t)
            new_ext = pipeline.FORMATS[self._fmt()][1]
            if ext.lower() in ('.tif', '.tiff', '.png', ''):
                self.out_edit.setText(base + new_ext)

    def _browse_inputs(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self, 'Add rejection maps', '', 'FITS / XISF (*.fit *.fits *.fts *.xisf);;All files (*)')
        self.files.add_paths(paths)

    def _remove_selected(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))
        self._inputs_changed()

    def _clear(self):
        self.files.clear(); self._out_user_set = False
        self._inputs_changed()

    def _browse_output(self):
        fmt = self._fmt()
        filt = 'TIFF (*.tif *.tiff)' if fmt == 'tiff' else 'PNG (*.png)'
        start = self.out_edit.text() or (pipeline.default_output(self.files.paths()[0], fmt) if self.files.count() else '')
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save overlay as', start, filt)
        if p:
            self.out_edit.setText(p); self._out_user_set = True
            self._confirmed_by_dialog = True      # the Save dialog already asked about overwriting
        return bool(p)

    def _show_in_folder(self):
        if self.last_output and os.path.exists(self.last_output):
            QtCore.QProcess.startDetached('explorer', ['/select,', os.path.normpath(self.last_output)])

    def _set_running(self, running):
        self.b_run.setEnabled(not running)
        self.b_cancel.setEnabled(running)
        for w in (self.files, self.r_png, self.r_tiff, self.out_edit, self.g_adv, self.cb_combine, self.chk_masters):
            w.setEnabled(not running)

    # --- run
    def _run(self):
        files = self.files.paths()
        if not files:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Add at least one FITS or XISF rejection map first.')
            return
        if not self.out_edit.text().strip():
            if not self._browse_output():         # no save location yet: ask for one
                return
        out = self.out_edit.text().strip()
        ext = pipeline.FORMATS[self._fmt()][1]
        if os.path.splitext(out)[1].lower() not in ((ext, '.tiff') if ext == '.tif' else (ext,)):
            out = os.path.splitext(out)[0] + ext
        self.out_edit.setText(out)
        if os.path.exists(out) and not self._confirmed_by_dialog:
            r = QtWidgets.QMessageBox.question(self, APP_NAME, f'{os.path.basename(out)} already exists. Overwrite it?')
            if r != QtWidgets.QMessageBox.Yes:
                return
        params = {}
        if self.g_adv.isChecked():
            params = dict(real_sigma=self.sp_sig.value(), min_seg_px=self.sp_len.value(), gap_px=self.sp_gap.value())
        self.logbox.clear()
        self.bar.setValue(0)
        self._set_running(True)
        self.thread = QtCore.QThread(self)
        self.worker = Worker(files, out, self._fmt(), params, self.cb_combine.currentData(),
                             self.chk_masters.isChecked())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.logbox.appendPlainText)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        for sig in (self.worker.done, self.worker.failed, self.worker.cancelled):
            sig.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _cancel(self):
        if self.worker:
            self.worker.cancel()
            self.status.setText('Cancelling...')
            self.b_cancel.setEnabled(False)

    def _on_progress(self, frac, msg):
        self.bar.setValue(int(frac * 1000))
        self.status.setText(msg)

    def _on_done(self, res, out, geo):
        self._set_running(False)
        self.last_output = out
        self.b_open.setEnabled(True)
        self.b_to2.setEnabled(True)
        self.bar.setValue(1000)
        self.status.setText(f'Saved {out}')
        if self._fmt() == 'tiff':
            # linear data is dark; preview it with the PNG look so it's inspectable
            disp = np.interp(res, detect.LOOK_X, detect.LOOK_Y) / detect.LOOK_Y[-1]
            self.prev_note.setText('linear TIFF shown with display stretch')
            look = np.interp(res, detect.LOOK_X, detect.LOOK_Y).astype(np.float32)
        else:
            disp = res
            self.prev_note.setText('')
            look = res
        self.preview.set_image(disp)
        masters = [f for f in self.files.paths()
                   if self.chk_masters.isChecked() or imageio.has_embedded_rejection(f)]
        self.overlay_tab.set_step1_result(look, geo, masters)   # step 2 blends the display look

    def _on_failed(self, msg):
        self._set_running(False)
        self.status.setText('Failed. See details.')
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Critical, APP_NAME, msg.split('\n\n')[0], parent=self)
        box.setDetailedText(msg)
        box.exec()

    def _on_cancelled(self):
        self._set_running(False)
        self.bar.setValue(0)
        self.status.setText('Cancelled.')

    def closeEvent(self, e):
        if self.thread is not None:
            try:
                running = self.thread.isRunning()
            except RuntimeError:
                running = False
            if running:
                self.worker.cancel()
                self.thread.quit(); self.thread.wait(10000)
        super().closeEvent(e)


def apply_theme(app):
    """Dark Fusion theme."""
    app.setStyle('Fusion')
    pal = QtGui.QPalette()
    for role, col in [(QtGui.QPalette.Window, (37, 37, 38)), (QtGui.QPalette.WindowText, (220, 220, 220)),
                      (QtGui.QPalette.Base, (28, 28, 28)), (QtGui.QPalette.AlternateBase, (40, 40, 42)),
                      (QtGui.QPalette.Text, (220, 220, 220)), (QtGui.QPalette.Button, (50, 50, 52)),
                      (QtGui.QPalette.ButtonText, (220, 220, 220)), (QtGui.QPalette.Highlight, (64, 120, 200)),
                      (QtGui.QPalette.HighlightedText, (255, 255, 255)), (QtGui.QPalette.ToolTipBase, (50, 50, 52)),
                      (QtGui.QPalette.ToolTipText, (220, 220, 220)), (QtGui.QPalette.PlaceholderText, (130, 130, 130))]:
        pal.setColor(role, QtGui.QColor(*col))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(110, 110, 110))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(110, 110, 110))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(110, 110, 110))
    app.setPalette(pal)


def main(argv=None):
    argv = sys.argv if argv is None else argv
    QtWidgets.QApplication.setHighDpiScaleFactorRoundingPolicy(
        QtCore.Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QtWidgets.QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setStyle('Fusion')
    # window / taskbar icon: bundled next to the code in the exe (PyInstaller _MEIPASS),
    # assets/ in the source tree otherwise
    base = getattr(sys, '_MEIPASS', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    icon_path = os.path.join(base, 'assets', 'icon.png')
    if os.path.exists(icon_path):
        app.setWindowIcon(QtGui.QIcon(icon_path))
    if sys.platform == 'win32':          # own taskbar group/icon instead of python's
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('SatelliteRejectionOverlay')
        except Exception:  # noqa: BLE001
            pass
    apply_theme(app)
    files = [a for a in argv[1:] if os.path.exists(a)]
    w = MainWindow(files)
    w.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
