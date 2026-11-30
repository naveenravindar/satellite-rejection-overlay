"""PySide6 window: drop rejection maps in, get one trails overlay out."""
import os
import sys
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__, imageio, pipeline, detect, compose, stretch, classify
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
        self.ov_class = None                                # (colour-by-class RGB, geometry) from step 3
        self.class_src = None                               # (results, trail image, geometry), built on demand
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
        self.r_class = QtWidgets.QRadioButton('Classified trails, coloured by class (step 3)')
        self.r_class.setEnabled(False)
        self.r_class.setToolTip('Available after classifying in step 3')
        self.r_file = QtWidgets.QRadioButton('From file:')
        self.r_file.setChecked(True)
        self.ov_edit = QtWidgets.QLineEdit(); self.ov_edit.setReadOnly(True)
        self.ov_edit.setPlaceholderText('trails overlay PNG/TIFF saved by step 1')
        b_ov = QtWidgets.QPushButton('Browse...'); b_ov.clicked.connect(self._browse_overlay)
        self.ov_info = QtWidgets.QLabel(''); self.ov_info.setWordWrap(True); self.ov_info.setStyleSheet('color: #9aa0a6')
        for rb in (self.r_step1, self.r_class, self.r_file):
            rb.toggled.connect(self._sources_changed)
        g_ov = QtWidgets.QGroupBox('Trails')
        vo = QtWidgets.QVBoxLayout(g_ov); vo.addWidget(self.r_step1); vo.addWidget(self.r_class)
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
        self.b_white = b_white = QtWidgets.QPushButton('White'); b_white.clicked.connect(lambda: self._set_color((1.0, 1.0, 1.0)))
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

    def set_class_overlay(self, rgb, geo):
        self.ov_class = (rgb, geo)
        self.r_class.setEnabled(True); self.r_class.setChecked(True)
        self._sources_changed()

    def set_class_source(self, results, gray, geo):
        """Step 3 finished classifying: offer the trails coloured by class as a source here."""
        self.class_src = (results, gray, geo) if (results and gray is not None) else None
        self.ov_class = None
        self.r_class.setEnabled(self.class_src is not None)
        if self.r_class.isChecked():
            self._sources_changed()

    def _is_class(self):
        return self.r_class.isChecked() and (self.ov_class is not None or self.class_src is not None)

    def _color(self):
        return (1.0, 1.0, 1.0) if self._is_class() else self.color   # class colours come from the overlay

    def _overlay(self):
        if self._is_class():
            if self.ov_class is None and self.class_src is not None:
                results, gray, geo = self.class_src
                QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
                try:
                    self.ov_class = (classify.class_overlay(gray, results), geo)
                finally:
                    QtWidgets.QApplication.restoreOverrideCursor()
            return self.ov_class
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
            if self._is_class():
                bits.append('coloured by class (legend in step 3)')
            self.ov_info.setText(' · '.join(bits))
        else:
            self.ov_info.setText('')
        for w_ in (self.b_color, self.b_white):
            w_.setEnabled(not self._is_class())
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
        self.A, method, detail = compose.placement(ov[0].shape[:2], ov[1], self.image.shape[:2], self.image_meta,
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
            img = self.cache.render(self.A, self.sl_op.value() / 100.0, self._color())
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
        self.worker = SaveWorker(self.image, ov[0], self.A, self.sl_op.value() / 100.0, self._color(), out,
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
def _utc_qdt(iso):
    """'YYYY-MM-DDTHH:MM:SS' (UTC) -> QDateTime in UTC (not reinterpreted as local time)."""
    d = QtCore.QDateTime.fromString(str(iso)[:19], 'yyyy-MM-ddTHH:mm:ss')
    return QtCore.QDateTime(d.date(), d.time(), QtCore.QTimeZone.utc())


def settings():
    return QtCore.QSettings('SatelliteRejectionOverlay', 'SatelliteRejectionOverlay')


class FuncWorker(QtCore.QObject):
    """Runs fn(progress=..., cancel=...) in a thread; emits done(result) or failed(message)."""
    progress = QtCore.Signal(float, str)
    done = QtCore.Signal(object)
    failed = QtCore.Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self._cancel = False

    def cancel(self):
        self._cancel = True

    @QtCore.Slot()
    def run(self):
        try:
            self.done.emit(self.fn(lambda f, m='': self.progress.emit(f, m), lambda: self._cancel))
        except Exception as e:  # noqa: BLE001
            self.failed.emit(f'{e}\n\n{traceback.format_exc()}')


class RoseWidget(QtWidgets.QWidget):
    """Polar plot of trail position angles (axial: each trail is a line through the centre).
    North up, east left (sky view). Shaded wedges = angles each class predicts."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(260, 260)
        self.results = []; self.bands = {}; self.highlight = None; self.message = ''

    def set_data(self, results, bands, highlight=None, message=''):
        self.results, self.bands, self.highlight, self.message = results, bands, highlight, message
        self.update()

    def paintEvent(self, e):
        p = QtGui.QPainter(self); p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), QtGui.QColor(24, 24, 26))
        R = min(self.width(), self.height()) / 2 - 22
        c = QtCore.QPointF(self.width() / 2, self.height() / 2)

        def vec(pa, r):
            t = np.radians(pa)
            return QtCore.QPointF(c.x() - r * np.sin(t), c.y() - r * np.cos(t))
        # predicted bands
        used = {r['best'] for r in self.results}
        for key, mask in self.bands.items():
            if key not in used:
                continue
            col = QtGui.QColor(*classify.color_of(key)); col.setAlpha(40)
            p.setPen(QtCore.Qt.NoPen); p.setBrush(col)
            for deg in np.nonzero(mask)[0]:
                for base in (deg, deg + 180):
                    path = QtGui.QPainterPath(c)
                    for a in (base, base + 1):
                        path.lineTo(vec(a, R))
                    path.closeSubpath(); p.drawPath(path)
        # rings + labels
        p.setBrush(QtCore.Qt.NoBrush); p.setPen(QtGui.QPen(QtGui.QColor(90, 90, 95), 1))
        p.drawEllipse(c, R, R); p.drawEllipse(c, R / 2, R / 2)
        for pa in (0, 45, 90, 135):
            p.drawLine(vec(pa, R), vec(pa + 180, R))
        p.setPen(QtGui.QColor(200, 200, 205))
        for lbl, pa in (('N', 0), ('E', 90), ('S', 180), ('W', 270)):
            q = vec(pa, R + 12); p.drawText(QtCore.QRectF(q.x() - 8, q.y() - 8, 16, 16), QtCore.Qt.AlignCenter, lbl)
        # trails
        for r in self.results:
            col = QtGui.QColor(*classify.color_of(r['best']))
            w = 3.0 if self.highlight == r['index'] else 1.4
            if self.highlight is not None and self.highlight != r['index']:
                col.setAlpha(110)
            p.setPen(QtGui.QPen(col, w)); p.drawLine(vec(r['pa'], R), vec(r['pa'] + 180, R))
        if self.message:
            p.setPen(QtGui.QColor(200, 200, 205))
            p.drawText(QtCore.QRectF(c.x() - R * 0.8, c.y() - 30, R * 1.6, 60),
                       QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, self.message)
        p.end()


class ClassifyTab(QtWidgets.QWidget):
    """Step 3: classify every trail by its sky position angle."""
    classified = QtCore.Signal(object, object, object)      # (results, trail image, geometry) -> step 2

    def __init__(self):
        super().__init__()
        self.geo_step1 = None; self.geo_file = None
        self.gray_step1 = None; self.gray_file = None       # trails overlay images (for colour-by-class)
        self.dates_needed = False
        self.masters = []
        self.bg = None; self.bg_meta = None; self.bg_path = None; self.bg_label = ''   # image to overlay on
        self.bg_small = None; self.bg_k = 1; self.bg_A = None; self._bg_key = None
        self.highlight = None
        self.results = []; self.summary = {}; self.bands = {}
        self.thread = None; self.worker = None
        st = settings()

        # --- trails source
        self.r_step1 = QtWidgets.QRadioButton('From step 1 (last run)'); self.r_step1.setEnabled(False)
        self.r_file = QtWidgets.QRadioButton('From file:'); self.r_file.setChecked(True)
        self.ov_edit = QtWidgets.QLineEdit(); self.ov_edit.setReadOnly(True)
        self.ov_edit.setPlaceholderText('trails overlay saved by step 1')
        b_ov = QtWidgets.QPushButton('Browse...'); b_ov.clicked.connect(self._browse_overlay)
        self.src_info = QtWidgets.QLabel(''); self.src_info.setWordWrap(True); self.src_info.setStyleSheet('color: #9aa0a6')
        for rb in (self.r_step1, self.r_file):
            rb.toggled.connect(self._source_changed)
        g_src = QtWidgets.QGroupBox('Trails')
        v = QtWidgets.QVBoxLayout(g_src); v.addWidget(self.r_step1)
        r = QtWidgets.QHBoxLayout(); r.addWidget(self.r_file); r.addWidget(self.ov_edit, 1); r.addWidget(b_ov)
        v.addLayout(r); v.addWidget(self.src_info)

        # --- plate solution
        self.sol_info = QtWidgets.QLabel('No trails loaded.'); self.sol_info.setWordWrap(True)
        self.key_edit = QtWidgets.QLineEdit(); self.key_edit.setEchoMode(QtWidgets.QLineEdit.Password)
        self.key_edit.setPlaceholderText('astrometry.net API key')
        self.key_edit.setText(st.value('astrometry_api_key', '', str))
        self.chk_key = QtWidgets.QCheckBox('Remember'); self.chk_key.setChecked(bool(self.key_edit.text()))
        self.chk_key.setToolTip('Store the key in your Windows user settings for next time.')
        lk = QtWidgets.QLabel('<a href="https://nova.astrometry.net/api_help">Get a free key</a>')
        lk.setOpenExternalLinks(True)
        self.b_solve = QtWidgets.QPushButton('Plate-solve with astrometry.net'); self.b_solve.clicked.connect(self._solve)
        self.b_solve_other = QtWidgets.QPushButton('Solve from another image of this frame...')
        self.b_solve_other.setToolTip('e.g. the integrated image or a registered sub, if the stack image has no stars')
        self.b_solve_other.clicked.connect(lambda: self._solve(pick=True))
        g_sol = QtWidgets.QGroupBox('Plate solution')
        vs = QtWidgets.QVBoxLayout(g_sol); vs.addWidget(self.sol_info)
        rk = QtWidgets.QHBoxLayout(); rk.addWidget(self.key_edit, 1); rk.addWidget(self.chk_key); vs.addLayout(rk)
        vs.addWidget(lk); vs.addWidget(self.b_solve); vs.addWidget(self.b_solve_other)

        # --- observation
        def dt_edit():
            d = QtWidgets.QDateTimeEdit(); d.setDisplayFormat('yyyy-MM-dd HH:mm'); d.setCalendarPopup(True)
            d.setTimeSpec(QtCore.Qt.UTC); d.setDateTime(QtCore.QDateTime.currentDateTimeUtc()); return d
        self.dt_start, self.dt_end = dt_edit(), dt_edit()
        self.dt_start.setDateTime(QtCore.QDateTime.currentDateTimeUtc().addDays(-1))

        def dspin(lo, hi, dec, val, suffix):
            s = QtWidgets.QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setValue(val); s.setSuffix(suffix); return s
        self.sp_lat = dspin(-90, 90, 4, st.value('site_lat', 0.0, float), ' °')
        self.sp_lon = dspin(-180, 180, 4, st.value('site_lon', 0.0, float), ' °')
        self.sp_elev = dspin(-500, 9000, 0, st.value('site_elev', 0.0, float), ' m')
        self.sp_lon.setToolTip('East positive, west negative')
        self.obs_info = QtWidgets.QLabel(''); self.obs_info.setWordWrap(True); self.obs_info.setStyleSheet('color: #9aa0a6')
        g_obs = QtWidgets.QGroupBox('Observation (UTC)')
        fo = QtWidgets.QFormLayout(g_obs)
        fo.addRow('From', self.dt_start); fo.addRow('To', self.dt_end)
        fo.addRow('Latitude', self.sp_lat); fo.addRow('Longitude', self.sp_lon); fo.addRow('Elevation', self.sp_elev)
        fo.addRow(self.obs_info)

        # --- run
        self.sp_tol = dspin(0.3, 6, 1, 2.0, ' °'); self.sp_tol.setSingleStep(0.5)
        self.sp_tol.setToolTip('How close a trail angle must be to a predicted angle to count as a match')
        g_run = QtWidgets.QGroupBox('Classify')
        fr = QtWidgets.QFormLayout(g_run); fr.addRow('Match tolerance', self.sp_tol)
        self.b_run = QtWidgets.QPushButton('Classify trails')
        f = self.b_run.font(); f.setBold(True); self.b_run.setFont(f); self.b_run.setMinimumHeight(34)
        self.b_run.clicked.connect(self._classify); self.b_run.setEnabled(False)
        self.b_csv = QtWidgets.QPushButton('Export CSV...'); self.b_csv.setEnabled(False); self.b_csv.clicked.connect(self._export)
        # overlay on an image, right here (class colours, linear add, auto-aligned like step 2)
        self.b_bg_file = QtWidgets.QPushButton('Image file...'); self.b_bg_file.clicked.connect(self._bg_from_file)
        self.b_bg_auto = QtWidgets.QPushButton('Autostretched masters'); self.b_bg_auto.setEnabled(False)
        self.b_bg_auto.clicked.connect(self._bg_from_masters)
        self.b_bg_clear = QtWidgets.QPushButton('Clear'); self.b_bg_clear.clicked.connect(self._bg_clear)
        self.bg_info = QtWidgets.QLabel('Show the trails on your image: none loaded.'); self.bg_info.setWordWrap(True)
        self.bg_info.setStyleSheet('color: #9aa0a6')
        self.sl_bg_op = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.sl_bg_op.setRange(0, 200); self.sl_bg_op.setValue(100)
        self.lb_bg_op = QtWidgets.QLabel('100%'); self.lb_bg_op.setMinimumWidth(40)
        self.sl_bg_op.valueChanged.connect(lambda v: (self.lb_bg_op.setText(f'{v}%'), self._redraw()))
        self.b_bg_save = QtWidgets.QPushButton('Save image with classified trails...'); self.b_bg_save.setEnabled(False)
        self.b_bg_save.clicked.connect(self._bg_save)
        g_img = QtWidgets.QGroupBox('Overlay on image (Linear Dodge / Add)')
        vg = QtWidgets.QVBoxLayout(g_img)
        rb_ = QtWidgets.QHBoxLayout(); rb_.addWidget(self.b_bg_file); rb_.addWidget(self.b_bg_auto); rb_.addWidget(self.b_bg_clear)
        vg.addLayout(rb_); vg.addWidget(self.bg_info)
        ro_ = QtWidgets.QHBoxLayout(); ro_.addWidget(QtWidgets.QLabel('Opacity')); ro_.addWidget(self.sl_bg_op, 1); ro_.addWidget(self.lb_bg_op)
        vg.addLayout(ro_); vg.addWidget(self.b_bg_save)
        for d in (self.dt_start, self.dt_end):
            d.dateTimeChanged.connect(self._dates_edited)
        self.bar = QtWidgets.QProgressBar(); self.bar.setRange(0, 1000); self.bar.setTextVisible(False)
        self.status = QtWidgets.QLabel(''); self.status.setWordWrap(True)

        left_inner = QtWidgets.QWidget(); vl = QtWidgets.QVBoxLayout(left_inner)
        for g in (g_src, g_sol, g_obs, g_run):
            vl.addWidget(g)
        rr = QtWidgets.QHBoxLayout(); rr.addWidget(self.b_run, 2); rr.addWidget(self.b_csv, 1)
        vl.addLayout(rr); vl.addWidget(self.bar); vl.addWidget(self.status); vl.addWidget(g_img); vl.addStretch()
        scroll = QtWidgets.QScrollArea(); scroll.setWidget(left_inner); scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame); scroll.setMinimumWidth(400); scroll.setMaximumWidth(500)

        # --- right: map, legend, rose + table
        self.map = Preview()
        self.legend = QtWidgets.QLabel(''); self.legend.setWordWrap(True); self.legend.setTextFormat(QtCore.Qt.RichText)
        self.rose = RoseWidget()
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(['#', 'Filter', 'Angle (PA)', 'Most likely', 'Also compatible', 'LEO inclination fit'])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setSortingEnabled(True)
        self.table.itemSelectionChanged.connect(self._row_selected)
        top = QtWidgets.QWidget(); vt = QtWidgets.QVBoxLayout(top); vt.setContentsMargins(0, 0, 0, 0)
        vt.addWidget(QtWidgets.QLabel('Trails by class  (click a row below to highlight)')); vt.addWidget(self.map, 1); vt.addWidget(self.legend)
        bottom = QtWidgets.QSplitter(); bottom.addWidget(self.rose); bottom.addWidget(self.table); bottom.setStretchFactor(1, 2)
        right = QtWidgets.QSplitter(QtCore.Qt.Vertical); right.addWidget(top); right.addWidget(bottom)
        right.setStretchFactor(0, 3); right.setStretchFactor(1, 2)
        split = QtWidgets.QSplitter(); split.addWidget(scroll); split.addWidget(right); split.setStretchFactor(1, 1)
        QtWidgets.QVBoxLayout(self).addWidget(split)

    # ---- sources ---------------------------------------------------------------------------
    def set_step1_result(self, geo, gray=None, masters=None):
        self.geo_step1, self.gray_step1 = geo, gray
        self.masters = list(masters or [])
        self.b_bg_auto.setEnabled(bool(self.masters))
        self.r_step1.setEnabled(True); self.r_step1.setChecked(True)
        self._source_changed()

    def _gray(self):
        return self.gray_step1 if (self.r_step1.isChecked() and self.geo_step1) else self.gray_file

    def _browse_overlay(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Open trails overlay', '', 'Trails overlay (*.png *.tif *.tiff)')
        if not p:
            return
        try:
            arr, geo = imageio.read_overlay(p)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, APP_NAME, f'Could not open {os.path.basename(p)}:\n{e}'); return
        if not geo or not geo.get('trails'):
            QtWidgets.QMessageBox.warning(self, APP_NAME, 'That file has no trail list. Overlays saved by version '
                                          '1.2 or later carry one; re-run step 1 to make a new overlay.'); return
        self.geo_file, self.gray_file = geo, arr; self.ov_edit.setText(p); self.r_file.setChecked(True)
        self._source_changed()

    def geo(self):
        return self.geo_step1 if (self.r_step1.isChecked() and self.geo_step1) else self.geo_file

    def _source_changed(self):
        geo = self.geo()
        self.results = []                                    # a new source invalidates old results
        if not geo:
            self.src_info.setText(''); self.b_run.setEnabled(False); self._preview_trails(); return
        n = len(geo.get('trails', []))
        self.src_info.setText(f'{n} trail segments · {geo.get("width")}×{geo.get("height")}')
        o = geo.get('observation') or {}
        got = []
        self.dates_needed = False
        if o.get('start') and o.get('end'):
            self.dt_start.setDateTime(_utc_qdt(o['start']))
            self.dt_end.setDateTime(_utc_qdt(o['end']))
            got.append('dates')
        self.dates_needed = 'dates' not in got
        self._mark_dates()
        if o.get('lat') is not None and o.get('lon') is not None:
            self.sp_lat.setValue(o['lat']); self.sp_lon.setValue(o['lon'])
            if o.get('elev') is not None:
                self.sp_elev.setValue(o['elev'])
            got.append('site')
        missing = [x for x in ('dates', 'site') if x not in got]
        self.obs_info.setText(('Filled from file metadata: ' + ', '.join(got) + '. ' if got else '')
                              + ('Enter the ' + ' and '.join(missing) + ' (not in the files).' if missing else ''))
        self._update_solution()

    def _dates_edited(self, *_):
        if self.dates_needed:
            self.dates_needed = False
            self._mark_dates()

    def _mark_dates(self):
        red = 'QDateTimeEdit { border: 1px solid #e06060; border-radius: 2px; }'
        for d in (self.dt_start, self.dt_end):
            d.setStyleSheet(red if self.dates_needed else '')
            d.setToolTip('Not in the files: set the observation dates' if self.dates_needed else '')

    def _preview_trails(self):
        """Before classifying: all trails in grey on the map, and their sky angles in grey on
        the polar plot when a plate solution is available."""
        geo = self.geo()
        self.results = []; self.b_csv.setEnabled(False)
        self.table.setRowCount(0); self.legend.setText('')
        if not geo or not geo.get('trails'):
            self.rose.set_data([], {})
            self._draw([], None, fit=True); return
        items = [{'index': n + 1, 'pts': np.asarray(t['pts'], float), 'best': 'pending'}
                 for n, t in enumerate(geo['trails'])]
        msg = ''
        if G.astrometry(geo) is not None:
            try:
                items = [dict(m, best='pending') for m in classify.measure_trails(geo)]
            except Exception:  # noqa: BLE001
                msg = 'Could not measure trail angles.'
        else:
            msg = 'Sky angles appear here once the image is plate solved'
        self._draw(items, None, fit=True)
        self.rose.set_data(items if not msg else [], {}, None, msg)

    def _update_solution(self):
        geo = self.geo()
        has = bool(geo) and G.astrometry(geo) is not None
        src = 'astrometry.net' if (geo or {}).get('solved_by') == 'astrometry.net' else 'the file'
        self.sol_info.setText(('✔ Plate solution from ' + src + '.') if has else
                              '✖ No plate solution in the files. Solve with astrometry.net:')
        for w_ in (self.key_edit, self.chk_key, self.b_solve, self.b_solve_other):
            w_.setVisible(not has)
        self.b_solve.setEnabled(bool(geo) and bool((geo or {}).get('source')))
        self.b_run.setEnabled(has and bool(geo.get('trails')))
        if not self.results:
            self._preview_trails()

    # ---- plate solving -----------------------------------------------------------------------
    def _key(self):
        k = self.key_edit.text().strip()
        st = settings()
        if self.chk_key.isChecked() and k:
            st.setValue('astrometry_api_key', k)
        elif not self.chk_key.isChecked():
            st.remove('astrometry_api_key')
        return k

    def _solve(self, pick=False):
        geo = self.geo(); key = self._key()
        if not geo:
            return
        if not key:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'Enter your astrometry.net API key first.'); return
        if pick:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, 'Image of the same frame (same size, not cropped)', '',
                                                         'Images (*.xisf *.fit *.fits *.fts *.tif *.tiff)')
            if not p:
                return
            path, master = p, imageio.has_embedded_rejection(p)
        else:
            path, master = geo['source']['path'], geo['source'].get('master', False)
        ps = G.pixscale(geo)

        def job(progress, cancel):
            from . import astrometry_net as AN
            return AN.solve_file_stack(path, master, key, scale_arcsec=ps, progress=lambda m: progress(-1, m),
                                       cancel=cancel)
        self._run_worker(job, self._solved, 'Plate solving...')

    def _solved(self, ast):
        geo = self.geo()
        geo['astrometry'] = {'img': ast['img'], 'sky': ast['sky']}
        geo['solved_by'] = 'astrometry.net'
        if G.pixscale(geo) is None:
            geo['pixscale'] = G._scale_from_points(np.asarray(ast['img']), np.asarray(ast['sky']))
        self.status.setText('Plate solved by astrometry.net.')
        self._update_solution()

    # ---- classification ----------------------------------------------------------------------
    def _classify(self):
        geo = self.geo()
        if self.dates_needed:
            QtWidgets.QMessageBox.information(self, APP_NAME, 'The files have no observation dates. Set the '
                                              'date range (UTC) the images were taken in, then classify.')
            return
        start = self.dt_start.dateTime().toUTC().toString('yyyy-MM-ddTHH:mm:ss')
        end = self.dt_end.dateTime().toUTC().toString('yyyy-MM-ddTHH:mm:ss')
        lat, lon, elev, tol = self.sp_lat.value(), self.sp_lon.value(), self.sp_elev.value(), self.sp_tol.value()
        st = settings(); st.setValue('site_lat', lat); st.setValue('site_lon', lon); st.setValue('site_elev', elev)

        def job(progress, cancel):
            res, summ = classify.classify(geo, start, end, lat, lon, elev, tol, progress=progress)
            bands = classify.class_bands(summ['ra'], summ['dec'], start, end, lat, lon, elev) if res else {}
            return res, summ, bands
        self._run_worker(job, self._classified, 'Classifying...')

    def _classified(self, out):
        self.results, self.summary, self.bands = out
        self.b_csv.setEnabled(bool(self.results))
        self.classified.emit(self.results, self._gray(), self.geo())
        self._bg_place()
        counts = self.summary.get('counts', {})
        self.status.setText(f'{len(self.results)} trails classified. ' + (self.summary.get('note') or ''))
        items = sorted(counts.items(), key=lambda kv: -kv[1])
        self.legend.setText('  '.join(
            f'<span style="color: rgb{classify.color_of(k)}">■</span> {classify.name_of(k)} ({n})' for k, n in items))
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.results))
        for row, r in enumerate(self.results):
            vals = [r['index'], r.get('filter') or r.get('file') or '', round(r['pa'], 2), classify.name_of(r['best']),
                    ', '.join(f'{classify.name_of(k)} ({d:.1f}°)' for k, d in r['matches'][1:]) or '-', r['incl']]
            for col, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem()
                it.setData(QtCore.Qt.DisplayRole, v)
                if col == 3:
                    it.setForeground(QtGui.QColor(*classify.color_of(r['best'])))
                self.table.setItem(row, col, it)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        self._render(fit=True)

    def _row_selected(self):
        rows = self.table.selectionModel().selectedRows()
        hl = int(self.table.item(rows[0].row(), 0).data(QtCore.Qt.DisplayRole)) if rows else None
        self.highlight = hl
        self._render(highlight=hl)

    def _render(self, highlight=None, fit=False):
        if not self.geo() or not self.results:
            return
        self._draw(self.results, highlight, fit)
        self.rose.set_data(self.results, self.bands, highlight)

    def _draw(self, items, highlight=None, fit=False):
        """Trails coloured by class (grey before classifying): on black, or linear-added onto the
        chosen image, aligned like step 2."""
        geo = self.geo()
        from PIL import Image, ImageDraw
        self._last_items = items
        self.highlight = highlight
        A = self._bg_transform()
        if not geo:
            if self.bg_small is not None:
                self.map.set_image(self.bg_small, keep_view=not fit)
            else:
                self.map.clear()
            return
        W, H = int(geo['width']), int(geo['height'])
        on_image = self.bg_small is not None and A is not None
        if on_image:
            base = self.bg_small
            k = self.bg_k
        else:
            k = max(1.0, max(W, H) / 1600.0)
            base = None
        size = (base.shape[1], base.shape[0]) if on_image else (int(W / k), int(H / k))
        layer = Image.new('RGB', size, (0, 0, 0))
        d = ImageDraw.Draw(layer)
        order = sorted(items, key=lambda r: r['index'] == highlight)
        for r in order:
            col = (150, 150, 150) if r['best'] == 'pending' else classify.color_of(r['best'])
            if highlight is not None and r['index'] != highlight:
                col = tuple(int(c * 0.45) for c in col)
            pts = np.asarray(r['pts'], float)
            if on_image:
                pts = pts @ A[:, :2].T + A[:, 2]                 # stack -> image array coords
                pts = (pts - (k - 1) / 2.0) / k                    # -> preview (block-mean) coords
            else:
                pts = pts / k
            d.line([tuple(float(c) for c in q) for q in pts], fill=col, width=6 if r['index'] == highlight else 2)
        lay = np.asarray(layer, np.float32) / 255.0
        if on_image:
            img = np.clip(base + lay * (self.sl_bg_op.value() / 100.0), 0, 1)
        else:
            img = np.maximum(lay, 8 / 255.0)
        self.map.set_image(img, keep_view=not fit)

    def _redraw(self, fit=False):
        items = self.results if self.results else getattr(self, '_last_items', None)
        self._draw(items or [], self.highlight, fit=fit)

    # ---- overlay image -----------------------------------------------------------------------
    def _bg_transform(self):
        """Placement of the current trails on the loaded image, recomputed whenever the trails
        source, its plate solution or the image changes. Also keeps the info line and Save in step."""
        geo = self.geo()
        if self.bg is None:
            self.bg_A = None; self._bg_key = None
            self.bg_info.setText('Show the trails on your image: none loaded.')
            self.b_bg_save.setEnabled(False)
            return None
        h, w = self.bg.shape[:2]
        if not geo:
            self.bg_A = None; self._bg_key = None
            self.bg_info.setText(f'{self.bg_label} · {w}×{h} · load trails to place them on it')
            self.b_bg_save.setEnabled(False)
            return None
        key = (id(geo), id(geo.get('astrometry')), id(self.bg))
        if key != self._bg_key:
            shape = (int(geo['height']), int(geo['width']))
            self.bg_A, method, detail = compose.placement(shape, geo, self.bg.shape[:2], self.bg_meta, 'auto')
            self._bg_key = key
            hint = '' if method == 'astrometric' else ' (for manual alignment, use step 2)'
            self.bg_info.setText(f'{self.bg_label} · {w}×{h} · {detail}{hint}')
        self.b_bg_save.setEnabled(bool(self.results))
        return self.bg_A

    def _bg_set(self, rgb, meta, label, path):
        self.bg, self.bg_meta, self.bg_label, self.bg_path = rgb, dict(meta or {}), label, path
        self.bg_meta['shape'] = rgb.shape[:2]
        self.bg_k = max(1, int(np.ceil(max(rgb.shape[:2]) / 1600)))
        self.bg_small = compose.block_mean(rgb, self.bg_k)
        self._bg_key = None
        self._bg_place(fit=True)

    def _bg_place(self, fit=False):
        self._redraw(fit=fit)

    def _bg_from_file(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 'Image to show the trails on', '', 'Images (*.tif *.tiff *.png *.jpg *.jpeg *.xisf *.fit *.fits *.fts)')
        if not p:
            return
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            rgb, meta = imageio.read_color(p)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QApplication.restoreOverrideCursor()
            QtWidgets.QMessageBox.critical(self, APP_NAME, f'Could not open {os.path.basename(p)}:\n{e}'); return
        QtWidgets.QApplication.restoreOverrideCursor()
        self._bg_set(rgb, meta, os.path.basename(p), p)

    def _bg_from_masters(self):
        masters = list(self.masters)

        def job(progress, cancel):
            return stretch.from_masters(masters, progress)
        self._run_worker(job, lambda out: self._bg_set(out[0], out[1], f'Autostretch ({out[2]})', masters[0]),
                         'Building autostretched image...')

    def _bg_clear(self):
        self.bg = self.bg_meta = self.bg_small = self.bg_A = None
        self._redraw(fit=True)

    def _bg_save(self):
        if self.bg is None or not self.results:
            return
        base = os.path.splitext(os.path.basename(self.bg_path or 'image'))[0]
        start = os.path.join(os.path.dirname(self.bg_path or ''), base + '_classified_trails.tif')
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Save image with classified trails', start,
                                                     '16-bit TIFF (*.tif);;16-bit PNG (*.png);;JPEG (*.jpg)')
        if not p:
            return
        if self.bg_path and os.path.abspath(p) == os.path.abspath(self.bg_path):
            QtWidgets.QMessageBox.warning(self, APP_NAME, 'Choose a different file name. The original is never overwritten.')
            return
        bg, A, op, icc, results, gray = self.bg, self._bg_transform(), self.sl_bg_op.value() / 100.0, self.bg_meta.get('icc'), \
            list(self.results), self._gray()
        geo = self.geo()

        def job(progress, cancel):
            if gray is not None:
                ov = classify.class_overlay(gray, results)       # measured trail profile, class colours
            else:
                ov = classify.class_lines(results, (int(geo['height']), int(geo['width'])))
            out = compose.composite(bg, ov, A, op)
            imageio.write_color(p, out, icc)
            return p
        self._run_worker(job, lambda path: self.status.setText(f'Saved {path}'), 'Saving image...')

    def _export(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, 'Export classification', 'trail_classes.csv', 'CSV (*.csv)')
        if not p:
            return
        import csv
        with open(p, 'w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['trail', 'file', 'filter', 'ra_deg', 'dec_deg', 'position_angle_deg', 'most_likely',
                        'also_compatible', 'leo_inclination_fit_550km', 'x_mid_px', 'y_mid_px'])
            for r in self.results:
                w.writerow([r['index'], r.get('file'), r.get('filter'), f'{r["ra"]:.5f}', f'{r["dec"]:.5f}',
                            f'{r["pa"]:.2f}', classify.name_of(r['best']),
                            '; '.join(f'{classify.name_of(k)} ({d:.2f})' for k, d in r['matches'][1:]),
                            r['incl'], f'{r["mid"][0]:.1f}', f'{r["mid"][1]:.1f}'])
        self.status.setText(f'Exported {p}')

    # ---- worker plumbing ---------------------------------------------------------------------
    def _run_worker(self, fn, on_done, msg):
        if self.thread is not None:
            try:
                if self.thread.isRunning():
                    return
            except RuntimeError:
                pass
        for w_ in (self.b_run, self.b_solve, self.b_solve_other):
            w_.setEnabled(False)
        self.status.setText(msg); self.bar.setRange(0, 0)
        self.thread = QtCore.QThread(self)
        self.worker = FuncWorker(fn); self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(self._on_progress)
        # A lambda connected straight to the worker's signal runs in the worker thread (it has no
        # receiver QObject), and drawing from there breaks the preview. Route every result
        # through a bound method of this widget so it is delivered on the GUI thread.
        self._on_done_cb = on_done
        self.worker.done.connect(self._worker_done)
        self.worker.failed.connect(self._worker_failed)
        for s in (self.worker.done, self.worker.failed):
            s.connect(self.thread.quit)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _on_progress(self, frac, msg):
        if frac >= 0:
            self.bar.setRange(0, 1000); self.bar.setValue(int(frac * 1000))
        if msg:
            self.status.setText(msg)

    def _worker_done(self, out):
        cb, self._on_done_cb = self._on_done_cb, None
        try:
            if cb is not None:
                cb(out)
        finally:
            self._worker_end()

    def _worker_end(self, *_):
        self.bar.setRange(0, 1000); self.bar.setValue(1000)
        self.b_solve_other.setEnabled(True)
        self._update_solution()

    def _worker_failed(self, msg):
        self.bar.setRange(0, 1000); self.bar.setValue(0)
        self.status.setText('Failed. See details.')
        self.b_solve_other.setEnabled(True); self._update_solution()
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
        self.classify_tab = ClassifyTab()
        self.tabs.addTab(self.classify_tab, '3 · Classify')
        self.classify_tab.classified.connect(self.overlay_tab.set_class_source)
        self.setCentralWidget(self.tabs)
        self.setAcceptDrops(True)

        if initial_files:
            self.files.add_paths(list(initial_files))

    def _class_to_step2(self, rgb, geo):
        self.overlay_tab.set_class_overlay(rgb, geo)
        self.tabs.setCurrentIndex(1)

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
        self.classify_tab.set_step1_result(geo, look, masters)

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
