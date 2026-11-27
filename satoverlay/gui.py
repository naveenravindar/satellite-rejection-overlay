"""PySide6 window: drop rejection maps in, get one trails overlay out."""
import os
import sys
import traceback

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from . import __version__, imageio, pipeline, detect

APP_NAME = 'Satellite Rejection Overlay'


# ---------------------------------------------------------------------------------------------
class Worker(QtCore.QObject):
    progress = QtCore.Signal(float, str)
    log = QtCore.Signal(str)
    done = QtCore.Signal(object, str)        # finished image (float32 0..1), output path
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
            res, _ = pipeline.run(self.files, self.out_path, self.fmt, params=self.params,
                                  combine=self.combine, masters=self.masters,
                                  progress=lambda f, m: self.progress.emit(f, m),
                                  cancel=lambda: self._cancel,
                                  log=lambda m: self.log.emit(m))
            self.done.emit(res, self.out_path)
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
        h, w = u8.shape
        return QtGui.QPixmap.fromImage(QtGui.QImage(u8.data, w, h, w, QtGui.QImage.Format_Grayscale8).copy())

    def set_image(self, img01):
        a = np.asarray(img01, np.float32)
        h, w = a.shape
        self._size = (w, h)
        self._levels = [(1, self._to_pixmap(a))]
        f = 1
        while max(a.shape) > 400:
            hh, ww = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
            blk = a[:hh, :ww].reshape(hh // 2, 2, ww // 2, 2)
            # area average keeps lines continuous; blending in max-pooling keeps thin trails
            # from fading out at small zoom
            a = 0.5 * blk.mean(axis=(1, 3)) + 0.5 * blk.max(axis=(1, 3))
            f *= 2
            self._levels.append((f, self._to_pixmap(a)))
        self._cur = None
        self.scene().setSceneRect(0, 0, w, h)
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
        prow.addStretch(); prow.addWidget(self.prev_note); prow.addWidget(self.b_fit); prow.addWidget(self.b_100); prow.addWidget(self.b_open)
        right = QtWidgets.QWidget()
        vr = QtWidgets.QVBoxLayout(right); vr.addLayout(prow); vr.addWidget(self.preview, 1)

        split = QtWidgets.QSplitter()
        split.addWidget(left); split.addWidget(right); split.setStretchFactor(1, 1)
        self.setCentralWidget(split)
        self.setAcceptDrops(True)

        if initial_files:
            self.files.add_paths(list(initial_files))

    # window-level drop (anywhere in the window)
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        self.files.add_paths([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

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

    def _on_done(self, res, out):
        self._set_running(False)
        self.last_output = out
        self.b_open.setEnabled(True)
        self.bar.setValue(1000)
        self.status.setText(f'Saved {out}')
        if self._fmt() == 'tiff':
            # linear data is dark; preview it with the PNG look so it's inspectable
            disp = np.interp(res, detect.LOOK_X, detect.LOOK_Y) / detect.LOOK_Y[-1]
            self.prev_note.setText('linear TIFF shown with display stretch')
        else:
            disp = res
            self.prev_note.setText('')
        self.preview.set_image(disp)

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
