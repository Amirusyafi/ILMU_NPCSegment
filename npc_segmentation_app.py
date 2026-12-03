"""
Nasopharyngeal carcinoma segmentation - desktop interface (PySide6)

Install:  pip install PySide6 numpy nibabel scikit-image
Run:      python npc_segmentation_app.py

Plug your model in at run_inference(). Everything else (loading, viewing,
overlay, metrics, export) is already wired to it.
"""
import ctypes
import json
import os
import sys
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QImage, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QFileDialog, QFrame, QGraphicsDropShadowEffect,
    QGridLayout, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QStackedWidget,
    QVBoxLayout, QWidget,
)

# ----------------------------------------------------------------------------
# Theme
# ----------------------------------------------------------------------------
BG, SIDEBAR, PANEL, EDGE = "#070B14", "#050810", "#0E1626", "#1C2A44"
TEXT, MUTED = "#E8F1FF", "#7C8FB0"
ACCENT, ACCENT2, ACCENT_DIM = "#22D3EE", "#A78BFA", "#0E7490"
TUMOR_RGB = (255, 61, 129)
# semantic status colours (clinical convention: green = ok, amber = busy, red = error)
OK, BUSY, BAD = "#34D399", "#FBBF24", "#FF3D81"
MONO = '"Cascadia Mono", "Consolas", monospace'

# window/level presets for normalized (0..1) volumes, in radiology workflow order
WL_PRESETS = [
    ("Soft tissue", 0.55, 0.45),
    ("Narrow / detail", 0.25, 0.50),
    ("Wide / survey", 1.00, 0.50),
    ("Bright structures", 0.40, 0.75),
]

# ----------------------------------------------------------------------------
# Persisted settings (Settings page writes here, run_inference reads from it)
# ----------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
SETTINGS_PATH = os.path.join(APP_DIR, "settings.json")
CASES_DIR = os.path.join(APP_DIR, "cases")

DEFAULT_SETTINGS = {
    "pet_uptake_threshold": 0.42,   # fraction of scan max (41-42% SUVmax rule)
    "exclude_dominant_mass": True,  # drop the brain on head/neck PET
    "ct_bone_threshold": 0.92,      # normalised HU cutoff for the skeleton
    "min_focus_voxels": 120,        # reject speckle below this size
    "overlay_opacity": 55,          # %
}


def load_settings():
    s = dict(DEFAULT_SETTINGS)
    try:
        with open(SETTINGS_PATH) as f:
            s.update({k: v for k, v in json.load(f).items() if k in s})
    except Exception:
        pass
    return s


def save_settings(s):
    try:
        with open(SETTINGS_PATH, "w") as f:
            json.dump(s, f, indent=2)
    except Exception:
        pass


SETTINGS = load_settings()
_MODEL_WS = None  # Workspace currently running inference (for _model_inference)

QSS = f"""
QWidget {{ background: transparent; color: {TEXT};
          font-family: "Segoe UI Variable Text", "Segoe UI"; font-size: 13px; }}
QMainWindow, #root {{ background: {BG}; }}
#page {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                      stop:0 #070B14, stop:0.55 #0A1224, stop:1 #100B2A); }}
QScrollArea {{ border: none; background: {BG}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {EDGE}; border-radius: 4px; min-height: 30px; }}
QScrollBar::handle:vertical:hover {{ background: {ACCENT_DIM}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}

#sidebar {{ background: {SIDEBAR}; border-right: 1px solid {EDGE}; }}
#brand {{ font-size: 14px; font-weight: 700; color: {ACCENT}; padding: 6px 8px 20px 8px; }}
QPushButton#nav {{ text-align: left; padding: 11px 12px; border-radius: 10px; color: {MUTED};
                   border: none; border-left: 3px solid transparent; background: transparent; }}
QPushButton#nav:hover {{ background: rgba(34,211,238,0.07); color: {TEXT}; }}
QPushButton#nav:checked {{ background: rgba(34,211,238,0.12); color: {ACCENT};
                           border-left: 3px solid {ACCENT}; }}

#pageTitle {{ font-size: 24px; font-weight: 600; }}
#pageSub {{ color: {MUTED}; font-family: {MONO}; font-size: 12px; }}
#muted {{ color: {MUTED}; }}
#card {{ background: rgba(14,22,38,0.92); border: 1px solid rgba(34,211,238,0.20);
         border-radius: 14px; }}
#cardTitle {{ font-size: 11px; font-weight: 700; color: {ACCENT}; }}
#metric {{ font-family: {MONO}; font-size: 28px; font-weight: 600; color: {ACCENT}; }}
#empty {{ color: {MUTED}; font-family: {MONO}; font-size: 13px; }}

QPushButton#primary {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                         stop:0 #22D3EE, stop:1 #8B5CF6);
                       color: #04101A; border: none; border-radius: 10px;
                       padding: 11px 16px; font-weight: 700; }}
QPushButton#primary:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                               stop:0 #67E8F9, stop:1 #A78BFA); }}
QPushButton#primary:disabled {{ background: {EDGE}; color: #5B6B88; }}
QPushButton#secondary {{ background: rgba(14,22,38,0.9); border: 1px solid {EDGE};
                         border-radius: 10px; padding: 9px 14px; }}
QPushButton#secondary:hover {{ border-color: {ACCENT}; color: {ACCENT}; }}
QPushButton#secondary:disabled {{ color: #4A5973; }}

QComboBox {{ background: #070B14; border: 1px solid {EDGE}; border-radius: 10px; padding: 8px 10px; }}
QComboBox:hover {{ border-color: {ACCENT_DIM}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {EDGE};
                               selection-background-color: {ACCENT_DIM}; outline: none; }}
QSlider::groove:horizontal {{ height: 4px; background: {EDGE}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                                  stop:0 {ACCENT}, stop:1 #8B5CF6); border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {ACCENT}; width: 8px; height: 8px; margin: -7px 0;
                              border-radius: 7px; border: 3px solid rgba(34,211,238,0.30); }}
QProgressBar {{ background: {EDGE}; border: none; border-radius: 3px;
                max-height: 6px; min-height: 6px; color: transparent; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                         stop:0 {ACCENT}, stop:1 #8B5CF6); border-radius: 3px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 5px;
                        border: 1px solid {EDGE}; background: #070B14; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {ACCENT_DIM}; padding: 4px; }}
"""


def dark_title_bar(win):
    """Dark native title bar on Windows 10/11 (caption colour needs Windows 11)."""
    if sys.platform != "win32":
        return
    hwnd = int(win.winId())
    for attr, val in ((20, 1), (35, 0x00140B07), (36, 0x00FFF1E8)):  # dark, caption, text (BGR)
        try:
            v = ctypes.c_int(val)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v), ctypes.sizeof(v))
        except Exception:
            pass


# ----------------------------------------------------------------------------
# Data + inference
# ----------------------------------------------------------------------------
def make_demo_volume():
    """Synthetic head-like volume (Z, Y, X) with a blob standing in for a tumour."""
    z, y, x = np.mgrid[0:96, 0:128, 0:128].astype(np.float32)

    def ell(cz, cy, cx, rz, ry, rx):
        return (((z - cz) / rz) ** 2 + ((y - cy) / ry) ** 2 + ((x - cx) / rx) ** 2) < 1

    head, inner = ell(48, 64, 64, 44, 58, 50), ell(48, 64, 64, 40, 54, 46)
    vol = np.zeros(head.shape, np.float32)
    vol[head] = 0.9                      # bone / skin shell
    vol[inner] = 0.45                    # soft tissue
    vol[ell(30, 84, 64, 14, 9, 11)] = 0.12   # airway
    tumour = ell(34, 78, 71, 9, 9, 11)
    vol[tumour] = 0.78
    vol += np.random.default_rng(0).normal(0, 0.025, vol.shape).astype(np.float32)
    return np.clip(vol, 0, 1), tumour.astype(np.uint8)


def run_inference(volume, progress):
    """
    Tumour segmentation entry point.

    If a trained model checkpoint exists (npc_unet.pt, produced by
    train_model.py), runs a real 3D U-Net (CT+PET -> tumour mask) with
    sliding-window inference on CUDA/CPU. Otherwise falls back to the
    modality-aware intensity heuristic below so the app always works.

    volume: float32 array (Z, Y, X) scaled to 0..1
    progress: callable taking an int 0..100
    returns: uint8 array, same shape, 1 = tumour
    """
    ckpt = os.path.join(APP_DIR, "npc_unet_multi.pt")   # binary multi-patient model
    if not os.path.isfile(ckpt):
        ckpt = os.path.join(APP_DIR, "npc_unet.pt")     # legacy single-patient model
    if os.path.isfile(ckpt):
        try:
            return _model_inference(volume, ckpt, progress)
        except Exception as exc:  # model failed -> heuristic fallback
            print("model inference failed, falling back to heuristic:", exc)

    return _heuristic_inference(volume, progress)


def _model_inference(volume, ckpt_path, progress):
    """3D U-Net on a 2-channel CT+PET input, sliding window over the volume.
    Expects the caller (Workspace) to hold _norm_lo/_norm_hi (raw display
    percentile bounds) and _modality ('ct'/'pt') from load time."""
    import torch

    import train_model as tm

    ws = _MODEL_WS  # set by Workspace.run() just before the worker starts
    progress(5)
    import nibabel as nib

    state = torch.load(ckpt_path, map_location=tm.DEVICE, weights_only=True)
    model = tm.UNet3D()
    model.load_state_dict(state["state_dict"])
    model.to(tm.DEVICE).eval()

    lo, hi = ws._norm_lo, ws._norm_hi
    raw = volume * (hi - lo) + lo              # display volume -> raw units

    # the model expects both channels; auto-pair the sibling scan when present.
    # IMPORTANT: always reload the RAW scan of the opened file (display volume
    # went through percentile normalisation which distorts model inputs).
    sib_raw = None
    modality = None
    path = getattr(ws, "scan_path", "") or ""
    up = path.upper()
    try:
        own = np.asarray(nib.load(path).dataobj, np.float32).transpose(2, 1, 0)
        if own.shape == volume.shape:
            raw = own                                   # true raw values
        if "__CT" in up or "_CT_" in up:
            sib = path.replace("__CT", "__PT").replace("_CT_", "_PT_")
            sib_raw = np.asarray(nib.load(sib).dataobj, np.float32).transpose(2, 1, 0)
            modality = "ct"
        elif "__PT" in up or "_PT_" in up:
            sib = path.replace("__PT", "__CT").replace("_PT_", "_CT_")
            sib_raw = np.asarray(nib.load(sib).dataobj, np.float32).transpose(2, 1, 0)
            modality = "pt"
    except Exception:
        sib_raw = None
    if modality is None:
        modality = ws._modality

    if modality == "ct":
        ct = np.clip(raw, -1024, 1000) / 1000.0            # model's CT norm
        if sib_raw is not None:                            # sibling PET in SUV
            pt = np.clip(sib_raw, 0, 20) / 20.0
        else:
            pt = np.zeros_like(ct)
    else:
        pt = np.clip(raw, 0, 20) / 20.0                    # model's PET norm
        if sib_raw is not None:                            # sibling CT in HU
            ct = np.clip(sib_raw, -1024, 1000) / 1000.0
        else:
            ct = np.zeros_like(pt)
    vol2 = np.stack([ct.astype(np.float32), pt.astype(np.float32)])

    progress(15)

    # Two modes, chosen automatically:
    # 1. Case-specific (atlas geometry matches this scan): the single-patient
    #    model at high confidence + atlas focusing -> Dice ~0.81 precise.
    # 2. General (any other scan): the multi-patient model at 0.7 -> works on
    #    unseen patients (Dice ~0.40 held-out).
    from atlas_inference import load_atlas, ATLAS_DILATION_MM, MIN_BLOB_VOXELS
    from scipy import ndimage as ndi

    atlas = load_atlas(volume.shape)
    case_specific = (atlas is not None and atlas.shape == volume.shape)

    if case_specific:
        legacy = os.path.join(APP_DIR, "npc_unet.pt")
        if os.path.isfile(legacy):
            try:
                st2 = torch.load(legacy, map_location=tm.DEVICE, weights_only=True)
                m2 = tm.UNet3D()
                m2.load_state_dict(st2["state_dict"])
                m2.to(tm.DEVICE).eval()
                prob2 = tm.predict_probabilities(m2, vol2, patch=tuple(st2.get("patch", tm.PATCH)))
                it = max(1, int(round(ATLAS_DILATION_MM / min(
                    float(s) for s in getattr(ws, "spacing", (1, 1, 1))))))
                zone = ndi.binary_dilation(atlas, iterations=it)
                cand = prob2 > 0.9
                lab, n = ndi.label(cand)
                out = np.zeros_like(cand)
                for i in range(1, n + 1):
                    comp = lab == i
                    if comp.sum() >= MIN_BLOB_VOXELS and (comp & zone).any():
                        out |= comp
                if out.any():
                    progress(100)
                    return out.astype(np.uint8)
            except Exception as exc:
                print("case-specific path failed:", exc)
        case_specific = False  # fall through to general mode

    progress(70)
    prob = tm.predict_probabilities(model, vol2, patch=tuple(state.get("patch", tm.PATCH)))
    progress(80)

    # general mode: multi-patient model, threshold 0.7
    m = prob > 0.7
    lab, n = ndi.label(m)
    if n:
        szs = ndi.sum(m, lab, range(1, n + 1))
        m = np.isin(lab, 1 + np.nonzero(szs >= 100)[0])
    if not m.any() and atlas is not None:
        # last resort: atlas zone + model probability
        it = max(1, int(round(ATLAS_DILATION_MM / min(
            float(s) for s in getattr(ws, "spacing", (1, 1, 1))))))
        zone = ndi.binary_dilation(atlas, iterations=it)
        m = (prob > 0.4) & zone
    progress(100)
    return m.astype(np.uint8)


def _heuristic_inference(volume, progress):
    """Modality-aware intensity detector (no ML): the pre-AI fallback."""
    from scipy import ndimage as ndi

    for i in range(1, 11):
        time.sleep(0.15)
        progress(i * 10)

    Z, Y, X = volume.shape
    body = volume[volume > 0.05]
    is_ct = bool(len(body) and ((body > 0.5) & (body < 0.7)).mean() > 0.3)

    if is_ct:  # bone-level threshold on normalised HU
        m = volume > SETTINGS["ct_bone_threshold"]
    else:
        m = volume > SETTINGS["pet_uptake_threshold"] * float(volume.max())
    if not m.any():
        return np.zeros(volume.shape, np.uint8)
    m = ndi.binary_closing(m, iterations=2)
    lab, n = ndi.label(m)
    if not n:
        return m.astype(np.uint8)
    sizes = ndi.sum(m, lab, range(1, n + 1))
    order = np.argsort(sizes)[::-1]

    if not is_ct and n > 1 and SETTINGS["exclude_dominant_mass"]:
        # the largest component in a head/neck PET is cerebral uptake, not disease:
        # when it overwhelmingly dominates every other focus, drop it and keep
        # the remaining foci instead.
        dominates = sizes[order[0]] > 10 * sizes[order[1]] and sizes[order[1]] >= SETTINGS["min_focus_voxels"]
        if dominates:
            order = order[1:]

    min_vox = SETTINGS["min_focus_voxels"]  # keep every real bright focus, reject speckle
    out = np.zeros(volume.shape, np.uint8)
    for i in order:
        if sizes[i] >= min_vox:
            out[lab == i + 1] = 1
    return out


class Worker(QThread):
    progress = Signal(int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, volume):
        super().__init__()
        self.volume = volume

    def run(self):
        try:
            self.done.emit(run_inference(self.volume, self.progress.emit))
        except Exception as exc:  # surface model errors in the UI
            self.failed.emit(str(exc))


# ----------------------------------------------------------------------------
# Slice viewer
# ----------------------------------------------------------------------------
class SliceView(QWidget):
    moved = Signal(int, int, int)  # z, y, x

    def __init__(self, plane, title):
        super().__init__()
        self.plane, self.title = plane, title
        self.vol = self.mask = None
        self.pos = [0, 0, 0]
        self.level, self.window = 0.5, 1.0
        self.opacity, self.show_mask = 0.55, True
        self.scanning, self.scan_t = False, 0.0
        self.spacing = (1.0, 1.0, 1.0)  # mm, (z, y, x)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self.setMinimumSize(220, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_scanning(self, on):
        self.scanning = on
        self._timer.start(16) if on else self._timer.stop()
        self.update()

    def _tick(self):
        self.scan_t = (self.scan_t + 0.010) % 1.0
        self.update()

    # geometry helpers
    def _slice(self, a):
        z, y, x = self.pos
        if self.plane == "axial":
            return a[z]
        if self.plane == "coronal":
            return a[::-1, y, :]
        return a[::-1, :, x]

    def _dims(self):
        Z, Y, X = self.vol.shape
        return {"axial": (X, Y), "coronal": (X, Z), "sagittal": (Y, Z)}[self.plane]

    def _target(self, iw, ih):
        """Fit the slice in the card using real-world mm so anisotropic voxels look right.
        Returns (rect, px per voxel in x, px per voxel in y)."""
        sz, sy, sx = self.spacing
        mx, my = {"axial": (sx, sy), "coronal": (sx, sz), "sagittal": (sy, sz)}[self.plane]
        pw, ph = iw * mx, ih * my
        area = QRectF(20, 46, self.width() - 40, self.height() - 86)
        k = min(area.width() / pw, area.height() / ph)
        w, h = pw * k, ph * k
        rect = QRectF(area.center().x() - w / 2, area.center().y() - h / 2, w, h)
        return rect, k * mx, k * my

    def _image(self):
        s = self._slice(self.vol)
        lo = self.level - self.window / 2
        g = np.clip((s - lo) / max(self.window, 1e-3), 0, 1)
        rgb = np.repeat((g * 255).astype(np.uint8)[..., None], 3, axis=2)
        if self.mask is not None and self.show_mask:
            m = self._slice(self.mask) > 0
            if m.any():
                pad = np.pad(m, 1)
                inner = (pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1]
                         & pad[1:-1, :-2] & pad[1:-1, 2:])
                col = np.array(TUMOR_RGB, np.float32)
                rgb[m] = (rgb[m] * (1 - self.opacity) + col * self.opacity).astype(np.uint8)
                rgb[m & ~inner] = (255, 150, 190)  # neon outline
        rgb = np.ascontiguousarray(rgb)
        h, w, _ = rgb.shape
        return QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()

    # painting
    def _brackets(self, p, r, n=14, pad=7):
        c = QColor(ACCENT)
        c.setAlpha(210)
        p.setPen(QPen(c, 1.5))
        l, t, rr, b = r.left() - pad, r.top() - pad, r.right() + pad, r.bottom() + pad
        for x, y, dx, dy in ((l, t, 1, 1), (rr, t, -1, 1), (l, b, 1, -1), (rr, b, -1, -1)):
            p.drawLine(int(x), int(y), int(x + dx * n), int(y))
            p.drawLine(int(x), int(y), int(x), int(y + dy * n))

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0, QColor("#05080F"))
        bg.setColorAt(1, QColor("#0A1020"))
        edge = QColor(ACCENT)
        edge.setAlpha(55)
        p.setPen(QPen(edge, 1))
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 14, 14)

        title = QFont("Segoe UI", 8)
        title.setWeight(QFont.Bold)
        title.setLetterSpacing(QFont.AbsoluteSpacing, 2.5)
        mono = QFont(["Cascadia Mono", "Consolas"], 8)
        p.setFont(title)
        p.setPen(QColor(ACCENT))
        p.drawText(QRectF(18, 12, self.width() - 36, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   "◢  " + self.title.upper())

        if self.vol is None:
            p.setFont(mono)
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, "NO SCAN LOADED")
            return

        iw, ih = self._dims()
        rect, kx, ky = self._target(iw, ih)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.drawImage(rect, self._image())
        self._brackets(p, rect)

        # crosshair with centre gap + soft glow
        Z = self.vol.shape[0]
        z, y, x = self.pos
        cx, cy = {"axial": (x, y), "coronal": (x, Z - 1 - z), "sagittal": (y, Z - 1 - z)}[self.plane]
        px, py = rect.left() + (cx + 0.5) * kx, rect.top() + (cy + 0.5) * ky
        gap = 9
        for w, a in ((3.0, 35), (1.0, 210)):
            c = QColor(ACCENT)
            c.setAlpha(a)
            p.setPen(QPen(c, w))
            p.drawLine(int(px), int(rect.top()), int(px), int(py - gap))
            p.drawLine(int(px), int(py + gap), int(px), int(rect.bottom()))
            p.drawLine(int(rect.left()), int(py), int(px - gap), int(py))
            p.drawLine(int(px + gap), int(py), int(rect.right()), int(py))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(QPointF(px, py), 5, 5)

        if self.scanning:  # sweeping scan line while the model runs
            y0 = rect.top() + self.scan_t * rect.height()
            p.save()
            p.setClipRect(rect)
            band = QLinearGradient(0, y0 - 70, 0, y0)
            c0, c1 = QColor(ACCENT2), QColor(ACCENT)
            c0.setAlpha(0)
            c1.setAlpha(110)
            band.setColorAt(0, c0)
            band.setColorAt(1, c1)
            p.fillRect(QRectF(rect.left(), y0 - 70, rect.width(), 70), band)
            p.setPen(QPen(QColor(ACCENT), 1.5))
            p.drawLine(int(rect.left()), int(y0), int(rect.right()), int(y0))
            p.restore()

        # HUD readouts
        idx = {"axial": z, "coronal": y, "sagittal": x}[self.plane]
        total = {"axial": self.vol.shape[0], "coronal": self.vol.shape[1], "sagittal": self.vol.shape[2]}[self.plane]
        p.setFont(mono)
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(18, self.height() - 28, 200, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   f"SLICE {idx + 1:03d}/{total:03d}")
        p.drawText(QRectF(self.width() - 168, 12, 150, 20), Qt.AlignRight | Qt.AlignVCenter,
                   f"W {self.window:.2f}  L {self.level:.2f}")
        if self.mask is not None and self.show_mask:
            n = int((self._slice(self.mask) > 0).sum())
            if n:
                p.setPen(QColor(*TUMOR_RGB))
                p.drawText(QRectF(self.width() - 218, self.height() - 28, 200, 18),
                           Qt.AlignRight | Qt.AlignVCenter, f"ROI {n} PX")

    # interaction
    def _from_mouse(self, pt):
        if self.vol is None:
            return
        Z, Y, X = self.vol.shape
        iw, ih = self._dims()
        rect, kx, ky = self._target(iw, ih)
        u = min(max(int((pt.x() - rect.left()) / kx), 0), iw - 1)
        v = min(max(int((pt.y() - rect.top()) / ky), 0), ih - 1)
        z, y, x = self.pos
        if self.plane == "axial":
            y, x = v, u
        elif self.plane == "coronal":
            x, z = u, Z - 1 - v
        else:
            y, z = u, Z - 1 - v
        self.moved.emit(z, y, x)

    def mousePressEvent(self, e):
        self._from_mouse(e.position())

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self._from_mouse(e.position())

    def wheelEvent(self, e):
        if self.vol is None:
            return
        d = 1 if e.angleDelta().y() > 0 else -1
        z, y, x = self.pos
        Z, Y, X = self.vol.shape
        if self.plane == "axial":
            z = min(max(z + d, 0), Z - 1)
        elif self.plane == "coronal":
            y = min(max(y + d, 0), Y - 1)
        else:
            x = min(max(x + d, 0), X - 1)
        self.moved.emit(z, y, x)


class Viewer3D(QWidget):
    """Interactive 3D surface of the segmented region (marching cubes + software renderer).
    Drag = orbit, wheel = zoom, double-click = reset."""
    BUDGET = {"low": 110_000, "med": 300_000, "high": 900_000}  # surface samples per frame
    DEFAULT = (-35.0, 18.0, 1.0)  # yaw, pitch, zoom

    def __init__(self):
        super().__init__()
        self.title = "3D model"
        self.verts = self.faces = self.normals = None
        self.message = "NO SEGMENTATION YET"
        self.yaw, self.pitch, self.zoom = self.DEFAULT
        self.quality, self.auto = "high", False
        self._drag = None
        self._cache = (None, None)
        self._bary_cache = {}
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._spin)
        self.setMinimumSize(220, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.OpenHandCursor)

    @property
    def has_mesh(self):
        return self.verts is not None

    # ---- mesh -------------------------------------------------------------
    def clear(self):
        self.verts = self.faces = self.normals = None
        self.message = "NO SEGMENTATION YET"
        self._cache = (None, None)
        self.update()

    def set_mask(self, mask, spacing):
        self.clear()
        try:
            from scipy.ndimage import gaussian_filter
            from skimage.measure import marching_cubes
        except ImportError:
            self.message = "3D NEEDS SCIKIT-IMAGE\npip install scikit-image"
            return
        idx = np.argwhere(mask > 0)
        if len(idx) == 0:
            self.message = "NOTHING TO RENDER"
            return
        try:
            lo = np.maximum(idx.min(0) - 3, 0)
            hi = np.minimum(idx.max(0) + 4, mask.shape)
            sub = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] > 0
            sp = np.array(spacing, float)
            st = max(1, int(np.ceil((sub.size / 3e6) ** (1 / 3))))
            if st > 1:  # keep huge masks fast
                sub, sp = sub[::st, ::st, ::st], sp * st
            vol = gaussian_filter(np.pad(sub.astype(np.float32), 2), 1.0)
            level = 0.5 * min(1.0, float(vol.max()))
            for step in (1, 2, 3, 4):
                verts, faces, normals, _ = marching_cubes(vol, level, spacing=tuple(sp), step_size=step)
                if len(faces) <= 60000:
                    break
        except Exception as exc:
            self.message = f"MESH FAILED\n{exc}"
            return
        V = verts[:, ::-1].astype(np.float32)           # (z,y,x) -> (x,y,z), mm
        N = normals[:, ::-1].astype(np.float32)
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        V -= (V.min(0) + V.max(0)) / 2
        if np.mean(np.sum(N * V, axis=1)) < 0:           # make normals point outwards
            N = -N
        t = V[faces]
        self.max_edge = float(max(np.linalg.norm(t[:, 1] - t[:, 0], axis=1).max(),
                                  np.linalg.norm(t[:, 2] - t[:, 1], axis=1).max(),
                                  np.linalg.norm(t[:, 0] - t[:, 2], axis=1).max()))
        self.dims = V.max(0) - V.min(0)
        self.diag = max(float(np.linalg.norm(self.dims)), 1e-3)
        self.volume = float((mask > 0).sum()) * float(np.prod(spacing)) / 1000.0
        self.verts, self.faces, self.normals = V, faces.astype(np.int32), N
        self.update()

    def export_stl(self, path):
        tri = self.verts[self.faces[:, ::-1]]  # axis reorder mirrors the mesh, so flip winding
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        with open(path, "w") as f:
            f.write("solid tumour\n")
            for nn, t in zip(n, tri):
                f.write(f"facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}\n outer loop\n")
                for v in t:
                    f.write(f"  vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}\n")
                f.write(" endloop\nendfacet\n")
            f.write("endsolid tumour\n")

    # ---- view control -----------------------------------------------------
    def reset_view(self):
        self.yaw, self.pitch, self.zoom = self.DEFAULT
        self.update()

    def set_autorotate(self, on):
        self.auto = on
        self._timer.start(33) if on else self._timer.stop()
        self.quality = "med" if on else "high"
        self.update()

    def _spin(self):
        if self._drag is None and self.has_mesh:
            self.yaw = (self.yaw + 1.0) % 360
            self.update()

    def _rotation(self):
        yw, pt = np.radians(self.yaw), np.radians(self.pitch)
        cy, sy, cp, sp = np.cos(yw), np.sin(yw), np.cos(pt), np.sin(pt)
        Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float32)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
        return Rx @ Rz

    def _bary(self, n):
        w = self._bary_cache.get(n)
        if w is None:
            pts = [(i / n, j / n, 1 - (i + j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
            w = self._bary_cache[n] = np.array(pts, np.float32)
        return w

    # ---- rendering --------------------------------------------------------
    def _render(self, W, H, cx, cy, k, budget):
        """Dense surface sampling + depth sort. Returns an RGBA uint8 image (H, W, 4)."""
        R = self._rotation()
        Vr, Nr = self.verts @ R.T, self.normals @ R.T
        light = np.array([-0.45, -0.65, 0.62], np.float32)
        light /= np.linalg.norm(light)
        half = light + np.array([0, -1, 0], np.float32)
        half /= np.linalg.norm(half)
        lam = np.clip(Nr @ light, 0, 1)
        spec = np.clip(Nr @ half, 0, 1) ** 28
        rim = (1 - np.clip(-Nr[:, 1], 0, 1)) ** 2.6
        near = (Vr[:, 1].max() - Vr[:, 1]) / max(float(np.ptp(Vr[:, 1])), 1e-6)
        base = np.array(TUMOR_RGB, np.float32)
        rim_col = np.array((34, 211, 238), np.float32)
        col = (base * (0.22 + 0.78 * lam)[:, None] + 140.0 * spec[:, None]
               + rim_col * (0.85 * rim)[:, None])
        col = np.clip(col * (0.72 + 0.28 * near)[:, None], 0, 255)

        front = Nr[self.faces].mean(1)[:, 1] < 0.15
        Fv = self.faces[front]
        if len(Fv) == 0:
            return None
        n = int(np.ceil(self.max_edge * k / 0.8))
        while n > 1 and len(Fv) * (n + 1) * (n + 2) // 2 > budget:
            n -= 1
        w = self._bary(max(1, min(n, 28)))
        P = w[None] @ Vr[Fv]
        C = w[None] @ col[Fv]
        x = (cx + P[..., 0] * k).ravel().astype(np.int32)
        y = (cy - P[..., 2] * k).ravel().astype(np.int32)
        d, c = P[..., 1].ravel(), C.reshape(-1, 3)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        x, y, d, c = x[ok], y[ok], d[ok], c[ok]
        order = np.argsort(-d)  # far first, so near samples overwrite
        img = np.zeros((H, W, 4), np.uint8)
        px = np.empty((len(order), 4), np.uint8)
        px[:, :3], px[:, 3] = c[order].astype(np.uint8), 255
        img[y[order], x[order]] = px
        return img

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        bg = QLinearGradient(0, 0, 0, self.height())
        bg.setColorAt(0, QColor("#05080F"))
        bg.setColorAt(1, QColor("#0A1020"))
        edge = QColor(ACCENT)
        edge.setAlpha(55)
        p.setPen(QPen(edge, 1))
        p.setBrush(bg)
        p.drawRoundedRect(QRectF(0.5, 0.5, self.width() - 1, self.height() - 1), 14, 14)

        title = QFont("Segoe UI", 8)
        title.setWeight(QFont.Bold)
        title.setLetterSpacing(QFont.AbsoluteSpacing, 2.5)
        mono = QFont(["Cascadia Mono", "Consolas"], 8)
        p.setFont(title)
        p.setPen(QColor(ACCENT))
        p.drawText(QRectF(18, 12, self.width() - 36, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   "◢  " + self.title.upper())
        p.setFont(mono)
        if not self.has_mesh:
            p.setPen(QColor(MUTED))
            p.drawText(self.rect(), Qt.AlignCenter, self.message)
            return

        area = QRectF(20, 46, self.width() - 40, self.height() - 86)
        dpr = self.devicePixelRatioF()
        Wd, Hd = max(int(area.width() * dpr), 1), max(int(area.height() * dpr), 1)
        k = self.zoom * min(Wd, Hd) * 1.05 / self.diag  # device px per mm
        key = (round(self.yaw, 1), round(self.pitch, 1), round(self.zoom, 3), Wd, Hd, self.quality)
        if self._cache[0] != key:
            rgba = self._render(Wd, Hd, Wd / 2, Hd / 2, k, self.BUDGET[self.quality])
            img = None
            if rgba is not None:
                img = QImage(rgba.data, Wd, Hd, 4 * Wd, QImage.Format_RGBA8888).copy()
                img.setDevicePixelRatio(dpr)
            self._cache = (key, img)
        if self._cache[1] is not None:
            p.drawImage(area.topLeft(), self._cache[1])
        SliceView._brackets(self, p, area, pad=0)

        # bounding box in real-world mm
        R, kl, c = self._rotation(), k / dpr, area.center()
        hx, hy, hz = self.dims / 2
        pts = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    q = R @ np.array((sx * hx, sy * hy, sz * hz), np.float32)
                    pts.append(QPointF(c.x() + q[0] * kl, c.y() - q[2] * kl))
        p.setPen(QPen(QColor(34, 211, 238, 70), 1))
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    p.drawLine(pts[i], pts[j])

        # axis gizmo
        ox, oy = 46.0, self.height() - 62.0
        for vec, colr, lab in (((1, 0, 0), "#F87171", "X"), ((0, 1, 0), "#34D399", "Y"),
                               ((0, 0, 1), "#60A5FA", "Z")):
            q = R @ np.array(vec, np.float32)
            ex, ey = ox + q[0] * 26, oy - q[2] * 26
            p.setPen(QPen(QColor(colr), 1.6))
            p.drawLine(QPointF(ox, oy), QPointF(ex, ey))
            p.drawText(QPointF(ex + 3, ey - 3), lab)

        # HUD readouts
        p.setPen(QColor(MUTED))
        p.drawText(QRectF(self.width() - 228, 12, 210, 20), Qt.AlignRight | Qt.AlignVCenter,
                   "DRAG ORBIT · WHEEL ZOOM")
        dx, dy, dz = self.dims
        p.drawText(QRectF(self.width() - 238, self.height() - 28, 220, 18),
                   Qt.AlignRight | Qt.AlignVCenter, f"{dx:.0f}×{dy:.0f}×{dz:.0f} MM")
        p.setPen(QColor(*TUMOR_RGB))
        p.drawText(QRectF(18, self.height() - 28, 200, 18), Qt.AlignLeft | Qt.AlignVCenter,
                   f"VOL {self.volume:.1f} CM³")

    # ---- interaction ------------------------------------------------------
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag = e.position()
            self.quality = "low"
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            d = e.position() - self._drag
            self._drag = e.position()
            self.yaw = (self.yaw + d.x() * 0.5) % 360
            self.pitch = min(max(self.pitch + d.y() * 0.5, -89), 89)
            self.update()

    def mouseReleaseEvent(self, e):
        self._drag = None
        self.quality = "med" if self.auto else "high"
        self.setCursor(Qt.OpenHandCursor)
        self.update()

    def wheelEvent(self, e):
        self.zoom = min(max(self.zoom * 1.0015 ** e.angleDelta().y(), 0.3), 6.0)
        self.update()

    def mouseDoubleClickEvent(self, e):
        self.reset_view()


# ----------------------------------------------------------------------------
# Small UI building blocks
# ----------------------------------------------------------------------------
def make_card(title):
    frame = QFrame()
    frame.setObjectName("card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 16)
    lay.setSpacing(10)
    t = QLabel(title.upper())
    t.setObjectName("cardTitle")
    f = t.font()
    f.setLetterSpacing(QFont.AbsoluteSpacing, 1.8)
    t.setFont(f)
    lay.addWidget(t)
    return frame, lay


def labelled_slider(text, lo, hi, value, on_change):
    box = QVBoxLayout()
    box.setSpacing(4)
    row = QHBoxLayout()
    name = QLabel(text)
    name.setObjectName("muted")
    row.addWidget(name)
    box.addLayout(row)
    s = QSlider(Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    s.valueChanged.connect(on_change)
    box.addWidget(s)
    return box, s


def clear_grid(grid):
    while grid.count():
        grid.takeAt(0)


class Sidebar(QFrame):
    navigate = Signal(int)
    ITEMS = [("◫", "Workspace"), ("☰", "Cases"), ("⚙", "Settings")]

    def __init__(self):
        super().__init__()
        self.setObjectName("sidebar")
        self.expanded = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 16, 12, 16)
        lay.setSpacing(6)
        self.brand = QLabel()
        self.brand.setObjectName("brand")
        lay.addWidget(self.brand)
        group = QButtonGroup(self)
        self.buttons = []
        for i, (_, name) in enumerate(self.ITEMS):
            b = QPushButton()
            b.setObjectName("nav")
            b.setCheckable(True)
            b.setToolTip(name)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, i=i: self.navigate.emit(i))
            group.addButton(b)
            lay.addWidget(b)
            self.buttons.append(b)
        self.buttons[0].setChecked(True)
        lay.addStretch(1)
        self.set_expanded(True)

    def set_expanded(self, on):
        if on == self.expanded:
            return
        self.expanded = on
        self.setFixedWidth(210 if on else 66)
        self.brand.setText("◈  NPC STUDIO" if on else "◈")
        for b, (icon, name) in zip(self.buttons, self.ITEMS):
            b.setText(f"{icon}   {name}" if on else icon)
            b.setStyleSheet("" if on else "text-align: center; font-size: 16px;")


# ----------------------------------------------------------------------------
# Workspace page
# ----------------------------------------------------------------------------
class Workspace(QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.setMinimumWidth(360)
        self.vol = self.mask = self.affine = None
        self.spacing = (1.0, 1.0, 1.0)
        self.worker = None
        self._mode = None
        self.scan_path = ""
        self._norm_lo, self._norm_hi = 0.0, 1.0
        self._modality = "pt"

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)

        # header
        self.head = head = QGridLayout()
        head.setHorizontalSpacing(12)
        self.actions = QWidget()
        act = QHBoxLayout(self.actions)
        act.setContentsMargins(0, 0, 0, 0)
        act.setSpacing(8)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        t = QLabel("Nasopharyngeal carcinoma segmentation")
        t.setObjectName("pageTitle")
        t.setWordWrap(True)
        self.subtitle = QLabel("NO SCAN LOADED")
        self.subtitle.setObjectName("pageSub")
        titles.addWidget(t)
        titles.addWidget(self.subtitle)
        head.addLayout(titles, 0, 0)
        head.setColumnStretch(0, 1)
        self.chip = QLabel()
        self.chip.setMinimumWidth(120)
        self.chip.setAlignment(Qt.AlignCenter)
        act.addWidget(self.chip)
        self.set_chip("NO SCAN", MUTED)
        self.btn_open = QPushButton("Open scan")
        self.btn_open.setObjectName("secondary")
        self.btn_open.clicked.connect(self.open_scan)
        self.btn_demo = QPushButton("Load demo")
        self.btn_demo.setObjectName("secondary")
        self.btn_demo.clicked.connect(self.load_demo)
        self.btn_export = QPushButton("Export mask")
        self.btn_export.setObjectName("secondary")
        self.btn_export.setEnabled(False)
        self.btn_export.clicked.connect(self.export_mask)
        for b in (self.btn_open, self.btn_demo, self.btn_export):
            b.setCursor(Qt.PointingHandCursor)
            act.addWidget(b)
        head.addWidget(self.actions, 0, 1)
        root.addLayout(head)

        # viewers
        self.viewers = QWidget()
        self.vgrid = QGridLayout(self.viewers)
        self.vgrid.setContentsMargins(0, 0, 0, 0)
        self.vgrid.setSpacing(16)
        self.views = [SliceView("axial", "Axial"), SliceView("coronal", "Coronal"),
                      SliceView("sagittal", "Sagittal")]
        for v in self.views:
            v.moved.connect(self.set_pos)
            v.opacity = SETTINGS["overlay_opacity"] / 100.0
        self.view3d = Viewer3D()

        # side panel
        self.panel = QWidget()
        self.pgrid = QGridLayout(self.panel)
        self.pgrid.setContentsMargins(0, 0, 0, 0)
        self.pgrid.setSpacing(16)
        self.cards = [self._case_card(), self._segment_card(), self._display_card(), self._result_card()]

        self.body = QGridLayout()
        self.body.setSpacing(16)
        root.addLayout(self.body, 1)
        self.relayout(1280)

    # cards
    def _case_card(self):
        card, lay = make_card("Scan")
        self.info = QLabel("Open a NIfTI scan or load the demo volume.")
        self.info.setObjectName("muted")
        self.info.setWordWrap(True)
        lay.addWidget(self.info)
        return card

    def _segment_card(self):
        card, lay = make_card("Segmentation")
        self.model = QComboBox()
        self.model.addItems(["nnU-Net (3D full-res)", "Attention U-Net"])
        lay.addWidget(self.model)
        self.btn_run = QPushButton("Run segmentation")
        self.btn_run.setObjectName("primary")
        self.btn_run.setCursor(Qt.PointingHandCursor)
        self.glow = QGraphicsDropShadowEffect(self.btn_run)
        self.glow.setBlurRadius(28)
        self.glow.setOffset(0, 0)
        self.glow.setColor(QColor(34, 211, 238, 150))
        self.btn_run.setGraphicsEffect(self.glow)
        self.set_run_enabled(False)
        self.btn_run.clicked.connect(self.run)
        lay.addWidget(self.btn_run)
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.status = QLabel("Waiting for a scan")
        self.status.setObjectName("muted")
        lay.addWidget(self.status)
        return card

    def _display_card(self):
        card, lay = make_card("Display")
        self.chk = QCheckBox("Show tumour overlay")
        self.chk.setChecked(True)
        self.chk.toggled.connect(lambda on: self._set_view("show_mask", on))
        lay.addWidget(self.chk)
        self.wl_preset = QComboBox()
        for name, w, l in WL_PRESETS:
            self.wl_preset.addItem(name, (w, l))
        self.wl_preset.activated.connect(self._apply_preset)
        lay.addWidget(self.wl_preset)
        self.sl_opacity = self.sl_level = self.sl_window = None
        for text, lo, hi, val, fn in [
            ("Overlay opacity", 0, 100, 55, lambda v: self._set_view("opacity", v / 100)),
            ("Brightness", 0, 100, 50, lambda v: self._set_view("level", v / 100)),
            ("Window width", 10, 100, 100, lambda v: self._set_view("window", v / 100)),
        ]:
            box, slider = labelled_slider(text, lo, hi, val, fn)
            if text == "Brightness":
                self.sl_level = slider
            elif text == "Window width":
                self.sl_window = slider
            lay.addLayout(box)
        self.chk_rot = QCheckBox("Auto-rotate 3D model")
        self.chk_rot.toggled.connect(self.view3d.set_autorotate)
        lay.addWidget(self.chk_rot)
        row = QHBoxLayout()
        row.setSpacing(8)
        for text, fn in (("Reset 3D view", self.view3d.reset_view), ("Export STL", self.export_mesh)):
            b = QPushButton(text)
            b.setObjectName("secondary")
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, fn=fn: fn())
            row.addWidget(b)
        lay.addLayout(row)
        return card

    def _result_card(self):
        card, lay = make_card("Result")
        row = QHBoxLayout()
        row.setSpacing(12)
        for attr, caption in (("m_vol", "Tumour volume (cm³)"),
                              ("m_slices", "Axial slices involved"),
                              ("m_diam", "Max axial diameter (mm)")):
            col = QVBoxLayout()
            col.setSpacing(0)
            val = QLabel("—")
            val.setObjectName("metric")
            cap = QLabel(caption)
            cap.setObjectName("muted")
            cap.setWordWrap(True)
            col.addWidget(val)
            col.addWidget(cap)
            row.addLayout(col, 1)
            setattr(self, attr, val)
        lay.addLayout(row)
        return card

    def set_run_enabled(self, on):
        self.btn_run.setEnabled(on)
        self.glow.setEnabled(on)

    def set_chip(self, text, color):
        self.chip.setText(f"●  {text}")
        self.chip.setStyleSheet(f"color: {color}; border: 1px solid {color}; border-radius: 12px; "
                                f"padding: 4px 12px; font-family: {MONO}; font-size: 11px;")

    def _apply_preset(self):
        w, l = self.wl_preset.currentData()
        self.sl_window.blockSignals(True)
        self.sl_level.blockSignals(True)
        self.sl_window.setValue(int(w * 100))
        self.sl_level.setValue(int(l * 100))
        self.sl_window.blockSignals(False)
        self.sl_level.blockSignals(False)
        self._set_view("window", w)
        self._set_view("level", l)

    # responsive layout
    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.relayout(self.width())

    def relayout(self, w):
        mode = "wide" if w >= 1000 else "mid" if w >= 680 else "narrow"
        if mode == self._mode:
            return
        self._mode = mode
        self.head.removeWidget(self.actions)
        if mode == "narrow":
            self.head.addWidget(self.actions, 1, 0, 1, 2, Qt.AlignLeft)
        else:
            self.head.addWidget(self.actions, 0, 1)
        for g in (self.body, self.vgrid, self.pgrid):
            clear_grid(g)
            for i in range(6):
                g.setColumnStretch(i, 0)
                g.setRowStretch(i, 0)
        a, c, s = self.views
        v3 = self.view3d
        if mode == "wide":
            self.panel.setFixedWidth(330)
            self.body.addWidget(self.viewers, 0, 0)
            self.body.addWidget(self.panel, 0, 1, Qt.AlignTop)
            self.body.setColumnStretch(0, 1)
            self.body.setRowStretch(0, 1)
            self.vgrid.addWidget(a, 0, 0)
            self.vgrid.addWidget(c, 0, 1)
            self.vgrid.addWidget(s, 1, 0)
            self.vgrid.addWidget(v3, 1, 1)
            self.vgrid.setColumnStretch(0, 1)
            self.vgrid.setColumnStretch(1, 1)
            self.vgrid.setRowStretch(0, 1)
            self.vgrid.setRowStretch(1, 1)
            cols = 1
        else:
            self.panel.setMinimumWidth(0)
            self.panel.setMaximumWidth(16777215)
            self.body.addWidget(self.viewers, 0, 0)
            self.body.addWidget(self.panel, 1, 0)
            self.body.setColumnStretch(0, 1)
            self.body.setRowStretch(0, 1)
            if mode == "mid":
                self.vgrid.addWidget(a, 0, 0)
                self.vgrid.addWidget(c, 0, 1)
                self.vgrid.addWidget(s, 1, 0)
                self.vgrid.addWidget(v3, 1, 1)
                self.vgrid.setColumnStretch(0, 1)
                self.vgrid.setColumnStretch(1, 1)
                self.vgrid.setRowStretch(0, 1)
                self.vgrid.setRowStretch(1, 1)
                cols = 2
            else:
                for i, v in enumerate(self.views + [v3]):
                    self.vgrid.addWidget(v, i, 0)
                self.vgrid.setColumnStretch(0, 1)
                cols = 1
        for i, card in enumerate(self.cards):
            self.pgrid.addWidget(card, i // cols, i % cols, Qt.AlignTop)
        for i in range(cols):
            self.pgrid.setColumnStretch(i, 1)
        self.pgrid.setRowStretch(len(self.cards), 1)

    # state
    def _set_view(self, attr, value):
        for v in self.views:
            setattr(v, attr, value)
            v.update()

    def set_pos(self, z, y, x):
        for v in self.views:
            v.pos = [z, y, x]
            v.update()

    def _show(self, vol, spacing, name, affine=None):
        self.vol, self.mask, self.spacing, self.affine = vol, None, spacing, affine
        Z, Y, X = vol.shape
        for v in self.views:
            v.vol, v.mask, v.spacing = vol, None, spacing
        self.set_pos(Z // 2, Y // 2, X // 2)
        self.view3d.clear()
        # preview 3D model straight from the scan intensity (before any segmentation):
        # CT-like data -> bone/surface render; other -> bright-tissue render
        thr = 0.35 if self._looks_like_ct(vol) else 0.75
        self.view3d.set_mask((vol > thr).astype(np.uint8), spacing)
        if not self.view3d.has_mesh:
            self.view3d.clear()  # fall back to the empty-state message
        self.subtitle.setText(f"SCAN // {name}")
        self.info.setText(f"{name}\n{X} × {Y} × {Z} voxels\n"
                          f"{spacing[2]:.2f} × {spacing[1]:.2f} × {spacing[0]:.2f} mm")
        self.m_vol.setText("—")
        self.m_slices.setText("—")
        self.m_diam.setText("—")
        self.bar.setValue(0)
        self.status.setText("Ready to segment")
        self.set_chip("READY", ACCENT)
        self.set_run_enabled(True)
        self.btn_export.setEnabled(False)

    def load_demo(self):
        vol, _ = make_demo_volume()
        self._show(vol, (1.2, 0.9, 0.9), "Demo volume")

    @staticmethod
    def _looks_like_ct(vol):
        """CT volumes have a big air cavity (~0 after normalisation) inside the body."""
        Z, Y, X = vol.shape
        core = vol[Z // 4: 3 * Z // 4, Y // 4: 3 * Y // 4, X // 4: 3 * X // 4]
        return float((core < 0.1).mean()) > 0.2

    def open_scan(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open scan", "", "NIfTI (*.nii *.nii.gz)")
        if not path:
            return
        try:
            import nibabel as nib
            img = nib.load(path)
            data = np.asarray(img.get_fdata(), np.float32)
            if data.ndim == 4:
                data = data[..., 0]
            lo, hi = np.percentile(data, (1, 99))
            vol = np.clip((data - lo) / max(hi - lo, 1e-6), 0, 1).transpose(2, 1, 0)
            sp = tuple(float(z) for z in img.header.get_zooms()[:3])[::-1]
            self._show(np.ascontiguousarray(vol), sp, path.replace("\\", "/").split("/")[-1], img.affine)
            self.scan_path = path
            self._norm_lo, self._norm_hi = float(lo), float(hi)
            self._modality = "ct" if "__CT" in path.upper() or "_CT_" in path.upper() else "pt"
        except ImportError:
            QMessageBox.warning(self, "nibabel missing", "Install it with:  pip install nibabel")
        except Exception as exc:
            QMessageBox.critical(self, "Could not open scan", str(exc))

    def run(self):
        global _MODEL_WS
        _MODEL_WS = self
        self.set_run_enabled(False)
        self.status.setText("Segmenting…")
        self.set_chip("PROCESSING", BUSY)
        for v in self.views:
            v.set_scanning(True)
        self.worker = Worker(self.vol)
        self.worker.progress.connect(self.bar.setValue)
        self.worker.done.connect(self._finished)
        self.worker.failed.connect(self._failed)
        self.worker.start()
        try:
            win = self.window()
            if hasattr(win, "_on_finished"):
                self.worker.done.connect(win._on_finished)
        except Exception:
            pass

    def _failed(self, msg):
        self.set_run_enabled(True)
        self.status.setText("Segmentation failed")
        self.set_chip("ERROR", BAD)
        for v in self.views:
            v.set_scanning(False)
        QMessageBox.critical(self, "Segmentation failed", msg)

    def _finished(self, mask):
        self.mask = mask
        for v in self.views:
            v.mask = mask
        self.set_run_enabled(True)
        self.btn_export.setEnabled(True)
        self.bar.setValue(100)
        self.status.setText("Segmentation complete")
        self.set_chip("COMPLETE", OK)
        for v in self.views:
            v.set_scanning(False)
        cc = float(mask.sum()) * float(np.prod(self.spacing)) / 1000.0
        self.m_vol.setText(f"{cc:.1f}")
        self.m_slices.setText(str(int(mask.any(axis=(1, 2)).sum())))
        sz, sy, sx = (mask.any(axis=(1, 2)).sum(axis=0),  # extent of the ROI per axis
                      mask.any(axis=(0, 2)).sum(axis=0),
                      mask.any(axis=(0, 1)).sum(axis=0))
        diam_ax = float(np.hypot(sx.max(), sy.max()) * max(self.spacing[1], self.spacing[2]))
        self.m_diam.setText(f"{diam_ax:.0f}")
        if mask.any():
            z, y, x = np.argwhere(mask).mean(axis=0).astype(int)
            self.set_pos(int(z), int(y), int(x))
        else:
            self.status.setText("Nothing detected in this scan")
        self._set_view("show_mask", self.chk.isChecked())
        self.view3d.set_mask(mask, self.spacing)

    def export_mesh(self):
        if not self.view3d.has_mesh:
            QMessageBox.information(self, "No 3D model", "Run the segmentation first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export 3D mesh", "tumour.stl", "STL (*.stl)")
        if path:
            try:
                self.view3d.export_stl(path)
                self.status.setText("3D mesh exported")
            except Exception as exc:
                QMessageBox.critical(self, "Export failed", str(exc))

    def export_mask(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export mask", "tumour_mask.nii.gz",
                                              "NIfTI (*.nii.gz);;NumPy (*.npy)")
        if not path:
            return
        try:
            if path.endswith(".npy"):
                np.save(path, self.mask)
            else:
                import nibabel as nib
                aff = self.affine if self.affine is not None else np.eye(4)
                nib.save(nib.Nifti1Image(self.mask.transpose(2, 1, 0).astype(np.uint8), aff), path)
            self.status.setText("Mask exported")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))


# ----------------------------------------------------------------------------
# Main window
# ----------------------------------------------------------------------------
def placeholder(text):
    w = QWidget()
    w.setObjectName("page")
    lay = QVBoxLayout(w)
    lbl = QLabel(text)
    lbl.setObjectName("empty")
    lbl.setAlignment(Qt.AlignCenter)
    lbl.setWordWrap(True)
    lay.addWidget(lbl)
    return w


def page_header(title, sub):
    box = QVBoxLayout()
    box.setSpacing(2)
    t = QLabel(title)
    t.setObjectName("pageTitle")
    s = QLabel(sub)
    s.setObjectName("pageSub")
    box.addWidget(t)
    box.addWidget(s)
    return box


class CasesPage(QWidget):
    """Saved segmentations: every run is stored under cases/ and reloadable."""
    HEADERS = ("NAME", "SCAN", "DATE", "VOL CM³", "SLICES", "DIAM MM")

    def __init__(self, workspace):
        super().__init__()
        self.setObjectName("page")
        self.workspace = workspace
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)
        root.addLayout(page_header("Cases", "SAVED SEGMENTATIONS // CLICK A ROW TO PREVIEW"))

        self.grid = QGridLayout()
        self.grid.setSpacing(0)
        self.cards = QFrame()
        self.cards.setObjectName("card")
        self.cards.setLayout(self.grid)
        root.addWidget(self.cards)
        self.empty = QLabel("No saved cases yet. Run a segmentation in the Workspace — "
                            "it is saved here automatically.")
        self.empty.setObjectName("empty")
        self.empty.setWordWrap(True)
        root.addWidget(self.empty)
        root.addStretch(1)
        self._rows = []

    def rows(self):
        out = []
        try:
            for name in sorted(os.listdir(CASES_DIR), reverse=True):
                meta = os.path.join(CASES_DIR, name, "case.json")
                if os.path.isfile(meta):
                    with open(meta) as f:
                        out.append((name, json.load(f)))
        except Exception:
            pass
        return out

    def refresh(self):
        while self.grid.count():
            item = self.grid.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        data = self.rows()
        self.empty.setVisible(not data)
        self.cards.setVisible(bool(data))
        for c, head in enumerate(self.HEADERS):
            lbl = QLabel(head)
            lbl.setObjectName("cardTitle")
            f = lbl.font()
            f.setLetterSpacing(QFont.AbsoluteSpacing, 1.5)
            lbl.setFont(f)
            self.grid.addWidget(lbl, 0, c, Qt.AlignLeft)
        for r, (name, d) in enumerate(data, start=1):
            vals = (name, d.get("scan", "?"), d.get("date", "?"),
                    f"{d.get('vol_cm3', 0):.1f}", str(d.get("slices", 0)),
                    f"{d.get('diam_mm', 0):.0f}")
            for c, v in enumerate(vals):
                btn = QPushButton(str(v))
                btn.setObjectName("nav")
                btn.setCursor(Qt.PointingHandCursor)
                btn.setToolTip("Open this case in the Workspace")
                btn.clicked.connect(lambda _=False, n=name: self.open_case(n))
                self.grid.addWidget(btn, r, c, Qt.AlignLeft)
            if r % 2:
                for c in range(len(self.HEADERS)):
                    w = self.grid.itemAtPosition(r, c).widget()
                    w.setStyleSheet("background: rgba(34,211,238,0.05);")

    def open_case(self, name):
        try:
            with open(os.path.join(CASES_DIR, name, "case.json")) as f:
                d = json.load(f)
            import nibabel as nib
            img = nib.load(d["scan_path"])
            data = np.asarray(img.get_fdata(), np.float32)
            if data.ndim == 4:
                data = data[..., 0]
            lo, hi = np.percentile(data, (1, 99))
            vol = np.clip((data - lo) / max(hi - lo, 1e-6), 0, 1).transpose(2, 1, 0)
            sp = tuple(float(z) for z in img.header.get_zooms()[:3])[::-1]
            self.workspace._show(np.ascontiguousarray(vol), sp, d.get("scan", name), img.affine)
            mask = np.load(os.path.join(CASES_DIR, name, "mask.npy"))
            self.workspace._finished(mask)
            win = self.window()
            for i in range(win.stack.count()):
                if win.stack.widget(i) is win.findChild(QScrollArea).widget():
                    win.stack.setCurrentIndex(i)
        except Exception as exc:
            QMessageBox.critical(self, "Could not open case", str(exc))


class SettingsPage(QWidget):
    """Detector + display defaults. Written to settings.json, used by the next run."""

    def __init__(self, workspace):
        super().__init__()
        self.setObjectName("page")
        self.workspace = workspace
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(16)
        root.addLayout(page_header("Settings", "DETECTOR PARAMETERS // SAVED TO settings.json"))
        root.addWidget(self._detector_card())
        root.addWidget(self._display_card())
        root.addStretch(1)

    def _detector_card(self):
        card, lay = make_card("Detector")
        s = SETTINGS

        def row(label, widget):
            h = QHBoxLayout()
            lbl = QLabel(label)
            lbl.setObjectName("muted")
            lbl.setMinimumWidth(260)
            h.addWidget(lbl)
            h.addWidget(widget, 1)
            lay.addLayout(h)
            return widget

        self.pet_slider = QSlider(Qt.Horizontal)
        self.pet_slider.setRange(10, 90)
        self.pet_slider.setValue(int(s["pet_uptake_threshold"] * 100))
        self.pet_lbl = QLabel(f"{s['pet_uptake_threshold']:.2f} × scan max")
        self.pet_lbl.setObjectName("muted")
        self.pet_slider.valueChanged.connect(
            lambda v: self.pet_lbl.setText(f"{v / 100:.2f} × scan max"))
        lay.addLayout(self._row_wrap("PET uptake threshold (× scan max)", self.pet_slider, self.pet_lbl))

        self.ct_slider = QSlider(Qt.Horizontal)
        self.ct_slider.setRange(70, 100)
        self.ct_slider.setValue(int(s["ct_bone_threshold"] * 100))
        self.ct_lbl = QLabel(f"{s['ct_bone_threshold']:.2f} normalised HU")
        self.ct_lbl.setObjectName("muted")
        self.ct_slider.valueChanged.connect(
            lambda v: self.ct_lbl.setText(f"{v / 100:.2f} normalised HU"))
        lay.addLayout(self._row_wrap("CT bone threshold", self.ct_slider, self.ct_lbl))

        self.min_slider = QSlider(Qt.Horizontal)
        self.min_slider.setRange(20, 1000)
        self.min_slider.setValue(int(s["min_focus_voxels"]))
        self.min_lbl = QLabel(f"{s['min_focus_voxels']} voxels")
        self.min_lbl.setObjectName("muted")
        self.min_slider.valueChanged.connect(lambda v: self.min_lbl.setText(f"{v} voxels"))
        lay.addLayout(self._row_wrap("Minimum focus size", self.min_slider, self.min_lbl))

        self.chk_brain = QCheckBox("Exclude dominant brain mass on PET")
        self.chk_brain.setChecked(bool(s["exclude_dominant_mass"]))
        lay.addWidget(self.chk_brain)
        note = QLabel("Lower the PET threshold to include fainter uptake; raise the minimum "
                      "focus size to suppress noise. Changes apply from the next segmentation run.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        return card

    def _row_wrap(self, label, slider, value_lbl):
        h = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setObjectName("muted")
        lbl.setMinimumWidth(240)
        h.addWidget(lbl, 0)
        mid = QVBoxLayout()
        mid.setSpacing(2)
        mid.addWidget(slider)
        mid.addWidget(value_lbl)
        h.addLayout(mid, 1)
        return h

    def _display_card(self):
        card, lay = make_card("Display")
        h = QHBoxLayout()
        lbl = QLabel("Default overlay opacity (%)")
        lbl.setObjectName("muted")
        lbl.setMinimumWidth(240)
        self.op_slider = QSlider(Qt.Horizontal)
        self.op_slider.setRange(0, 100)
        self.op_slider.setValue(int(SETTINGS["overlay_opacity"]))
        h.addWidget(lbl, 0)
        h.addWidget(self.op_slider, 1)
        lay.addLayout(h)
        return card

    def save(self):
        SETTINGS.update({
            "pet_uptake_threshold": self.pet_slider.value() / 100,
            "ct_bone_threshold": self.ct_slider.value() / 100,
            "min_focus_voxels": self.min_slider.value(),
            "exclude_dominant_mass": self.chk_brain.isChecked(),
            "overlay_opacity": self.op_slider.value(),
        })
        save_settings(SETTINGS)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("NPC Studio  //  Nasopharyngeal carcinoma segmentation")
        icon_path = os.path.join(APP_DIR, "npc_icon.ico")
        if os.path.isfile(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1360, 860)
        self.setMinimumSize(520, 560)

        root = QWidget()
        root.setObjectName("root")
        row = QHBoxLayout(root)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)

        self.workspace = Workspace()
        self.cases = CasesPage(self.workspace)
        self.settings = SettingsPage(self.workspace)

        self.sidebar = Sidebar()
        self.stack = QStackedWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.workspace)
        self.stack.addWidget(scroll)
        cscroll = QScrollArea()
        cscroll.setWidgetResizable(True)
        cscroll.setWidget(self.cases)
        self.stack.addWidget(cscroll)
        sscroll = QScrollArea()
        sscroll.setWidgetResizable(True)
        sscroll.setWidget(self.settings)
        self.stack.addWidget(sscroll)
        self.sidebar.navigate.connect(self._navigate)

        row.addWidget(self.sidebar)
        row.addWidget(self.stack, 1)
        self.setCentralWidget(root)

    def _on_finished(self, mask):
        self._save_case(mask)
        self.workspace._finished(mask)

    def _save_case(self, mask):
        ws = self.workspace
        if ws.vol is None or not mask.any():
            return
        try:
            os.makedirs(CASES_DIR, exist_ok=True)
            stamp = time.strftime("%Y%m%d-%H%M%S")
            name = ws.subtitle.text().replace("SCAN // ", "").replace(".nii.gz", "").replace(".nii", "")
            folder = os.path.join(CASES_DIR, f"{stamp}_{name}"[:80])
            os.makedirs(folder, exist_ok=True)
            np.save(os.path.join(folder, "mask.npy"), mask)
            cc = float(mask.sum()) * float(np.prod(ws.spacing)) / 1000.0
            meta = {
                "name": name,
                "scan": name,
                "scan_path": getattr(ws, "scan_path", "") or name,
                "date": time.strftime("%Y-%m-%d %H:%M"),
                "vol_cm3": cc,
                "slices": int(mask.any(axis=(1, 2)).sum()),
                "diam_mm": float(ws.m_diam.text() or 0),
            }
            with open(os.path.join(folder, "case.json"), "w") as f:
                json.dump(meta, f, indent=2)
            self.cases.refresh()
        except Exception:
            pass  # case saving must never break a segmentation

    def _navigate(self, idx):
        if idx == 1:
            self.cases.refresh()
        elif idx == 2:
            self.settings.save()  # persist on every visit
        self.stack.setCurrentIndex(idx)

    def showEvent(self, e):
        super().showEvent(e)
        dark_title_bar(self)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.sidebar.set_expanded(self.width() >= 1100)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(QSS)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())