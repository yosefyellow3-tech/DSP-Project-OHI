"""DSP Workbench: image and speech processing in ONE application.

Run:  python dsp_workbench.py

Structure of this single file
  1. Theme and styling
  2. Image DSP functions (spatial, intensity, FFT, edges, noise, transforms)
  3. Speech DSP functions (FFT, spectrogram, Butterworth filters, echo,
     spectral-subtraction noise reduction, hum removal)
  4. Small reusable widgets
  5. ImageModule   - the image processing interface
  6. SpeechModule  - the speech processing interface
  7. Start screen, navigation and main()

Every control change reprocesses from the ORIGINAL data, so repeated
adjustments never accumulate rounding or filtering errors.
"""
from __future__ import annotations

import math
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import numpy as np

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import (
    QEasingCurve, QEvent, QLocale, QObject, QPointF, QRectF, Qt, QUrl, QVariantAnimation, pyqtSignal,
)
from PyQt6.QtGui import QColor, QImage, QKeySequence, QPainter, QPainterPath, QPalette, QPen, QPixmap, QShortcut
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QFrame, QGraphicsDropShadowEffect, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QMainWindow, QMessageBox, QProgressDialog, QPushButton, QScrollArea, QSizePolicy,
    QSlider, QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)
from scipy import signal
from scipy.io import wavfile

# ============================================================================
# 1. THEME
# ============================================================================
BG, PANEL, FIELD, BORDER = "#071b29", "#0d2f3a", "#174655", "#2a6d76"
TEXT, MUTED, ACCENT, ACCENT_HOVER, INPUT = "#edf6f4", "#a8c4c1", "#16b8aa", "#42d5c6", "#37aeb7"
GOLD, GOLD_LIGHT = "#d2ad5c", "#f0d58a"

STYLE = f"""
QWidget {{ font-size: 10pt; }}
QPushButton {{ background:{FIELD}; color:{TEXT}; border:1px solid {BORDER}; border-radius:8px; padding:8px 12px; }}
QPushButton:hover {{ border-color:{ACCENT}; }}
QPushButton:pressed {{ background:{BORDER}; }}
QPushButton:disabled {{ color:#5d6370; border-color:{FIELD}; }}
QPushButton:checked {{ background:{GOLD}; border-color:{GOLD_LIGHT}; color:{BG}; font-weight:700; }}
QPushButton#primary {{ background:{ACCENT}; border-color:{ACCENT}; color:#ffffff; font-weight:700; }}
QPushButton#primary:hover {{ background:{ACCENT_HOVER}; }}
QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {{ border:2px solid {GOLD}; }}
QComboBox, QDoubleSpinBox, QSpinBox {{ min-height:28px; }}
QListWidget {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; padding:4px; }}
QListWidget::item {{ padding:8px; border-radius:6px; }}
QListWidget::item:selected {{ background:{GOLD}; color:{BG}; font-weight:600; }}
QTabWidget::pane {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; }}
QTabBar::tab {{ background:{FIELD}; padding:9px 22px; margin-right:4px;
               border-top-left-radius:8px; border-top-right-radius:8px; }}
QTabBar::tab:selected {{ background:{GOLD}; color:{BG}; font-weight:700; }}
QScrollArea {{ border:none; }}
QSlider::groove:horizontal {{ height:4px; background:{BORDER}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{ACCENT}; border-radius:2px; }}
QSlider::handle:horizontal {{ width:16px; margin:-6px 0; border-radius:8px; background:{TEXT}; }}
QSplitter::handle {{ background:transparent; width:8px; }}
QLabel#heading {{ color:{MUTED}; font-weight:700; padding:6px 2px 2px 2px; }}
QLabel#card {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:8px; padding:8px; }}
QLabel#note {{ color:{MUTED}; padding:4px; }}
QLabel#viewer {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; color:{MUTED}; }}
QWidget#topbar {{ background:{PANEL}; border-bottom:1px solid {BORDER}; }}
QLabel#moduleTitle {{ font-size:12pt; font-weight:700; color:{TEXT}; }}
QFrame#choice {{ background:{PANEL}; border:2px solid {BORDER}; border-radius:18px; }}
QFrame#choice[active="true"] {{ background:#123d43; border:2px solid {GOLD}; }}
QFrame#choice QLabel {{ background:transparent; }}
QLabel#choiceTitle {{ font-size:22pt; font-weight:700; color:{TEXT}; }}
QLabel#choiceText {{ font-size:11pt; color:{MUTED}; }}
QLabel#chip {{ background:{FIELD}; color:{MUTED}; border-radius:10px; padding:3px 10px; font-size:9pt; }}
QFrame#choice[active="true"] QLabel#chip {{ color:{TEXT}; }}
QPushButton#go {{ background:{ACCENT}; border:2px solid {ACCENT}; color:white; font-size:13pt;
                 font-weight:700; border-radius:22px; padding:10px 26px; }}
QLabel#hero {{ font-size:34pt; font-weight:800; color:{TEXT}; }}
QLabel#sub {{ font-size:12pt; color:{MUTED}; }}
QLabel#hint {{ font-size:10pt; color:{MUTED}; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, color in (
        (roles.Window, BG), (roles.WindowText, TEXT), (roles.Base, FIELD), (roles.AlternateBase, PANEL),
        (roles.Text, TEXT), (roles.Button, FIELD), (roles.ButtonText, TEXT), (roles.Highlight, GOLD),
        (roles.HighlightedText, BG), (roles.ToolTipBase, PANEL), (roles.ToolTipText, TEXT),
        (roles.PlaceholderText, MUTED),
    ):
        palette.setColor(role, QColor(color))
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#5d6370"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    matplotlib.rcParams.update({
        "font.size": 9, "figure.facecolor": PANEL, "axes.facecolor": BG, "axes.edgecolor": BORDER,
        "axes.labelcolor": MUTED, "axes.titlecolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": TEXT, "axes.grid": True, "grid.color": BORDER, "savefig.facecolor": PANEL,
    })


# ============================================================================
# 2. IMAGE DSP
# ============================================================================
CONTRAST_CONTROL_MAX = 1000


def odd_value(value: int) -> int:
    return max(3, int(value) | 1)


def clamp8(image: np.ndarray) -> np.ndarray:
    return np.clip(image, 0, 255).astype(np.uint8)


def to_gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def normalized_float(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255.0


def restore_channels(processed: np.ndarray, original: np.ndarray) -> np.ndarray:
    if original.ndim == 2 and processed.ndim == 3:
        return cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
    return processed


def rgb_qimage(image: np.ndarray) -> QImage:
    """Convert a BGR/gray uint8 NumPy image to a detached Qt image."""
    image = np.ascontiguousarray(clamp8(image))
    if image.ndim == 2:
        qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0],
                        QImage.Format.Format_Grayscale8)
    else:
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
    return qimage.copy()


def histogram(image: np.ndarray) -> np.ndarray:
    return cv2.calcHist([to_gray(image)], [0], None, [256], [0, 256]).ravel()


def fft_magnitude(image: np.ndarray) -> np.ndarray:
    """Return a display-ready centered FFT magnitude image."""
    gray = to_gray(image).astype(np.float32)
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(spectrum))
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def contrast_stretch(image, a, b, ya, yb, alpha, beta, gamma):
    """Three-branch transform from the lecture:
    alpha*r (r<a);  beta*(r-a)+Ya (a<=r<b);  gamma*(r-b)+Yb (r>=b)."""
    x = image.astype(np.float32)
    a8, b8 = float(np.clip(a, 0, 255)), float(np.clip(b, 0, 255))
    ya8, yb8 = float(np.clip(ya, 0, 255)), float(np.clip(yb, 0, 255))
    if a8 > b8:
        a8, b8, ya8, yb8 = b8, a8, yb8, ya8
    first = float(alpha) * x
    second = float(beta) * (x - a8) + ya8
    third = float(gamma) * (x - b8) + yb8
    return clamp8(np.where(x < a8, first, np.where(x < b8, second, third)))


def intensity_clip(image, low, high):
    """Below the low cutoff -> 0, above the high cutoff -> 255, between: unchanged."""
    low_value, high_value = sorted((int(low), int(high)))
    source = image.astype(np.uint8)
    return np.where(source < low_value, 0, np.where(source > high_value, 255, source)).astype(np.uint8)


def arithmetic_mean(image, k):
    return cv2.blur(image, (k, k))


def geometric_mean(image, k):
    x = np.maximum(normalized_float(image), 1e-6)
    return clamp8(np.exp(cv2.blur(np.log(x), (k, k))) * 255)


def harmonic_mean(image, k):
    x = np.maximum(normalized_float(image), 1e-6)
    denominator = cv2.blur(1.0 / x, (k, k))
    return clamp8((1.0 / np.maximum(denominator, 1e-6)) * 255)


def contraharmonic_mean(image, k, q):
    x = normalized_float(image)
    numerator = cv2.blur(np.power(x, q + 1), (k, k))
    denominator = cv2.blur(np.power(np.maximum(x, 1e-6), q), (k, k))
    return clamp8(np.divide(numerator, np.maximum(denominator, 1e-6)) * 255)


def midpoint_filter(image, k):
    kernel = np.ones((k, k), np.uint8)
    return ((cv2.erode(image, kernel, borderType=cv2.BORDER_REFLECT) // 2) +
            (cv2.dilate(image, kernel, borderType=cv2.BORDER_REFLECT) // 2))


def alpha_trimmed(image, k, d):
    """Vectorized alpha-trimmed mean: drop d/2 lowest and d/2 highest values in each window."""
    pad = k // 2
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(0, 1))
    if image.ndim == 3:
        ordered = np.sort(windows.reshape(image.shape[0], image.shape[1], image.shape[2], -1), axis=-1)
    else:
        ordered = np.sort(windows.reshape(image.shape[0], image.shape[1], -1), axis=-1)
    count = ordered.shape[-1]
    trim = min(max(0, d // 2), (count - 1) // 2)
    return clamp8(np.mean(ordered[..., trim:count - trim], axis=-1))


def spatial_filter(image, name, k, q, passes, trim):
    if name == "Arithmetic Mean":
        return arithmetic_mean(image, k)
    if name == "Gaussian Blur":
        return cv2.GaussianBlur(image, (k, k), 0)
    if name == "Geometric Mean":
        return geometric_mean(image, k)
    if name == "Harmonic Mean":
        return harmonic_mean(image, k)
    if name == "Contraharmonic Mean":
        return contraharmonic_mean(image, k, q)
    if name == "Median":
        result = image
        for _ in range(max(1, passes)):
            result = cv2.medianBlur(result, k)
        return result
    if name == "Max (pepper removal)":
        return cv2.dilate(image, np.ones((k, k), np.uint8))
    if name == "Min (salt removal)":
        return cv2.erode(image, np.ones((k, k), np.uint8))
    if name == "Midpoint":
        return midpoint_filter(image, k)
    if name == "Alpha-Trimmed Mean":
        return alpha_trimmed(image, k, trim)
    return image


def fft_filter(image, kind, cutoff, order, bandwidth):
    """Centered 2-D FFT mask on the luminance. Returns (filtered image, log spectrum)."""
    gray = to_gray(image).astype(np.float32)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    distance = np.sqrt((x - w // 2) ** 2 + (y - h // 2) ** 2)
    d0 = max(1.0, cutoff)
    if kind == "Ideal Low-Pass":
        mask = (distance <= d0).astype(np.float32)
    elif kind == "Butterworth Low-Pass":
        mask = 1 / (1 + (distance / d0) ** (2 * order))
    elif kind == "Gaussian Low-Pass":
        mask = np.exp(-(distance ** 2) / (2 * d0 ** 2))
    elif kind == "Ideal High-Pass":
        mask = (distance > d0).astype(np.float32)
    elif kind == "Butterworth High-Pass":
        mask = 1 / (1 + (d0 / np.maximum(distance, 1e-6)) ** (2 * order))
    elif kind == "Gaussian High-Pass":
        mask = 1 - np.exp(-(distance ** 2) / (2 * d0 ** 2))
    elif kind == "Frequency Laplacian":
        mask = -4 * math.pi ** 2 * distance ** 2
    else:  # Butterworth band-reject
        half = max(0.5, bandwidth / 2)
        mask = 1 / (1 + ((distance * max(half, 1e-6)) / np.maximum(distance ** 2 - d0 ** 2, 1e-6)) ** (2 * order))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * mask)))
    result = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    magnitude = cv2.normalize(np.log1p(np.abs(spectrum)), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return restore_channels(result, image), magnitude


def add_noise(image, noise, amount, frequency):
    rng = np.random.default_rng()
    x = image.astype(np.float32)
    if noise == "Gaussian":
        x += rng.normal(0, amount * 40, x.shape)
    elif noise == "Uniform":
        x += rng.uniform(-amount * 60, amount * 60, x.shape)
    elif noise == "Exponential":
        x += rng.exponential(amount * 25, x.shape) - amount * 25
    elif noise in ("Salt", "Pepper", "Salt & Pepper"):
        mask = rng.random(x.shape[:2]) < amount / 10
        if noise == "Salt":
            salt = np.ones(mask.shape, dtype=bool)
        elif noise == "Pepper":
            salt = np.zeros(mask.shape, dtype=bool)
        else:
            salt = rng.random(x.shape[:2]) < 0.5
        x[mask & salt] = 255
        x[mask & ~salt] = 0
    elif noise == "Sinusoidal Periodic":
        w = x.shape[1]
        xx = np.arange(w, dtype=np.float32)[None, :]
        pattern = amount * 35 * np.sin(2 * np.pi * frequency * xx / max(w, 1))
        x += pattern if x.ndim == 2 else pattern[..., None]
    return clamp8(x)


def edge_filter(image, method, threshold):
    gray = to_gray(image)
    if method == "Sobel":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.Canny(gray, threshold, min(255, threshold * 2))


def transform_image(image, rotation, scale):
    """Rotate about the center and scale, keeping the original canvas size."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rotation, max(0.05, scale))
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)


# ============================================================================
# 3. SPEECH DSP
# ============================================================================
def load_wav(path) -> tuple[np.ndarray, int]:
    """Read a WAV file (8/16/24/32-bit integer or float) as mono float64 in [-1, 1]."""
    rate, data = wavfile.read(str(path))
    if data.dtype == np.uint8:                      # 8-bit WAV is unsigned
        x = (data.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(data.dtype, np.integer):
        x = data.astype(np.float64) / (np.iinfo(data.dtype).max + 1.0)
    else:
        x = data.astype(np.float64)
    if x.ndim == 2:                                 # average the channels to mono
        x = x.mean(axis=1)
    if x.size == 0:
        raise ValueError("The WAV file contains no samples.")
    return np.nan_to_num(x), int(rate)


def save_wav(path, x: np.ndarray, rate: int) -> None:
    wavfile.write(str(path), rate, (np.clip(x, -1, 1) * 32767).astype(np.int16))


def fft_spectrum(x: np.ndarray, rate: int):
    """One-sided FFT, X[k] = sum x[n] e^(-j2*pi*k*n/N), Hann window. Returns (Hz, dB)."""
    window = np.hanning(len(x)) if len(x) > 2 else np.ones(len(x))
    magnitude = 2 * np.abs(np.fft.rfft(x * window)) / max(window.sum(), 1e-12)
    return np.fft.rfftfreq(len(x), 1 / rate), 20 * np.log10(magnitude + 1e-8)


def stft_spectrogram(x: np.ndarray, rate: int):
    """Short-time Fourier transform power in dB (about 25 ms frames, 75% overlap)."""
    n = min(len(x), max(64, int(0.025 * rate)))
    f, t, power = signal.spectrogram(x, rate, window="hann", nperseg=n,
                                     noverlap=int(0.75 * n), nfft=max(512, n))
    return f, t, 10 * np.log10(power + 1e-12)


def butter_filter(x, rate, kind, low, high=3400.0, order=5):
    """Zero-phase Butterworth: |H|^2 = 1/(1+(f/fc)^2N). kind: lowpass, highpass, bandpass."""
    top = rate / 2 * 0.99
    low = float(np.clip(low, 10, top))
    if kind == "bandpass":
        high = float(np.clip(high, 10, top))
        if low >= high:
            raise ValueError("The low cutoff must be below the high cutoff.")
        edges = [low, high]
    else:
        edges = low
    sos = signal.butter(order, edges, btype=kind, fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x, padlen=min(len(x) - 1, 6 * order + 3))


def echo_effect(x, rate, delay_ms, decay, repeats=1):
    """y[n] = x[n] + sum_k decay^k x[n - kD]."""
    d = max(1, int(round(rate * delay_ms / 1000)))
    y = np.zeros(len(x) + d * repeats)
    for k in range(repeats + 1):
        y[k * d:k * d + len(x)] += decay ** k * x
    return y


def spectral_subtraction(x, rate, strength=1.5, noise_seconds=0.5, floor=0.05):
    """Noise estimated from the first `noise_seconds` (noise only), then
    gain = max(1 - strength*|N|/|X|, floor) per time-frequency bin."""
    n = min(len(x), 2 ** int(round(np.log2(0.032 * rate))))
    hop = max(1, n // 4)
    _, t, X = signal.stft(x, rate, nperseg=n, noverlap=n - hop)
    quiet = t <= max(noise_seconds, t[min(1, len(t) - 1)])
    noise = np.mean(np.abs(X[:, quiet]), axis=1, keepdims=True)
    gain = np.maximum(1 - strength * noise / (np.abs(X) + 1e-12), floor)
    _, y = signal.istft(X * gain, rate, nperseg=n, noverlap=n - hop)
    return y[:len(x)]


def remove_hum(x, rate, mains_hz=50.0):
    """Notch filters at the mains frequency and its next two harmonics."""
    for f in (mains_hz, 2 * mains_hz, 3 * mains_hz):
        if f < rate / 2 * 0.99:
            b, a = signal.iirnotch(f, 30.0, fs=rate)
            x = signal.filtfilt(b, a, x, padlen=min(len(x) - 1, 9))
    return x


def add_white_noise(x, snr_db, seed=0):
    """Add white noise at the requested signal-to-noise ratio.

    SNR is signal power divided by noise power, so a smaller SNR intentionally
    adds more audible noise: 5 dB is noisier than 20 dB.
    """
    signal_rms = float(np.sqrt(np.mean(np.square(x))))
    noise_rms = signal_rms / (10.0 ** (float(snr_db) / 20.0))
    noise = np.random.default_rng(seed).normal(0.0, noise_rms, len(x))
    return x + noise


def add_hum(x, rate, mains_hz=50.0, level=0.1):
    return x + level * np.sin(2 * np.pi * mains_hz * np.arange(len(x)) / rate)


def limit_peak(x):
    peak = np.max(np.abs(x))
    return x * (0.99 / peak) if peak > 0.99 else x


INTERNAL_AUDIO_LIMIT = 5.0


def apply_volume(x: np.ndarray, multiplier: float) -> np.ndarray:
    """Apply output gain using an expanded internal range for graph viewing.

    WAV playback/export still converts samples to the standard -1..1 range.
    """
    return np.clip(np.asarray(x, dtype=np.float64) * float(multiplier),
                   -INTERNAL_AUDIO_LIMIT, INTERNAL_AUDIO_LIMIT)


# ============================================================================
# 4. SMALL WIDGETS
# ============================================================================
class WheelGuard(QObject):
    """The mouse wheel must not change a control the user has not clicked."""

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Wheel and not widget.hasFocus():
            event.ignore()
            return True
        return False


def guard_controls(root: QWidget, guard: WheelGuard) -> None:
    for kind in (QSlider, QAbstractSpinBox, QComboBox):
        for widget in root.findChildren(kind):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(guard)


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("heading")
    return label


class SliderField(QWidget):
    """A slider and a number box that stay in sync; emits valueChanged(float)."""

    valueChanged = pyqtSignal(float)

    def __init__(self, low: float, high: float, value: float):
        super().__init__()
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(low), int(high))
        self.slider.setValue(int(value))
        self.slider.setMinimumWidth(120)
        self.spin = QDoubleSpinBox()
        self.spin.setRange(float(low), float(high))
        self.spin.setDecimals(2)
        self.spin.setValue(float(value))
        self.spin.setMinimumWidth(82)
        self.spin.setKeyboardTracking(False)        # type a number, then press Enter
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.slider, 1)
        row.addWidget(self.spin)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _from_slider(self, v: int) -> None:
        self.spin.blockSignals(True); self.spin.setValue(float(v)); self.spin.blockSignals(False)
        self.valueChanged.emit(float(v))

    def _from_spin(self, v: float) -> None:
        self.slider.blockSignals(True); self.slider.setValue(int(round(v))); self.slider.blockSignals(False)
        self.valueChanged.emit(float(v))

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, v: float) -> None:
        self.spin.setValue(float(v))


class ImageViewer(QLabel):
    """Shows a NumPy image scaled to fit, keeping its aspect ratio."""

    def __init__(self, empty: str):
        super().__init__(empty)
        self.setObjectName("viewer")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(200, 150)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._pixmap: Optional[QPixmap] = None

    def set_image(self, image: Optional[np.ndarray], empty: str) -> None:
        if image is None:
            self._pixmap = None
            self.clear()
            self.setText(empty)
            return
        self._pixmap = QPixmap.fromImage(rgb_qimage(image))
        self._refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh()

    def _refresh(self) -> None:
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation))


class HistogramCanvas(FigureCanvasQTAgg):
    """Compact live histogram for the original and processed image."""

    def __init__(self):
        self.figure = Figure(figsize=(7, 2.2), tight_layout=True)
        super().__init__(self.figure)
        self.axes = self.figure.subplots()
        self.setMinimumHeight(150)

    def update_histograms(self, original: Optional[np.ndarray], processed: Optional[np.ndarray]) -> None:
        self.axes.clear()
        if original is not None:
            self.axes.plot(np.arange(256), histogram(original), color="#60a5fa",
                           linewidth=1.0, label="Original")
        if processed is not None:
            self.axes.plot(np.arange(256), histogram(processed), color=ACCENT,
                           linewidth=1.0, label="Processed")
        self.axes.set_title("Grayscale intensity histogram")
        self.axes.set_xlabel("Intensity")
        self.axes.set_ylabel("Pixels")
        self.axes.set_xlim(0, 255)
        self.axes.grid(True, alpha=0.25)
        if original is not None or processed is not None:
            self.axes.legend(loc="upper right")
        self.draw_idle()


# ============================================================================
# 5. IMAGE MODULE
# ============================================================================
@dataclass
class ImageRecord:
    path: Path
    original: np.ndarray
    processed: np.ndarray
    spectrum: Optional[np.ndarray] = None


FREQ_TYPES = ["None", "Ideal Low-Pass", "Butterworth Low-Pass", "Gaussian Low-Pass", "Ideal High-Pass",
              "Butterworth High-Pass", "Gaussian High-Pass", "Frequency Laplacian", "Band-Reject (Butterworth)"]
SPATIAL_FILTERS = ["None", "Arithmetic Mean", "Gaussian Blur", "Geometric Mean", "Harmonic Mean",
                   "Contraharmonic Mean", "Median", "Max (pepper removal)", "Min (salt removal)",
                   "Midpoint", "Alpha-Trimmed Mean"]
NOISE_TYPES = ["None", "Gaussian", "Salt", "Pepper", "Salt & Pepper", "Uniform", "Exponential",
               "Sinusoidal Periodic"]
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)"


class ImageModule(QWidget):
    SECTIONS = ("Intensity", "Spatial", "Edges", "Transform", "Sharpening", "Frequency", "Noise")

    def __init__(self):
        super().__init__()
        self.status_text = "Import an image to begin."
        self._busy = False                      # True while many controls change at once
        self._controls: list[tuple[QWidget, object]] = []   # (widget, default value)
        self._rows: list[tuple[QFormLayout, QWidget, object]] = []  # (form, widget, visible-when)
        self._build_ui()
        self.update_rows()
        self.clear_workspace()

    # ---------- interface ----------
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        root.addWidget(splitter)

        left = QWidget(); left.setMinimumWidth(220)
        lv = QVBoxLayout(left)
        self.add_button = QPushButton("Import Images…"); self.add_button.setObjectName("primary")
        self.add_button.setShortcut(QKeySequence("Ctrl+O")); self.add_button.setToolTip("Import images (Ctrl+O)")
        self.remove_button = QPushButton("Remove Selected")
        self.media_list = QListWidget()
        self.batch_button = QPushButton("Process && Export All…")
        self.batch_button.setToolTip("Run the current settings on every loaded image and save to a folder")
        self.save_button = QPushButton("Save Current…"); self.save_button.setShortcut(QKeySequence("Ctrl+S"))
        self.save_button.setToolTip("Save the processed image (Ctrl+S)")
        self.reset_button = QPushButton("Reset Current")
        self.reset_button.setToolTip("Show the original again for the selected image")
        lv.addWidget(self.add_button); lv.addWidget(self.remove_button)
        lv.addWidget(heading("IMPORTED IMAGES")); lv.addWidget(self.media_list, 1)
        lv.addWidget(self.batch_button); lv.addWidget(self.save_button); lv.addWidget(self.reset_button)
        splitter.addWidget(left)

        center = QWidget()
        cv = QVBoxLayout(center)
        self.image_tabs = QTabWidget()

        self.original_view = ImageViewer("Original image")
        self.processed_view = ImageViewer("Processed image")
        images_page = QWidget(); images_layout = QHBoxLayout(images_page)
        for title, view in (("ORIGINAL", self.original_view), ("PROCESSED", self.processed_view)):
            box = QVBoxLayout(); box.addWidget(heading(title)); box.addWidget(view, 1)
            images_layout.addLayout(box, 1)
        self.image_tabs.addTab(images_page, "Original and Processed")

        fft_page = QWidget(); fft_layout = QHBoxLayout(fft_page)
        self.original_spectrum_view = ImageViewer("Original FFT spectrum")
        self.processed_spectrum_view = ImageViewer("Processed FFT spectrum")
        for title, view in (("ORIGINAL FFT", self.original_spectrum_view),
                            ("PROCESSED FFT", self.processed_spectrum_view)):
            box = QVBoxLayout(); box.addWidget(heading(title)); box.addWidget(view, 1)
            fft_layout.addLayout(box, 1)
        self.image_tabs.addTab(fft_page, "FFT Original and Processed")

        histogram_page = QWidget(); histogram_layout = QVBoxLayout(histogram_page)
        histogram_layout.addWidget(heading("ORIGINAL VS PROCESSED"))
        self.histogram_view = HistogramCanvas()
        histogram_layout.addWidget(self.histogram_view, 1)
        self.image_tabs.addTab(histogram_page, "Histogram Original and Processed")

        cv.addWidget(self.image_tabs, 1)
        self.status = QLabel(); self.status.setObjectName("note"); self.status.setWordWrap(True)
        cv.addWidget(self.status)
        splitter.addWidget(center)

        right = QScrollArea(); right.setWidgetResizable(True); right.setMinimumWidth(370)
        right.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QWidget(); pv = QVBoxLayout(panel)
        self.reset_values_button = QPushButton("Reset All Values to Defaults")
        self.reset_values_button.setToolTip("Restore every control to its default value")
        pv.addWidget(self.reset_values_button)
        nav = QWidget(); grid = QGridLayout(nav); grid.setContentsMargins(0, 0, 0, 0); grid.setSpacing(6)
        self.nav = QButtonGroup(self)
        self.pages = QStackedWidget()
        for index, name in enumerate(self.SECTIONS):
            button = QPushButton(name); button.setCheckable(True)
            self.nav.addButton(button, index); grid.addWidget(button, index // 2, index % 2)
        self.nav.idClicked.connect(self.pages.setCurrentIndex)
        self.nav.button(0).setChecked(True)
        pv.addWidget(nav); pv.addWidget(self.pages, 1)
        self._build_pages()
        right.setWidget(panel); splitter.addWidget(right)
        splitter.setStretchFactor(1, 1); splitter.setSizes([240, 860, 390])

        self._guard = WheelGuard(self)
        guard_controls(self.pages, self._guard)

        self.add_button.clicked.connect(self.add_images)
        self.remove_button.clicked.connect(self.remove_selected)
        self.save_button.clicked.connect(self.save_current)
        self.batch_button.clicked.connect(self.batch_export)
        self.reset_button.clicked.connect(self.reset_current)
        self.reset_values_button.clicked.connect(self.reset_all_values)
        self.media_list.currentItemChanged.connect(lambda *_: self.show_current())

    # ---------- control factories ----------
    def _page(self) -> QFormLayout:
        page = QWidget()
        form = QFormLayout(page)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8); form.setContentsMargins(10, 10, 10, 10)
        holder = QWidget(); hv = QVBoxLayout(holder); hv.setContentsMargins(0, 0, 0, 0)
        hv.addWidget(page); hv.addStretch()
        self.pages.addWidget(holder)
        return form

    def _register(self, widget, default, signal_, when, form) -> None:
        self._controls.append((widget, default))
        signal_.connect(self.reprocess)
        if when is not None:
            self._rows.append((form, widget, when))

    def _check(self, form, text, when=None) -> QCheckBox:
        box = QCheckBox(text); form.addRow(box)
        self._register(box, False, box.stateChanged, when, form)
        box.stateChanged.connect(self.update_rows)
        return box

    def _combo(self, form, label, items, when=None) -> QComboBox:
        combo = QComboBox(); combo.addItems(items); form.addRow(label, combo)
        self._register(combo, 0, combo.currentIndexChanged, when, form)
        combo.currentIndexChanged.connect(self.update_rows)
        return combo

    def _dbl(self, form, label, low, high, value, step, when=None) -> QDoubleSpinBox:
        box = QDoubleSpinBox(); box.setRange(low, high); box.setValue(value)
        box.setSingleStep(step); box.setDecimals(2); form.addRow(label, box)
        self._register(box, value, box.valueChanged, when, form)
        return box

    def _int(self, form, label, low, high, value, step, when=None):
        from PyQt6.QtWidgets import QSpinBox
        box = QSpinBox(); box.setRange(low, high); box.setValue(value); box.setSingleStep(step)
        form.addRow(label, box)
        self._register(box, value, box.valueChanged, when, form)
        return box

    def _slide(self, form, label, low, high, value, when=None) -> SliderField:
        field = SliderField(low, high, value); form.addRow(label, field)
        self._register(field, value, field.valueChanged, when, form)
        return field

    def _build_pages(self) -> None:
        # Intensity. Defaults are the lecture example: a=50, b=150, Ya=30, Yb=200, alpha=0.2, beta=2, gamma=1.
        f = self._page()
        self.negative = self._check(f, "Negative image")
        self.stretch = self._check(f, "Contrast stretching")
        on = lambda: self.stretch.isChecked()
        self.a = self._slide(f, "a", 1, CONTRAST_CONTROL_MAX, 50, on)
        self.b = self._slide(f, "b", 1, CONTRAST_CONTROL_MAX, 150, on)
        self.ya = self._slide(f, "Ya", 1, CONTRAST_CONTROL_MAX, 30, on)
        self.yb = self._slide(f, "Yb", 1, CONTRAST_CONTROL_MAX, 200, on)
        self.alpha = self._dbl(f, "α", 0.0, 4.0, 0.2, 0.05, on)
        self.beta = self._dbl(f, "β", 0.0, 4.0, 2.0, 0.05, on)
        self.gamma = self._dbl(f, "γ", 0.0, 4.0, 1.0, 0.05, on)
        self.clip = self._check(f, "Intensity clipping")
        self.low_cut = self._slide(f, "Low cutoff", 0, 255, 50, lambda: self.clip.isChecked())
        self.high_cut = self._slide(f, "High cutoff", 0, 255, 150, lambda: self.clip.isChecked())
        self.log = self._check(f, "Logarithmic range compression")
        self.log_c = self._dbl(f, "Log c", 0.1, 20, 1.0, 0.1, lambda: self.log.isChecked())
        self.equalize = self._check(f, "Histogram equalization")

        # Spatial
        f = self._page()
        self.spatial_name = self._combo(f, "Active filter", SPATIAL_FILTERS)
        name = lambda: self.spatial_name.currentText()
        self.kernel = self._combo(f, "Kernel size", ["3", "5", "7", "9"], lambda: name() != "None")
        self.q = self._dbl(f, "Order Q", -5, 5, 1.0, 0.1, lambda: name() == "Contraharmonic Mean")
        self.passes = self._slide(f, "Median passes", 1, 5, 1, lambda: name() == "Median")
        self.trim = self._slide(f, "Trimmed pixels d", 0, 40, 4, lambda: name() == "Alpha-Trimmed Mean")

        # Edges
        f = self._page()
        self.edge_method = self._combo(f, "Edge detector", ["None", "Sobel", "Canny"])
        self.edge_threshold = self._int(f, "Canny threshold", 1, 255, 80, 1,
                                        lambda: self.edge_method.currentText() == "Canny")

        # Transform
        f = self._page()
        self.rotation = self._dbl(f, "Rotation (°)", -180, 180, 0, 1)
        self.scale = self._dbl(f, "Scale", 0.1, 4, 1.0, 0.1)

        # Sharpening
        f = self._page()
        self.laplacian = self._check(f, "Laplacian sharpening")
        self.lap_mask = self._combo(f, "Mask", ["4-neighbor", "8-neighbor"], lambda: self.laplacian.isChecked())
        self.unsharp = self._check(f, "Unsharp masking")
        self.unsharp_kernel = self._int(f, "Blur kernel", 3, 31, 5, 2, lambda: self.unsharp.isChecked())
        self.unsharp_weight = self._dbl(f, "Weight", 0.1, 5, 1.0, 0.1, lambda: self.unsharp.isChecked())
        self.highboost = self._check(f, "High-boost filtering")
        self.boost = self._dbl(f, "Boost factor A", 1, 5, 2.0, 0.1, lambda: self.highboost.isChecked())

        # Frequency
        f = self._page()
        self.freq_type = self._combo(f, "Filter type", FREQ_TYPES)
        ftype = lambda: self.freq_type.currentText()
        self.cutoff = self._slide(f, "Cutoff D₀", 1, 200, 40, lambda: ftype() != "None")
        self.order = self._slide(f, "Butterworth order n", 1, 10, 2, lambda: "Butterworth" in ftype())
        self.bandwidth = self._slide(f, "Band width W", 1, 200, 20, lambda: "Band-Reject" in ftype())

        # Noise
        f = self._page()
        self.noise_type = self._combo(f, "Noise type", NOISE_TYPES)
        self.noise_amount = self._dbl(f, "Amount", 0.01, 10, 1.0, 0.05, lambda: self.noise_type.currentText() != "None")
        self.noise_frequency = self._dbl(f, "Frequency", 1, 100, 12, 1,
                                         lambda: self.noise_type.currentText() == "Sinusoidal Periodic")

    def update_rows(self, *_) -> None:
        """Show only the parameters that matter for the current choices."""
        for form, widget, when in self._rows:
            form.setRowVisible(widget, bool(when()))

    def reset_all_values(self) -> None:
        self._busy = True
        try:
            for widget, default in self._controls:
                if isinstance(widget, QCheckBox):
                    widget.setChecked(bool(default))
                elif isinstance(widget, QComboBox):
                    widget.setCurrentIndex(int(default))
                else:
                    widget.setValue(default)
        finally:
            self._busy = False
        self.update_rows()
        self.reprocess()

    # ---------- processing ----------
    def render(self, original: np.ndarray) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run the whole pipeline on the original pixels with the current settings."""
        result, spectrum = original.copy(), None
        if self.negative.isChecked():
            result = 255 - result
        if self.stretch.isChecked():
            result = contrast_stretch(result, self.a.value(), self.b.value(), self.ya.value(), self.yb.value(),
                                      self.alpha.value(), self.beta.value(), self.gamma.value())
        if self.clip.isChecked():
            result = intensity_clip(result, self.low_cut.value(), self.high_cut.value())
        if self.log.isChecked():
            result = clamp8(self.log_c.value() * np.log1p(result.astype(np.float32)))
        if self.equalize.isChecked():
            if result.ndim == 2:
                result = cv2.equalizeHist(result)
            else:
                lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
                lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0])
                result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        if self.rotation.value() != 0 or self.scale.value() != 1:
            result = transform_image(result, self.rotation.value(), self.scale.value())
        if self.noise_type.currentText() != "None":
            result = add_noise(result, self.noise_type.currentText(), self.noise_amount.value(),
                               self.noise_frequency.value())
        if self.spatial_name.currentText() != "None":
            result = spatial_filter(result, self.spatial_name.currentText(), int(self.kernel.currentText()),
                                    self.q.value(), int(self.passes.value()), int(self.trim.value()))
        if self.edge_method.currentText() != "None":
            result = edge_filter(result, self.edge_method.currentText(), self.edge_threshold.value())
        if self.laplacian.isChecked():
            kernel = (np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32) if self.lap_mask.currentIndex()
                      else np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32))
            result = clamp8(result.astype(np.float32) - cv2.filter2D(result.astype(np.float32), -1, kernel))
        if self.unsharp.isChecked():
            k = odd_value(self.unsharp_kernel.value())
            blurred = cv2.GaussianBlur(result, (k, k), 0)
            result = clamp8(result.astype(np.float32) +
                            self.unsharp_weight.value() * (result.astype(np.float32) - blurred.astype(np.float32)))
        if self.highboost.isChecked():
            blurred = cv2.GaussianBlur(result, (5, 5), 0)
            result = clamp8(self.boost.value() * result.astype(np.float32) - blurred.astype(np.float32))
        if self.freq_type.currentText() != "None":
            result, spectrum = fft_filter(result, self.freq_type.currentText(), self.cutoff.value(),
                                          int(self.order.value()), self.bandwidth.value())
        return clamp8(result), spectrum

    def current(self) -> Optional[ImageRecord]:
        item = self.media_list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def reprocess(self, *_) -> None:
        if self._busy:
            return
        record = self.current()
        if record is None:
            return
        try:
            record.processed, record.spectrum = self.render(record.original)
            self.show_record(record)
        except Exception as exc:                # keep the interface alive whatever the input
            self.status.setText(f"Processing error: {exc}")

    def show_record(self, record: ImageRecord) -> None:
        self.original_view.set_image(record.original, "Original image")
        self.processed_view.set_image(record.processed, "Processed image")
        self.original_spectrum_view.set_image(fft_magnitude(record.original), "Original FFT spectrum")
        self.processed_spectrum_view.set_image(fft_magnitude(record.processed), "Processed FFT spectrum")
        self.histogram_view.update_histograms(record.original, record.processed)
        before, after = histogram(record.original), histogram(record.processed)
        self.status.setText(f"{record.path.name}  |  {record.original.shape[1]}×{record.original.shape[0]}  |  "
                            f"histogram totals: original {int(before.sum()):,}, processed {int(after.sum()):,}")

    def show_current(self) -> None:
        if self.current() is None:
            self.clear_workspace()
        else:
            self.reprocess()

    def clear_workspace(self) -> None:
        self.original_view.set_image(None, "No image selected")
        self.processed_view.set_image(None, "No image selected")
        self.original_spectrum_view.set_image(None, "Original FFT spectrum")
        self.processed_spectrum_view.set_image(None, "Processed FFT spectrum")
        self.histogram_view.update_histograms(None, None)
        self.status.setText(self.status_text)

    # ---------- files ----------
    def add_images(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Choose images", "", IMAGE_FILTER)
        self.load_image_files(files)

    def load_image_files(self, files: list[str]) -> None:
        added, failed = None, []
        for filename in files:
            path = Path(filename)
            image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)  # unicode paths
            if image is None or image.ndim not in (2, 3):
                failed.append(path.name)
                continue
            if image.dtype != np.uint8:
                image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            if image.ndim == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif image.ndim == 3 and image.shape[2] == 2:
                image = image[:, :, 0]
            record = ImageRecord(path, image, image.copy())
            item = QListWidgetItem(f"{path.name}  ({image.shape[1]}×{image.shape[0]})")
            item.setData(Qt.ItemDataRole.UserRole, record)
            self.media_list.addItem(item)
            added = added or item
        if added is not None and self.current() is None:
            self.media_list.setCurrentItem(added)
        if failed:
            QMessageBox.warning(self, "Some files were skipped", "Could not read:\n" + "\n".join(failed))

    def remove_selected(self) -> None:
        row = self.media_list.currentRow()
        if row >= 0:
            self.media_list.takeItem(row)
            self.show_current()

    def reset_current(self) -> None:
        record = self.current()
        if record:
            record.processed, record.spectrum = record.original.copy(), None
            self.show_record(record)

    def save_current(self) -> None:
        record = self.current()
        if not record:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Save processed image", f"{record.path.stem}_processed.png",
                                                  "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif)")
        if filename and not self.write_image(Path(filename), record.processed):
            QMessageBox.critical(self, "Save failed", "OpenCV could not write the selected file.")

    @staticmethod
    def write_image(path: Path, image: np.ndarray) -> bool:
        ok, encoded = cv2.imencode(path.suffix.lower() or ".png", image)
        if not ok:
            return False
        try:
            encoded.tofile(str(path))
            return True
        except OSError:
            return False

    def batch_export(self, folder: Optional[str] = None) -> None:
        count = self.media_list.count()
        if not count:
            return
        folder = folder or QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not folder:
            return
        destination = Path(folder)
        progress = QProgressDialog("Processing images…", "Cancel", 0, count, self)
        progress.setWindowTitle("Batch processing"); progress.setWindowModality(Qt.WindowModality.WindowModal)
        done = 0
        for row in range(count):
            if progress.wasCanceled():
                break
            record = self.media_list.item(row).data(Qt.ItemDataRole.UserRole)
            result, _ = self.render(record.original)
            target, n = destination / f"{record.path.stem}_processed.png", 2
            while target.exists():              # never overwrite: names stay unique
                target = destination / f"{record.path.stem}_processed_{n}.png"; n += 1
            done += int(self.write_image(target, result))
            progress.setValue(row + 1)
            QApplication.processEvents()
        self.status.setText(f"Batch export complete: {done} of {count} image(s) saved to {destination}")

    def leave(self) -> None:
        pass

    def shutdown(self) -> None:
        pass


# ============================================================================
# 6. SPEECH MODULE
# ============================================================================
SPEECH_EFFECTS = ["None", "Low-pass", "High-pass", "Band-pass", "Echo", "Noise reduction", "Remove mains hum"]


class SpeechModule(QWidget):
    def __init__(self):
        super().__init__()
        self.original = self.source = self.processed = None
        self.rate = 0
        self.temp = tempfile.TemporaryDirectory(prefix="dsp_speech_")
        self.play_count = 0
        self.player = QMediaPlayer(self)
        self.output = QAudioOutput(self)
        self.player.setAudioOutput(self.output)
        self._build_ui()
        self._update_controls()

    # ---------- interface ----------
    def _build_ui(self) -> None:
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        panel = QWidget(); panel.setFixedWidth(310)
        side = QVBoxLayout(panel)
        side.addWidget(heading("FILE"))
        self._button(side, "Load WAV…", self.open_file, primary=True, shortcut="Ctrl+O")
        self.info = QLabel("No file loaded"); self.info.setObjectName("card"); self.info.setWordWrap(True)
        side.addWidget(self.info)
        side.addWidget(heading("SETTINGS"))
        self.form = QFormLayout(); side.addLayout(self.form)
        self.noise = QComboBox()
        self.noise.addItems(["No added noise", "Light noise (20 dB SNR)", "Medium noise (10 dB SNR)",
                             "Heavy noise (5 dB SNR)", "Add 50 Hz hum"])
        self.form.addRow("Test noise", self.noise)
        noise_note = QLabel("SNR note: lower dB means more noise. 5 dB is intentionally noisier than 20 dB.")
        noise_note.setObjectName("note")
        noise_note.setWordWrap(True)
        self.form.addRow(noise_note)
        self.effect = QComboBox(); self.effect.addItems(SPEECH_EFFECTS)
        self.form.addRow("Effect", self.effect)
        self.low = self._spin("Cutoff (Hz)", 10, 20000, 1000, 100)
        self.high = self._spin("High cutoff (Hz)", 10, 20000, 3400, 100)
        self.order = self._spin("Filter order", 1, 10, 5, 1, 0)
        self.delay = self._spin("Echo delay (ms)", 10, 2000, 250, 10, 0)
        self.decay = self._spin("Echo decay", 0, 0.95, 0.5, 0.05)
        self.repeats = self._spin("Echo repeats", 1, 8, 2, 1, 0)
        self.strength = self._spin("Reduction strength", 0.5, 5, 1.5, 0.1)
        self.noise_time = self._spin("Noise-only start (s)", 0.05, 5, 0.5, 0.1)
        self.mains = self._spin("Mains frequency (Hz)", 50, 60, 50, 10, 0)
        self.volume = self._spin("Volume boost (×)", 0.1, 5.0, 1.0, 0.1)
        self._button(side, "Apply", self.apply, primary=True)
        side.addWidget(heading("LISTEN AND SAVE"))
        self._button(side, "Play original", lambda: self.play(self.original))
        self._button(side, "Play input (with test noise)", lambda: self.play(self.source))
        self._button(side, "Play processed", lambda: self.play(self.processed))
        self._button(side, "Stop", self.player.stop)
        self._button(side, "Save processed…", self.save_file)
        side.addStretch()
        layout.addWidget(panel)

        right = QVBoxLayout()
        self.tabs = QTabWidget()
        self.plots = []
        for name in ("Waveform", "FFT spectrum", "Spectrogram"):
            page = QWidget(); box = QVBoxLayout(page)
            figure = Figure(layout="constrained"); canvas = FigureCanvasQTAgg(figure)
            canvas.setMinimumSize(300, 250)
            box.addWidget(NavigationToolbar2QT(canvas, self)); box.addWidget(canvas, 1)
            self.tabs.addTab(page, name); self.plots.append((figure, canvas))
        right.addWidget(self.tabs, 1)
        self.status = QLabel("Load a WAV file to begin."); self.status.setObjectName("note")
        right.addWidget(self.status)
        layout.addLayout(right, 1)

        self._guard = WheelGuard(self)
        guard_controls(panel, self._guard)
        self.effect.currentIndexChanged.connect(self._update_controls)
        self.effect.currentIndexChanged.connect(self.apply)
        self.noise.currentIndexChanged.connect(self.apply)

    def _button(self, layout, text, slot, primary=False, shortcut=None) -> QPushButton:
        button = QPushButton(text)
        if primary:
            button.setObjectName("primary")
        if shortcut:
            button.setShortcut(QKeySequence(shortcut))
        button.clicked.connect(lambda _checked=False: slot())
        layout.addWidget(button)
        return button

    def _spin(self, label, low, high, value, step, decimals=2) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setDecimals(decimals); box.setRange(low, high); box.setValue(value); box.setSingleStep(step)
        box.setKeyboardTracking(False)          # wait until typing is finished
        box.valueChanged.connect(self.apply)
        self.form.addRow(label, box)
        return box

    def _update_controls(self, *_) -> None:
        name = self.effect.currentText()
        visible = {
            self.low: name in ("Low-pass", "High-pass", "Band-pass"), self.high: name == "Band-pass",
            self.order: name in ("Low-pass", "High-pass", "Band-pass"),
            self.delay: name == "Echo", self.decay: name == "Echo", self.repeats: name == "Echo",
            self.strength: name == "Noise reduction", self.noise_time: name == "Noise reduction",
            self.mains: name == "Remove mains hum",
        }
        for widget, show in visible.items():
            self.form.setRowVisible(widget, show)

    # ---------- actions ----------
    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open WAV", "", "WAV audio (*.wav)")
        if path:
            self.load(path)

    def load(self, path) -> None:
        try:
            self.original, self.rate = load_wav(path)
        except Exception as error:
            QMessageBox.warning(self, "Could not load file", str(error))
            return
        self.info.setText(f"{Path(path).name}\n{self.rate:,} Hz, {len(self.original) / self.rate:.2f} s, mono")
        self.apply()

    def apply(self, *_) -> None:
        """Always start again from the original recording."""
        if self.original is None:
            return
        self.player.stop()
        try:
            x = self.original
            if self.noise.currentText() == "Add 50 Hz hum":
                x = add_hum(x, self.rate)
            elif self.noise.currentIndex():
                x = add_white_noise(x, (20, 10, 5)[self.noise.currentIndex() - 1])
            self.source = limit_peak(x)
            name, r, x = self.effect.currentText(), self.rate, self.source
            if name in ("Low-pass", "High-pass", "Band-pass"):
                x = butter_filter(x, r, name.replace("-", "").lower(), self.low.value(), self.high.value(),
                                  int(self.order.value()))
            elif name == "Echo":
                x = echo_effect(x, r, self.delay.value(), self.decay.value(), int(self.repeats.value()))
            elif name == "Noise reduction":
                x = spectral_subtraction(x, r, self.strength.value(), self.noise_time.value())
            elif name == "Remove mains hum":
                x = remove_hum(x, r, self.mains.value())
            self.processed = apply_volume(x, self.volume.value())
            self.draw()
            self.status.setText(f"Applied: {name} | volume: {self.volume.value():.1f}×")
        except Exception as error:
            self.processed = None
            for figure, canvas in self.plots:
                figure.clear(); canvas.draw_idle()
            self.status.setText(f"Error: {error}")

    def draw(self) -> None:
        """Input above, processed below, one tab per kind of plot."""
        signals = (("Input", self.source, "#60a5fa"), ("Processed", self.processed, ACCENT))
        # Keep the user's zoom/pan placement when a setting triggers a redraw.
        previous_views = []
        for figure, _ in self.plots:
            previous_views.append([
                (axis.get_xlim(), axis.get_ylim())
                for axis in figure.axes[:2]
            ])
        grids = []
        for figure, _ in self.plots:
            figure.clear()
            grids.append(figure.subplots(2, 1, sharex=True, sharey=True))
        mesh = None
        for row, (title, x, color) in enumerate(signals):
            wave, fft, spec = (grid[row] for grid in grids)
            wave.plot(np.arange(len(x)) / self.rate, x, linewidth=0.6, color=color)
            wave.set(title=f"{title} waveform", ylabel="Amplitude")
            f, db = fft_spectrum(x, self.rate)
            fft.plot(f, db, linewidth=0.6, color=color)
            fft.set(title=f"{title} FFT spectrum", ylabel="dB", ylim=(-120, 0))
            f, t, db = stft_spectrogram(x, self.rate)
            mesh = spec.pcolormesh(t, f, db, shading="auto", cmap="magma", vmin=-120, vmax=-30)
            spec.set(title=f"{title} spectrogram", ylabel="Frequency (Hz)")
            spec.grid(False)
        for grid, label in zip(grids, ("Time (s)", "Frequency (Hz)", "Time (s)")):
            grid[1].set_xlabel(label)
        self.plots[2][0].colorbar(mesh, ax=grids[2], label="dB/Hz")
        for grid, views in zip(grids, previous_views):
            for axis, view in zip(grid, views):
                axis.set_xlim(*view[0])
                axis.set_ylim(*view[1])

        # The waveform should always show the complete processed signal with
        # enough vertical margin to make peaks easy to inspect.
        if self.processed is not None and self.processed.size:
            processed = np.asarray(self.processed, dtype=float)
            low, high = float(np.min(processed)), float(np.max(processed))
            span = max(high - low, 0.02)
            margin = span * 0.08
            waveform_xlim = (0.0, len(processed) / self.rate)
            waveform_ylim = (low - margin, high + margin)
            for axis in grids[0]:
                axis.set_xlim(*waveform_xlim)
                axis.set_ylim(*waveform_ylim)
        for _, canvas in self.plots:
            canvas.draw_idle()

    def play(self, samples) -> None:
        if samples is None:
            return
        self.player.stop()
        self.play_count += 1                    # a new file name avoids Windows file locks
        path = Path(self.temp.name) / f"play_{self.play_count}.wav"
        save_wav(path, samples, self.rate)
        self.player.setSource(QUrl.fromLocalFile(str(path)))
        self.player.play()

    def save_file(self) -> None:
        if self.processed is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save WAV", "processed.wav", "WAV audio (*.wav)")
        if path:
            try:
                save_wav(path, self.processed, self.rate)
            except OSError as error:
                QMessageBox.warning(self, "Save failed", str(error))

    def leave(self) -> None:
        self.player.stop()

    def shutdown(self) -> None:
        self.player.stop()
        self.player.setSource(QUrl())
        try:
            self.temp.cleanup()
        except OSError:
            pass


# ============================================================================
# 7. START SCREEN, NAVIGATION, MAIN
# ============================================================================
CARDS = {
    "image": ("Image Processing",
              "Enhance, filter and analyse pictures. See the original and the result side by side.",
              ("Contrast", "Filters", "Edges", "FFT", "Noise")),
    "speech": ("Speech Processing",
               "Load a WAV file, see it as waveform, spectrum and spectrogram, then filter it and listen.",
               ("Waveform", "Spectrogram", "Filters", "Echo", "Denoise")),
}
MODULES = {
    "image": ("Image Processing", ImageModule, "speech", "Switch to Speech"),
    "speech": ("Speech Processing", SpeechModule, "image", "Switch to Image"),
}


class Icon(QWidget):
    """Painted glyph: a picture frame or a waveform."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind, self.active = kind, False
        self.setFixedSize(96, 96)

    def set_active(self, active: bool) -> None:
        self.active = active
        self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen); p.setBrush(QColor(FIELD))
        p.drawRoundedRect(QRectF(0, 0, 96, 96), 22, 22)
        pen = QPen(QColor(ACCENT if self.active else MUTED), 4)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap); pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen); p.setBrush(Qt.BrushStyle.NoBrush)
        if self.kind == "image":
            p.drawRoundedRect(QRectF(22, 26, 52, 44), 6, 6)
            p.drawEllipse(QRectF(53, 33, 9, 9))
            path = QPainterPath(QPointF(27, 64))
            for x, y in ((40, 50), (50, 60), (58, 52), (69, 64)):
                path.lineTo(x, y)
            p.drawPath(path)
        else:
            for i, h in enumerate((10, 24, 38, 20, 44, 28, 14)):
                x = 24 + i * 8
                p.drawLine(QPointF(x, 48 - h / 2), QPointF(x, 48 + h / 2))


class Card(QFrame):
    """A big choice. The active one glows and shows Continue."""

    hovered = pyqtSignal()
    chosen = pyqtSignal()

    def __init__(self, kind: str):
        super().__init__()
        title, text, chips = CARDS[kind]
        self.setObjectName("choice")
        self.setProperty("active", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(190)
        self.icon = Icon(kind)
        head = QLabel(title); head.setObjectName("choiceTitle")
        body = QLabel(text); body.setObjectName("choiceText"); body.setWordWrap(True)
        chip_row = QHBoxLayout(); chip_row.setSpacing(6)
        for name in chips:
            chip = QLabel(name); chip.setObjectName("chip")
            chip.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            chip_row.addWidget(chip)
        chip_row.addStretch()
        column = QVBoxLayout(); column.setSpacing(6)
        column.addStretch(); column.addWidget(head); column.addWidget(body)
        column.addLayout(chip_row); column.addStretch()
        self.go = QPushButton("Continue  →"); self.go.setObjectName("go")
        self.go.setCursor(Qt.CursorShape.PointingHandCursor)
        self.go.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        policy = self.go.sizePolicy(); policy.setRetainSizeWhenHidden(True); self.go.setSizePolicy(policy)
        self.go.clicked.connect(self.chosen)
        row = QHBoxLayout(self)
        row.setContentsMargins(26, 18, 26, 18); row.setSpacing(24)
        row.addWidget(self.icon); row.addLayout(column, 1); row.addWidget(self.go)
        self.glow = QGraphicsDropShadowEffect(self)
        self.glow.setOffset(0, 0); self.glow.setColor(QColor(210, 173, 92, 230))
        self.setGraphicsEffect(self.glow)
        self.set_active(False)

    def set_active(self, active: bool) -> None:
        self.setProperty("active", active)
        self.style().unpolish(self); self.style().polish(self)
        for child in self.findChildren(QLabel):
            child.style().unpolish(child); child.style().polish(child)
        self.icon.set_active(active)
        self.go.setVisible(active)
        self.glow.setEnabled(active)
        # Keep the active-card highlight steady; a pulsing glow can be
        # distracting and uncomfortable to watch.
        self.glow.setBlurRadius(24.0 if active else 0.0)

    def enterEvent(self, event) -> None:
        self.hovered.emit()
        super().enterEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.chosen.emit()
        super().mouseReleaseEvent(event)


class Landing(QWidget):
    """Start screen: two cards, one below the other."""

    choose = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.order, self.index = ["image", "speech"], 0
        self.cards = {kind: Card(kind) for kind in self.order}
        for kind, card in self.cards.items():
            card.hovered.connect(lambda k=kind: self.select(k))
            card.chosen.connect(lambda k=kind: self.choose.emit(k))
        hero = QLabel("DSP Workbench"); hero.setObjectName("hero"); hero.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sub = QLabel("Digital Signal Processing: choose a module to start")
        sub.setObjectName("sub"); sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hint = QLabel("↑ ↓ choose     Enter continue     Esc come back here")
        hint.setObjectName("hint"); hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        panel = QWidget(); panel.setMaximumWidth(920)
        layout = QVBoxLayout(panel); layout.setSpacing(22); layout.setContentsMargins(40, 0, 40, 0)
        layout.addStretch(1); layout.addWidget(hero); layout.addWidget(sub); layout.addSpacing(14)
        for kind in self.order:
            layout.addWidget(self.cards[kind])
        layout.addSpacing(8); layout.addWidget(hint); layout.addStretch(1)
        outer = QHBoxLayout(self)
        outer.addStretch(1); outer.addWidget(panel, 100); outer.addStretch(1)
        self.select("image")

    def select(self, kind: str) -> None:
        self.index = self.order.index(kind)
        for k, card in self.cards.items():
            card.set_active(k == kind)

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Down, Qt.Key.Key_Right, Qt.Key.Key_Tab):
            self.select(self.order[(self.index + 1) % 2])
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Left, Qt.Key.Key_Backtab):
            self.select(self.order[(self.index - 1) % 2])
        elif key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.choose.emit(self.order[self.index])
        elif key == Qt.Key.Key_1:
            self.choose.emit("image")
        elif key == Qt.Key.Key_2:
            self.choose.emit("speech")
        else:
            super().keyPressEvent(event)


class ModulePage(QWidget):
    """A module under a slim bar with Home and a quick switch."""

    def __init__(self, kind: str, window: "Workbench"):
        super().__init__()
        title, factory, other, switch_text = MODULES[kind]
        self.module = factory()
        bar = QWidget(); bar.setObjectName("topbar")
        row = QHBoxLayout(bar); row.setContentsMargins(14, 8, 14, 8)
        home = QPushButton("←  Home"); home.setToolTip("Back to the start screen (Esc)")
        home.clicked.connect(window.show_home)
        label = QLabel(title); label.setObjectName("moduleTitle")
        switch = QPushButton(switch_text + "  →")
        switch.clicked.connect(lambda: window.open_module(other))
        row.addWidget(home); row.addSpacing(10); row.addWidget(label); row.addStretch(); row.addWidget(switch)
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0); layout.setSpacing(0)
        layout.addWidget(bar); layout.addWidget(self.module, 1)


class Workbench(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DSP Workbench")
        self.resize(1400, 900)
        self.stack = QStackedWidget(); self.setCentralWidget(self.stack)
        self.landing = Landing(); self.stack.addWidget(self.landing)
        self.landing.choose.connect(self.open_module)
        self.pages: dict[str, ModulePage] = {}
        for sequence in ("Esc", "Alt+Left"):
            QShortcut(QKeySequence(sequence), self, activated=self.show_home)
        self.landing.setFocus()

    def _leave_current(self) -> None:
        page = self.stack.currentWidget()
        if isinstance(page, ModulePage):
            page.module.leave()                 # e.g. stop audio playback

    def open_module(self, kind: str) -> None:
        self._leave_current()
        if kind not in self.pages:              # built on first use, so the start screen opens fast
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            try:
                self.pages[kind] = ModulePage(kind, self)
                self.stack.addWidget(self.pages[kind])
            finally:
                QApplication.restoreOverrideCursor()
        self.stack.setCurrentWidget(self.pages[kind])
        self.setWindowTitle(f"DSP Workbench: {MODULES[kind][0]}")

    def show_home(self) -> None:
        self._leave_current()
        self.stack.setCurrentWidget(self.landing)
        self.setWindowTitle("DSP Workbench")
        self.landing.setFocus()

    def closeEvent(self, event) -> None:
        for page in self.pages.values():
            page.module.shutdown()
        event.accept()


def main() -> int:
    QLocale.setDefault(QLocale.c())             # Western digits on any Windows language
    app = QApplication(sys.argv)
    apply_theme(app)
    window = Workbench()
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
