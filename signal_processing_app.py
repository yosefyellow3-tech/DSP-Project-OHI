"""Interactive multi-image enhancement and noise-removal workstation.

Run with::

    python image_processing_app.py

The application intentionally keeps the processing pipeline explicit and
reproducible: every control change reprocesses the active image from its
original pixels, preventing cumulative rounding/filtering artifacts.
"""
from __future__ import annotations

import math
import sys
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from scipy import signal
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QSignalBlocker, QSize, QUrl
from PyQt6.QtGui import QAction, QColor, QImage, QPixmap
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressDialog, QPushButton, QScrollArea,
    QSlider, QSpinBox, QSplitter, QStackedWidget, QTabWidget, QVBoxLayout, QWidget, QSizePolicy,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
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
    image = clamp8(image)
    if image.ndim == 2:
        qimage = QImage(image.data, image.shape[1], image.shape[0], image.strides[0], QImage.Format.Format_Grayscale8)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        qimage = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
    return qimage.copy()


def histogram(image: np.ndarray) -> np.ndarray:
    return cv2.calcHist([to_gray(image)], [0], None, [256], [0, 256]).ravel()


def contrast_stretch(image: np.ndarray, a: int, b: int, ya: int, yb: int, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """Apply the lecture-note three-branch contrast transformation.

    For an 8-bit image this is exactly::

        alpha * r                         0 <= r < a
        beta * (r - a) + Ya               a <= r < b
        gamma * (r - b) + Yb              b <= r <= 255

    The branches intentionally use the supplied slopes directly; they are
    not re-normalized or forced to meet continuously. The UI permits values
    up to 1000 for convenient manual entry, while 8-bit intensity parameters
    are clipped to the valid 0..255 range before evaluation.
    """
    x = image.astype(np.float32)
    a8 = float(np.clip(a, 0, 255))
    b8 = float(np.clip(b, 0, 255))
    ya8 = float(np.clip(ya, 0, 255))
    yb8 = float(np.clip(yb, 0, 255))
    if a8 > b8:
        a8, b8, ya8, yb8 = b8, a8, yb8, ya8
    first = float(alpha) * x
    second = float(beta) * (x - a8) + ya8
    third = float(gamma) * (x - b8) + yb8
    result = np.where(x < a8, first, np.where(x < b8, second, third))
    return clamp8(result)


def intensity_clip(image: np.ndarray, low: int, high: int) -> np.ndarray:
    """Apply hard intensity clipping from the lecture-note transformation.

    Values below the lower cutoff become black (0), values above the upper
    cutoff become white (255), and values in the selected interval remain
    unchanged. This produces the high-contrast result shown in the reference
    example rather than merely saturating values to the cutoff levels.
    """
    low_value, high_value = sorted((int(low), int(high)))
    source = image.astype(np.uint8)
    return np.where(source < low_value, 0, np.where(source > high_value, 255, source)).astype(np.uint8)


def arithmetic_mean(image: np.ndarray, k: int) -> np.ndarray:
    return cv2.blur(image, (k, k))


def geometric_mean(image: np.ndarray, k: int) -> np.ndarray:
    x = np.maximum(normalized_float(image), 1e-6)
    log_mean = cv2.blur(np.log(x), (k, k))
    return clamp8(np.exp(log_mean) * 255)


def harmonic_mean(image: np.ndarray, k: int) -> np.ndarray:
    x = np.maximum(normalized_float(image), 1e-6)
    denominator = cv2.blur(1.0 / x, (k, k))
    return clamp8((1.0 / np.maximum(denominator, 1e-6)) * 255)


def contraharmonic_mean(image: np.ndarray, k: int, q: float) -> np.ndarray:
    x = normalized_float(image)
    numerator = cv2.blur(np.power(x, q + 1), (k, k))
    denominator = cv2.blur(np.power(np.maximum(x, 1e-6), q), (k, k))
    return clamp8(np.divide(numerator, np.maximum(denominator, 1e-6)) * 255)


def midpoint_filter(image: np.ndarray, k: int) -> np.ndarray:
    return ((cv2.erode(image, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REFLECT) // 2) +
            (cv2.dilate(image, np.ones((k, k), np.uint8), borderType=cv2.BORDER_REFLECT) // 2))


def alpha_trimmed(image: np.ndarray, k: int, d: int) -> np.ndarray:
    """Vectorized alpha-trimmed mean; d is forced to an even, valid value."""
    pad = k // 2
    padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(0, 1))
    # shape is H,W,C,k,k (or H,W,k,k for grayscale)
    if image.ndim == 3:
        ordered = np.sort(windows.reshape(image.shape[0], image.shape[1], image.shape[2], -1), axis=-1)
        count = ordered.shape[-1]
        trim = min(max(0, d // 2), (count - 1) // 2)
        return clamp8(np.mean(ordered[..., trim:count - trim], axis=-1))
    ordered = np.sort(windows.reshape(image.shape[0], image.shape[1], -1), axis=-1)
    count = ordered.shape[-1]
    trim = min(max(0, d // 2), (count - 1) // 2)
    return clamp8(np.mean(ordered[..., trim:count - trim], axis=-1))


def spatial_filter(image: np.ndarray, name: str, k: int, q: float, passes: int, trim: int) -> np.ndarray:
    if name == "Arithmetic Mean": return arithmetic_mean(image, k)
    if name == "Gaussian Blur": return cv2.GaussianBlur(image, (k, k), 0)
    if name == "Geometric Mean": return geometric_mean(image, k)
    if name == "Harmonic Mean": return harmonic_mean(image, k)
    if name == "Contraharmonic Mean": return contraharmonic_mean(image, k, q)
    if name == "Median":
        result = image
        for _ in range(max(1, passes)): result = cv2.medianBlur(result, k)
        return result
    if name == "Max (pepper removal)": return cv2.dilate(image, np.ones((k, k), np.uint8))
    if name == "Min (salt removal)": return cv2.erode(image, np.ones((k, k), np.uint8))
    if name == "Midpoint": return midpoint_filter(image, k)
    if name == "Alpha-Trimmed Mean": return alpha_trimmed(image, k, trim)
    return image


def fft_filter(image: np.ndarray, kind: str, cutoff: float, order: int, bandwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply a centered 2-D FFT mask to each channel and return image and spectrum."""
    gray = to_gray(image).astype(np.float32)
    h, w = gray.shape
    y, x = np.ogrid[:h, :w]
    distance = np.sqrt((x - w // 2) ** 2 + (y - h // 2) ** 2)
    d0 = max(1.0, cutoff)
    if kind == "Ideal Low-Pass": mask = (distance <= d0).astype(np.float32)
    elif kind == "Butterworth Low-Pass": mask = 1 / (1 + (distance / d0) ** (2 * order))
    elif kind == "Gaussian Low-Pass": mask = np.exp(-(distance ** 2) / (2 * d0 ** 2))
    elif kind == "Ideal High-Pass": mask = (distance > d0).astype(np.float32)
    elif kind == "Butterworth High-Pass": mask = 1 / (1 + (d0 / np.maximum(distance, 1e-6)) ** (2 * order))
    elif kind == "Gaussian High-Pass": mask = 1 - np.exp(-(distance ** 2) / (2 * d0 ** 2))
    elif kind == "Frequency Laplacian": mask = -4 * math.pi ** 2 * distance ** 2
    else:  # Butterworth band-reject
        half = max(0.5, bandwidth / 2)
        mask = 1 / (1 + ((distance * max(half, 1e-6)) / np.maximum(distance ** 2 - d0 ** 2, 1e-6)) ** (2 * order))
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    filtered = np.real(np.fft.ifft2(np.fft.ifftshift(spectrum * mask)))
    result = cv2.normalize(filtered, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    magnitude = np.log1p(np.abs(spectrum))
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return restore_channels(result, image), magnitude


def add_noise(image: np.ndarray, noise: str, amount: float, frequency: float) -> np.ndarray:
    rng = np.random.default_rng()
    x = image.astype(np.float32)
    if noise == "Gaussian":
        x += rng.normal(0, amount * 40, x.shape)
    elif noise == "Uniform":
        x += rng.uniform(-amount * 60, amount * 60, x.shape)
    elif noise == "Exponential":
        x += (rng.exponential(amount * 25, x.shape) - amount * 25)
    elif noise in ("Salt", "Pepper", "Salt & Pepper"):
        mask = rng.random(x.shape[:2]) < amount / 10
        salt = np.ones(mask.shape, dtype=bool) if noise == "Salt" else np.zeros(mask.shape, dtype=bool) if noise == "Pepper" else rng.random(x.shape[:2]) < 0.5
        x[mask & salt] = 255
        x[mask & ~salt] = 0
    elif noise == "Sinusoidal Periodic":
        h, w = x.shape[:2]
        xx = np.arange(w, dtype=np.float32)[None, :]
        pattern = amount * 35 * np.sin(2 * np.pi * frequency * xx / max(w, 1))
        x += pattern if x.ndim == 2 else pattern[..., None]
    return clamp8(x)


def edge_filter(image: np.ndarray, method: str, threshold: int) -> np.ndarray:
    """Return a grayscale Sobel or Canny edge image."""
    gray = to_gray(image)
    if method == "Sobel":
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.normalize(cv2.magnitude(gx, gy), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.Canny(gray, threshold, min(255, threshold * 2))


def transform_image(image: np.ndarray, rotation: float, scale: float) -> np.ndarray:
    """Rotate around the image center and resize while preserving output bounds."""
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), rotation, max(0.05, scale))
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REFLECT)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM WAV as a float32 mono signal in [-1, 1]."""
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, frames = wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()
        if width != 2:
            raise ValueError("Only 16-bit PCM WAV files are supported.")
        raw = wav.readframes(frames)
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data, rate


def write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    samples16 = np.clip(samples, -1, 1)
    samples16 = (samples16 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(rate); wav.writeframes(samples16.tobytes())


def process_speech(samples: np.ndarray, rate: int, mode: str, cutoff: float, echo_delay: float, echo_decay: float) -> np.ndarray:
    """Apply a selected low/high-pass filter, echo, or simple Wiener denoising."""
    result = samples.astype(np.float32).copy()
    nyquist = rate / 2.0
    if mode in ("Low-pass", "High-pass"):
        frequency = float(np.clip(cutoff, 20, max(21, nyquist - 1)))
        sos = signal.butter(5, frequency / nyquist, btype="lowpass" if mode == "Low-pass" else "highpass", output="sos")
        result = signal.sosfiltfilt(sos, result).astype(np.float32) if len(result) > 32 else signal.sosfilt(sos, result).astype(np.float32)
    elif mode == "Echo":
        delay = max(1, int(rate * echo_delay / 1000.0))
        output = np.zeros(len(result) + delay, dtype=np.float32); output[:len(result)] += result; output[delay:] += result * echo_decay; result = output
    elif mode == "Noise reduction":
        # First remove the deliberately added mains hum and its second
        # harmonic. Then estimate a per-frequency noise floor from the quietest
        # frames and apply an aggressive soft spectral gate.
        for hum_frequency in (60.0, 120.0):
            if hum_frequency < nyquist - 1 and len(result) > 32:
                b_notch, a_notch = signal.iirnotch(hum_frequency / nyquist, 30.0)
                result = signal.filtfilt(b_notch, a_notch, result).astype(np.float32)
        nperseg = min(1024, max(2, len(result)))
        nperseg = min(len(result), 2 ** int(np.floor(np.log2(nperseg))))
        nperseg = max(2, nperseg)
        noverlap = min(nperseg - 1, nperseg // 2)
        frequencies, times, spectrum = signal.stft(result, fs=rate, nperseg=nperseg, noverlap=noverlap, boundary="zeros")
        magnitudes = np.abs(spectrum)
        frame_energy = np.mean(magnitudes ** 2, axis=0)
        quiet_count = max(1, int(np.ceil(magnitudes.shape[1] * 0.20)))
        quiet_frames = np.argsort(frame_energy)[:quiet_count]
        noise_floor = np.median(magnitudes[:, quiet_frames], axis=1, keepdims=True)
        threshold = noise_floor * 2.8 + 1e-6
        mask = np.clip((magnitudes - threshold) / np.maximum(magnitudes, 1e-7), 0, 1) ** 1.35
        mask = np.maximum(mask, 0.025)
        _, result = signal.istft(spectrum * mask, fs=rate, nperseg=nperseg, noverlap=noverlap, input_onesided=True)
        result = result[:len(samples)].astype(np.float32)
    peak = float(np.max(np.abs(result))) if result.size else 0.0
    return result / peak * 0.98 if peak > 1 else result


class SpeechPlot(FigureCanvasQTAgg):
    def __init__(self):
        self.figure = Figure(figsize=(7, 5), tight_layout=True)
        super().__init__(self.figure)
        self.axes = self.figure.subplots(3, 1)

    def update_plots(self, samples: np.ndarray, rate: int) -> None:
        for axis in self.axes: axis.clear()
        if samples.size:
            time_axis = np.arange(len(samples)) / rate
            self.axes[0].plot(time_axis, samples, linewidth=0.6, color="#2563eb"); self.axes[0].set_title("Time-domain waveform"); self.axes[0].set_xlabel("Time (s)")
            frequencies = np.fft.rfftfreq(len(samples), 1 / rate); spectrum = np.abs(np.fft.rfft(samples)); self.axes[1].plot(frequencies, spectrum, linewidth=0.6, color="#9333ea"); self.axes[1].set_title("Frequency spectrum (FFT)"); self.axes[1].set_xlabel("Frequency (Hz)")
            frequencies, times, values = signal.spectrogram(samples, rate, nperseg=min(1024, max(64, len(samples) // 8)))
            self.axes[2].pcolormesh(times, frequencies, 10 * np.log10(values + 1e-10), shading="auto", cmap="magma"); self.axes[2].set_title("Spectrogram"); self.axes[2].set_ylabel("Hz"); self.axes[2].set_xlabel("Time (s)")
        self.draw_idle()


@dataclass
class ImageRecord:
    path: Path
    original: np.ndarray
    processed: np.ndarray
    spectrum: Optional[np.ndarray] = None


@dataclass
class SpeechRecord:
    path: Path
    rate: int
    original: np.ndarray
    processed: np.ndarray
    processed_path: Optional[Path] = None
    temporary_paths: list[Path] = field(default_factory=list)


class ImageViewer(QLabel):
    def __init__(self, title: str):
        super().__init__()
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(260, 240)
        self.setStyleSheet("background:#111827; border:1px solid #374151; color:#9ca3af;")
        self.setText(title)
        self._pixmap: Optional[QPixmap] = None

    def set_image(self, image: Optional[np.ndarray], empty: str) -> None:
        if image is None:
            self._pixmap = None; self.setText(empty); return
        self._pixmap = QPixmap.fromImage(rgb_qimage(image)); self._refresh()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event); self._refresh()

    def _refresh(self) -> None:
        if self._pixmap:
            self.setPixmap(self._pixmap.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.records: list[ImageRecord] = []
        self.active_index = -1
        self.speech: Optional[SpeechRecord] = None
        self.speech_player = QMediaPlayer(self)
        self.speech_audio_output = QAudioOutput(self)
        self.speech_player.setAudioOutput(self.speech_audio_output)
        self.setWindowTitle("DSP Image Enhancement Workbench")
        self.resize(1500, 950)
        self._build_ui()
        self._connect_signals()

    def _build_ui(self):
        root = QWidget(); self.setCentralWidget(root)
        main = QHBoxLayout(root); main.setContentsMargins(8, 8, 8, 8)
        splitter = QSplitter(Qt.Orientation.Horizontal); main.addWidget(splitter)

        left = QWidget(); left_layout = QVBoxLayout(left)
        self.add_button = QPushButton("Import Image or Speech…"); self.remove_button = QPushButton("Remove Selected")
        left_layout.addWidget(self.add_button); left_layout.addWidget(self.remove_button)
        left_layout.addWidget(QLabel("Imported media"))
        self.media_list = QListWidget(); self.media_list.setToolTip("Images and WAV speech files imported into the project"); left_layout.addWidget(self.media_list, 1)
        self.batch_button = QPushButton("Process & Export All…"); self.batch_button.setToolTip("Run the current settings for every loaded image and save to a folder")
        self.save_button = QPushButton("Save Current…"); self.reset_button = QPushButton("Reset Current")
        left_layout.addWidget(self.batch_button); left_layout.addWidget(self.save_button); left_layout.addWidget(self.reset_button)
        splitter.addWidget(left)

        center = QWidget(); c_layout = QVBoxLayout(center)
        self.center_stack = QStackedWidget(); c_layout.addWidget(self.center_stack, 1)
        image_center = QWidget(); image_layout = QVBoxLayout(image_center)
        viewers = QSplitter(Qt.Orientation.Horizontal)
        self.original_view = ImageViewer("Original image"); self.processed_view = ImageViewer("Processed image")
        viewers.addWidget(self.original_view); viewers.addWidget(self.processed_view); image_layout.addWidget(viewers, 3)
        self.hist_view = ImageViewer("FFT magnitude spectrum")
        image_layout.addWidget(self.hist_view, 1)
        self.status = QLabel("Import an image or WAV speech file to begin."); self.status.setWordWrap(True); image_layout.addWidget(self.status)
        self.center_stack.addWidget(image_center)
        speech_center = QWidget(); speech_center_layout = QVBoxLayout(speech_center)
        self.speech_plot = SpeechPlot(); speech_center_layout.addWidget(self.speech_plot, 1)
        self.speech_center_status = QLabel("Import a WAV speech file to display its waveform, FFT, and spectrogram."); self.speech_center_status.setWordWrap(True); speech_center_layout.addWidget(self.speech_center_status)
        self.center_stack.addWidget(speech_center)
        splitter.addWidget(center)

        right_scroll = QScrollArea(); right_scroll.setWidgetResizable(True)
        controls = QWidget(); controls_layout = QVBoxLayout(controls)
        self.reset_values_button = QPushButton("Reset All Values to Defaults")
        self.reset_values_button.setToolTip("Restore every checkbox, dropdown, slider, and numeric field to its default value")
        controls_layout.addWidget(self.reset_values_button)
        self.tabs = QTabWidget(); controls_layout.addWidget(self.tabs)
        self._build_intensity_tab(); self._build_spatial_tab(); self._build_edge_tab(); self._build_transform_tab(); self._build_sharp_tab(); self._build_frequency_tab(); self._build_noise_tab(); self._build_speech_tab()
        right_scroll.setWidget(controls); splitter.addWidget(right_scroll); splitter.setSizes([230, 820, 360])

        file_menu = self.menuBar().addMenu("File")
        open_action = QAction("Add Images…", self); open_action.triggered.connect(self.add_images); file_menu.addAction(open_action)
        save_action = QAction("Save Current…", self); save_action.triggered.connect(self.save_current); file_menu.addAction(save_action)
        file_menu.addSeparator(); file_menu.addAction(QAction("Quit", self, triggered=self.close))

    def slider(self, low: int, high: int, value: int, label: str, layout: QFormLayout) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal); slider.setRange(low, high); slider.setValue(value); slider.setToolTip(label)
        slider.setMinimumWidth(260)
        slider.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        value_input = QDoubleSpinBox()
        value_input.setRange(float(low), float(high))
        value_input.setValue(float(value))
        value_input.setDecimals(2)
        value_input.setSingleStep(1.0)
        value_input.setMinimumWidth(82)
        value_input.setToolTip(f"Type a value for {label}, then press Enter")

        updating = {"active": False}

        def update_input(current: int) -> None:
            if updating["active"]:
                return
            updating["active"] = True
            value_input.setValue(float(current))
            updating["active"] = False

        def update_slider(current: float) -> None:
            if updating["active"]:
                return
            updating["active"] = True
            slider.setValue(int(round(current)))
            updating["active"] = False

        slider.valueChanged.connect(update_input)
        value_input.valueChanged.connect(update_slider)
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.addWidget(slider, 1)
        row_layout.addWidget(value_input, 0)
        layout.addRow(label, row)
        slider._form_row_widget = row
        return slider

    def _build_intensity_tab(self):
        tab = QWidget(); layout = QVBoxLayout(tab); form = QFormLayout(); layout.addLayout(form)
        self.negative = QCheckBox("Negative image"); self.stretch = QCheckBox("Contrast stretching"); self.clip = QCheckBox("Intensity clipping"); self.log = QCheckBox("Logarithmic range compression"); self.equalize = QCheckBox("Histogram equalization")
        for box in (self.negative, self.stretch, self.clip, self.log, self.equalize): form.addRow(box)
        self.a = self.slider(1, CONTRAST_CONTROL_MAX, 250, "a", form); self.b = self.slider(1, CONTRAST_CONTROL_MAX, 750, "b", form); self.ya = self.slider(1, CONTRAST_CONTROL_MAX, 100, "Ya", form); self.yb = self.slider(1, CONTRAST_CONTROL_MAX, 850, "Yb", form)
        self.alpha = self._double(0.0, 4.0, 1.0, 0.05, "α", form); self.beta = self._double(0.0, 4.0, 1.0, 0.05, "β", form); self.gamma = self._double(0.0, 4.0, 1.0, 0.05, "γ", form)
        self.low_cut = self.slider(0, 255, 0, "Low cutoff", form); self.high_cut = self.slider(0, 255, 255, "High cutoff", form); self.log_c = self._double(0.1, 20, 1, 0.1, "Log c", form)
        self.intensity_form = form
        layout.addWidget(QLabel("Histograms are computed from the current original and processed images and shown in the status panel.")); layout.addStretch(); self.tabs.addTab(tab, "Intensity & Histograms")

    def _build_spatial_tab(self):
        tab = QWidget(); layout = QVBoxLayout(tab); form = QFormLayout(); layout.addLayout(form)
        self.spatial_name = QComboBox(); self.spatial_name.addItems(["None", "Arithmetic Mean", "Gaussian Blur", "Geometric Mean", "Harmonic Mean", "Contraharmonic Mean", "Median", "Max (pepper removal)", "Min (salt removal)", "Midpoint", "Alpha-Trimmed Mean"]); form.addRow("Active filter", self.spatial_name)
        self.kernel = QComboBox(); self.kernel.addItems(["3", "5", "7", "9"]); form.addRow("Kernel size", self.kernel)
        self.q = self._double(-5, 5, 1, 0.1, "Order Q", form); self.passes = self.slider(1, 5, 1, "Median passes", form); self.trim = self.slider(0, 40, 4, "Trimmed pixels d", form)
        self.spatial_form = form
        layout.addLayout(form); layout.addStretch(); self.tabs.addTab(tab, "Spatial Filters")

    def _build_sharp_tab(self):
        tab = QWidget(); form = QFormLayout(tab)
        self.laplacian = QCheckBox("Laplacian sharpening"); form.addRow(self.laplacian)
        self.lap_mask = QComboBox(); self.lap_mask.addItems(["4-neighbor", "8-neighbor"]); form.addRow("Mask", self.lap_mask)
        self.unsharp = QCheckBox("Unsharp masking"); form.addRow(self.unsharp); self.unsharp_kernel = self._spin(3, 31, 5, 2, "Blur kernel", form); self.unsharp_weight = self._double(0.1, 5, 1, 0.1, "Weight", form)
        self.highboost = QCheckBox("High-boost filtering"); form.addRow(self.highboost); self.boost = self._double(1, 5, 2, 0.1, "Boost factor A", form)
        self.sharp_form = form
        self.tabs.addTab(tab, "Sharpening")

    def _build_edge_tab(self):
        tab = QWidget(); form = QFormLayout(tab)
        self.edge_method = QComboBox(); self.edge_method.addItems(["None", "Sobel", "Canny"]); form.addRow("Edge detector", self.edge_method)
        self.edge_threshold = self._spin(1, 255, 80, 1, "Canny threshold", form)
        self.tabs.addTab(tab, "Edges")

    def _build_transform_tab(self):
        tab = QWidget(); form = QFormLayout(tab)
        self.rotation = self._double(-180, 180, 0, 1, "Rotation (°)", form)
        self.scale = self._double(0.1, 4, 1, 0.1, "Scale", form)
        self.tabs.addTab(tab, "Transform")

    def _build_frequency_tab(self):
        tab = QWidget(); form = QFormLayout(tab)
        self.freq_type = QComboBox(); self.freq_type.addItems(["None", "Ideal Low-Pass", "Butterworth Low-Pass", "Gaussian Low-Pass", "Ideal High-Pass", "Butterworth High-Pass", "Gaussian High-Pass", "Frequency Laplacian", "Band-Reject (Butterworth)"]); form.addRow("Filter type", self.freq_type)
        self.cutoff = self.slider(1, 200, 40, "Cutoff D₀", form); self.order = self.slider(1, 10, 2, "Butterworth order n", form); self.bandwidth = self.slider(1, 200, 20, "Band width W", form)
        self.frequency_form = form
        self.tabs.addTab(tab, "Frequency / FFT")

    def _build_noise_tab(self):
        tab = QWidget(); form = QFormLayout(tab)
        self.noise_type = QComboBox(); self.noise_type.addItems(["None", "Gaussian", "Salt", "Pepper", "Salt & Pepper", "Uniform", "Exponential", "Sinusoidal Periodic"]); form.addRow("Noise type", self.noise_type)
        self.noise_amount = self._double(0.01, 10, 1, 0.05, "Amount", form); self.noise_frequency = self._double(1, 100, 12, 1, "Frequency", form)
        self.tabs.addTab(tab, "Noise Generator")

    def _build_speech_tab(self):
        self.speech_tab = QWidget(); layout = QVBoxLayout(self.speech_tab)
        intro = QLabel("Import a 16-bit PCM WAV file to view its waveform, FFT spectrum, and spectrogram. Processing is applied from the original audio each time."); intro.setWordWrap(True); layout.addWidget(intro)
        buttons = QHBoxLayout(); self.add_speech_button = QPushButton("Import WAV…"); self.play_original_button = QPushButton("Play Original"); self.play_processed_button = QPushButton("Play Processed"); self.stop_speech_button = QPushButton("Stop"); self.play_original_button.setEnabled(False); self.play_processed_button.setEnabled(False); self.stop_speech_button.setEnabled(False)
        for button in (self.add_speech_button, self.play_original_button, self.play_processed_button, self.stop_speech_button): buttons.addWidget(button)
        layout.addLayout(buttons)
        self.speech_file_label = QLabel("No speech file loaded"); self.speech_file_label.setStyleSheet("font-weight:600; padding:6px;"); layout.addWidget(self.speech_file_label)
        form = QFormLayout(); self.speech_mode = QComboBox(); self.speech_mode.addItems(["None", "Low-pass", "High-pass", "Echo", "Noise reduction"]); form.addRow("Effect", self.speech_mode); self.speech_cutoff = self._double(20, 20000, 3000, 100, "Cutoff (Hz)", form); self.echo_delay = self._double(10, 2000, 250, 10, "Echo delay (ms)", form); self.echo_decay = self._double(0, 0.95, 0.35, 0.05, "Echo decay", form); self.speech_duration = self.slider(1, 600, 10, "Process duration (s)", form); self.speech_form = form; layout.addLayout(form)
        self.tabs.addTab(self.speech_tab, "Speech Processing")

    def _spin(self, low, high, value, step, label, form):
        w = QSpinBox(); w.setRange(low, high); w.setValue(value); w.setSingleStep(step); form.addRow(label, w); return w

    def _double(self, low, high, value, step, label, form):
        w = QDoubleSpinBox(); w.setRange(low, high); w.setValue(value); w.setSingleStep(step); w.setDecimals(2); form.addRow(label, w); return w

    @staticmethod
    def _set_form_row_visible(form: QFormLayout, control: QWidget, visible: bool) -> None:
        field = getattr(control, "_form_row_widget", control)
        label = form.labelForField(field)
        field.setVisible(visible)
        if label is not None: label.setVisible(visible)

    def _connect_signals(self):
        self.remove_button.clicked.connect(self.remove_selected); self.save_button.clicked.connect(self.save_current); self.batch_button.clicked.connect(self.batch_export); self.reset_button.clicked.connect(self.reset_current); self.reset_values_button.clicked.connect(self.reset_all_values); self.media_list.currentRowChanged.connect(self.select_media)
        self.add_button.clicked.connect(self.import_media); self.add_speech_button.clicked.connect(self.import_media); self.play_original_button.clicked.connect(lambda: self.play_speech(False)); self.play_processed_button.clicked.connect(lambda: self.play_speech(True)); self.stop_speech_button.clicked.connect(self.speech_player.stop)
        for widget in self.findChildren((QSlider, QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox)):
            if isinstance(widget, QComboBox): widget.currentIndexChanged.connect(self.reprocess)
            elif isinstance(widget, QCheckBox): widget.stateChanged.connect(self.reprocess)
            else: widget.valueChanged.connect(self.reprocess)
        self.speech_mode.currentIndexChanged.connect(self.process_current_speech)
        self.speech_cutoff.valueChanged.connect(self.process_current_speech); self.echo_delay.valueChanged.connect(self.process_current_speech); self.echo_decay.valueChanged.connect(self.process_current_speech); self.speech_duration.valueChanged.connect(self.process_current_speech)
        self.spatial_name.currentIndexChanged.connect(self.update_contextual_controls); self.freq_type.currentIndexChanged.connect(self.update_contextual_controls)
        for checkbox in (self.stretch, self.clip, self.log, self.laplacian, self.unsharp, self.highboost): checkbox.stateChanged.connect(self.update_contextual_controls)
        self.speech_mode.currentIndexChanged.connect(self.update_contextual_controls)
        self.update_contextual_controls()

    def update_contextual_controls(self, *_args) -> None:
        """Show only parameters that affect the currently selected operation."""
        stretch_on = self.stretch.isChecked()
        for control in (self.a, self.b, self.ya, self.yb, self.alpha, self.beta, self.gamma): self._set_form_row_visible(self.intensity_form, control, stretch_on)
        clip_on = self.clip.isChecked()
        for control in (self.low_cut, self.high_cut): self._set_form_row_visible(self.intensity_form, control, clip_on)
        self._set_form_row_visible(self.intensity_form, self.log_c, self.log.isChecked())

        selected_spatial = self.spatial_name.currentText()
        self._set_form_row_visible(self.spatial_form, self.kernel, selected_spatial != "None")
        self._set_form_row_visible(self.spatial_form, self.q, selected_spatial == "Contraharmonic Mean")
        self._set_form_row_visible(self.spatial_form, self.passes, selected_spatial == "Median")
        self._set_form_row_visible(self.spatial_form, self.trim, selected_spatial == "Alpha-Trimmed Mean")

        self._set_form_row_visible(self.sharp_form, self.lap_mask, self.laplacian.isChecked())
        for control in (self.unsharp_kernel, self.unsharp_weight): self._set_form_row_visible(self.sharp_form, control, self.unsharp.isChecked())
        self._set_form_row_visible(self.sharp_form, self.boost, self.highboost.isChecked())

        selected_frequency = self.freq_type.currentText()
        self._set_form_row_visible(self.frequency_form, self.cutoff, selected_frequency != "None")
        self._set_form_row_visible(self.frequency_form, self.order, "Butterworth" in selected_frequency)
        self._set_form_row_visible(self.frequency_form, self.bandwidth, "Band-Reject" in selected_frequency)

        selected_speech = self.speech_mode.currentText()
        self._set_form_row_visible(self.speech_form, self.speech_cutoff, selected_speech in ("Low-pass", "High-pass"))
        self._set_form_row_visible(self.speech_form, self.echo_delay, selected_speech == "Echo")
        self._set_form_row_visible(self.speech_form, self.echo_decay, selected_speech == "Echo")

    def reset_all_values(self) -> None:
        """Restore every processing control to the documented startup defaults."""
        for checkbox in (self.negative, self.stretch, self.clip, self.log, self.equalize, self.laplacian, self.unsharp, self.highboost):
            checkbox.setChecked(False)
        for combo in (self.spatial_name, self.freq_type, self.noise_type, self.lap_mask):
            combo.setCurrentIndex(0)
        self.kernel.setCurrentIndex(0)
        self.a.setValue(50); self.b.setValue(150); self.ya.setValue(30); self.yb.setValue(200)
        self.low_cut.setValue(50); self.high_cut.setValue(150)
        self.passes.setValue(1); self.trim.setValue(4)
        self.cutoff.setValue(40); self.order.setValue(2); self.bandwidth.setValue(20)
        self.unsharp_kernel.setValue(5)
        self.alpha.setValue(0.2); self.beta.setValue(2.0); self.gamma.setValue(1.0)
        self.log_c.setValue(1.0); self.q.setValue(1.0); self.unsharp_weight.setValue(1.0); self.boost.setValue(2.0)
        self.noise_amount.setValue(1.0); self.noise_frequency.setValue(12.0)
        self.edge_method.setCurrentIndex(0); self.edge_threshold.setValue(80); self.rotation.setValue(0); self.scale.setValue(1.0)
        self.speech_mode.setCurrentIndex(0); self.speech_cutoff.setValue(3000); self.echo_delay.setValue(250); self.echo_decay.setValue(0.35); self.speech_duration.setValue(min(10, self.speech_duration.maximum()))
        self.reprocess()

    def load_speech_file(self, filename: str, add_to_list: bool = True) -> None:
        try:
            path = Path(filename); samples, rate = read_wav(path)
            if samples.size == 0: raise ValueError("The WAV file contains no samples.")
            self.speech = SpeechRecord(path, rate, samples, samples.copy())
            duration_seconds = max(1, int(math.ceil(len(samples) / rate)))
            self.speech_duration.setRange(1, duration_seconds)
            self.speech_duration.setValue(min(10, duration_seconds))
            if add_to_list:
                for row in range(self.media_list.count() - 1, -1, -1):
                    if self.media_list.item(row).data(Qt.ItemDataRole.UserRole) and self.media_list.item(row).data(Qt.ItemDataRole.UserRole)[0] == "speech": self.media_list.takeItem(row)
                speech_item = QListWidgetItem(f"Speech: {path.name}  ({len(samples) / rate:.2f}s, {rate:,} Hz)")
                speech_item.setData(Qt.ItemDataRole.UserRole, ("speech", str(path)))
                self.media_list.addItem(speech_item)
                self.media_list.setCurrentRow(self.media_list.count() - 1)
            self.speech_file_label.setText(f"{path.name} — {rate:,} Hz — {len(samples) / rate:.2f} seconds")
            self.play_original_button.setEnabled(True); self.play_processed_button.setEnabled(True); self.stop_speech_button.setEnabled(True)
            self.process_current_speech(); self.center_stack.setCurrentIndex(1); self.tabs.setCurrentWidget(self.speech_tab)
        except Exception as exc:
            QMessageBox.warning(self, "Speech import failed", str(exc))

    def add_speech(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Choose WAV speech file", "", "WAV audio (*.wav)")
        if filename: self.load_speech_file(filename)

    def process_current_speech(self, *_args) -> None:
        if self.speech is None: return
        try:
            sample_count = min(len(self.speech.original), int(self.speech_duration.value() * self.speech.rate))
            selected_samples = self.speech.original[:sample_count]
            self.speech.processed = process_speech(selected_samples, self.speech.rate, self.speech_mode.currentText(), self.speech_cutoff.value(), self.echo_delay.value(), self.echo_decay.value())
            temporary = tempfile.NamedTemporaryFile(prefix="dsp_processed_", suffix=".wav", delete=False); temporary.close(); self.speech.processed_path = Path(temporary.name); write_wav(self.speech.processed_path, self.speech.processed, self.speech.rate)
            self.speech.temporary_paths.append(self.speech.processed_path)
            self.speech_plot.update_plots(self.speech.processed, self.speech.rate)
            self.speech_center_status.setText(f"Showing the first {len(selected_samples) / self.speech.rate:.2f} seconds of {self.speech.path.name} ({self.speech.rate:,} Hz).")
        except Exception as exc:
            self.speech_file_label.setText(f"Speech processing error: {exc}")

    def play_speech(self, processed: bool) -> None:
        if self.speech is None: return
        if processed:
            if self.speech.processed_path is None: self.process_current_speech()
            source = self.speech.processed_path
        else:
            source = self.speech.path
        if source and source.exists(): self.speech_player.setSource(QUrl.fromLocalFile(str(source))); self.speech_player.play()

    def add_images(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Choose images", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        self.load_image_files(files)

    def load_image_files(self, files: list[str]) -> None:
        for filename in files:
            path = Path(filename); image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None: continue
            if image.ndim == 3 and image.shape[2] == 4: image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            if image.ndim not in (2, 3): continue
            record = ImageRecord(path, image, image.copy()); self.records.append(record)
            item = QListWidgetItem(f"Image: {path.name}  ({image.shape[1]}×{image.shape[0]})"); item.setData(Qt.ItemDataRole.UserRole, ("image", len(self.records) - 1)); self.media_list.addItem(item)
        if self.active_index < 0 and self.records:
            for row in range(self.media_list.count()):
                data = self.media_list.item(row).data(Qt.ItemDataRole.UserRole)
                if data and data[0] == "image": self.media_list.setCurrentRow(row); break
        if self.records: self.center_stack.setCurrentIndex(0); self.tabs.setCurrentIndex(0)
        self._set_status()

    def import_media(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(self, "Import image or speech", "", "Supported media (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.wav);;Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff);;WAV speech (*.wav)")
        if not files: return
        image_files = [name for name in files if Path(name).suffix.lower() != ".wav"]
        speech_files = [name for name in files if Path(name).suffix.lower() == ".wav"]
        if image_files: self.load_image_files(image_files)
        if speech_files: self.load_speech_file(speech_files[-1])

    def remove_selected(self):
        row = self.media_list.currentRow()
        if row < 0: return
        data = self.media_list.item(row).data(Qt.ItemDataRole.UserRole)
        self.media_list.takeItem(row)
        if data and data[0] == "image":
            del self.records[data[1]]
            self.active_index = -1
            for item_row in range(self.media_list.count()):
                item_data = self.media_list.item(item_row).data(Qt.ItemDataRole.UserRole)
                if item_data and item_data[0] == "image":
                    self.media_list.item(item_row).setData(Qt.ItemDataRole.UserRole, ("image", item_data[1] - (1 if item_data[1] > data[1] else 0)))
            next_row = min(row, self.media_list.count() - 1)
            if next_row >= 0: self.media_list.setCurrentRow(next_row)
            else: self.clear_image_workspace()
        elif data and data[0] == "speech":
            self.speech_player.stop(); self.speech = None; self.play_original_button.setEnabled(False); self.play_processed_button.setEnabled(False); self.stop_speech_button.setEnabled(False); self.speech_file_label.setText("No speech file loaded"); self.speech_center_status.setText("Import a WAV speech file to display its waveform, FFT, and spectrogram.")
            if self.records:
                self.center_stack.setCurrentIndex(0); self.media_list.setCurrentRow(min(row, self.media_list.count() - 1))
            else:
                self.center_stack.setCurrentIndex(0); self.clear_image_workspace()

    def select_media(self, row: int):
        if row < 0: return
        data = self.media_list.item(row).data(Qt.ItemDataRole.UserRole)
        if not data: return
        if data[0] == "image":
            self.active_index = data[1]; self.center_stack.setCurrentIndex(0); self.tabs.setCurrentIndex(0); self.reprocess()
        elif data[0] == "speech":
            self.load_speech_file(data[1], add_to_list=False)

    def clear_image_workspace(self) -> None:
        self.active_index = -1
        self.original_view.set_image(None, "No image selected")
        self.processed_view.set_image(None, "No image selected")
        self.hist_view.set_image(None, "FFT spectrum appears when a frequency filter is active")
        self.status.setText("Import an image or WAV speech file to begin.")

    def current(self) -> Optional[ImageRecord]:
        return self.records[self.active_index] if 0 <= self.active_index < len(self.records) else None

    def reprocess(self, *_):
        record = self.current()
        if not record: return
        try:
            result = record.original.copy(); spectrum = None
            if self.negative.isChecked(): result = 255 - result
            if self.stretch.isChecked(): result = contrast_stretch(result, self.a.value(), self.b.value(), self.ya.value(), self.yb.value(), self.alpha.value(), self.beta.value(), self.gamma.value())
            if self.clip.isChecked(): result = intensity_clip(result, self.low_cut.value(), self.high_cut.value())
            if self.log.isChecked(): result = clamp8(self.log_c.value() * np.log1p(result.astype(np.float32)))
            if self.equalize.isChecked():
                if result.ndim == 2: result = cv2.equalizeHist(result)
                else:
                    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB); lab[:, :, 0] = cv2.equalizeHist(lab[:, :, 0]); result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            if self.rotation.value() != 0 or self.scale.value() != 1: result = transform_image(result, self.rotation.value(), self.scale.value())
            if self.noise_type.currentText() != "None": result = add_noise(result, self.noise_type.currentText(), self.noise_amount.value(), self.noise_frequency.value())
            if self.spatial_name.currentText() != "None": result = spatial_filter(result, self.spatial_name.currentText(), int(self.kernel.currentText()), self.q.value(), self.passes.value(), self.trim.value())
            if self.edge_method.currentText() != "None": result = edge_filter(result, self.edge_method.currentText(), self.edge_threshold.value())
            if self.laplacian.isChecked():
                kernel = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float32) if self.lap_mask.currentIndex() else np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
                result = clamp8(result.astype(np.float32) - cv2.filter2D(result.astype(np.float32), -1, kernel))
            if self.unsharp.isChecked():
                k = odd_value(self.unsharp_kernel.value()); blurred = cv2.GaussianBlur(result, (k, k), 0); result = clamp8(result.astype(np.float32) + self.unsharp_weight.value() * (result.astype(np.float32) - blurred.astype(np.float32)))
            if self.highboost.isChecked():
                blurred = cv2.GaussianBlur(result, (5, 5), 0); result = clamp8(self.boost.value() * result.astype(np.float32) - blurred.astype(np.float32))
            if self.freq_type.currentText() != "None": result, spectrum = fft_filter(result, self.freq_type.currentText(), self.cutoff.value(), self.order.value(), self.bandwidth.value())
            record.processed = clamp8(result); record.spectrum = spectrum
            self.original_view.set_image(record.original, "Original image"); self.processed_view.set_image(record.processed, "Processed image"); self.hist_view.set_image(record.spectrum, "FFT spectrum appears when a frequency filter is active")
            self._set_status()
        except Exception as exc:
            self.status.setText(f"Processing error: {exc}")

    def reset_current(self):
        record = self.current()
        if record:
            record.processed = record.original.copy(); record.spectrum = None; self.original_view.set_image(record.original, "Original image"); self.processed_view.set_image(record.processed, "Processed image"); self.hist_view.set_image(None, "FFT spectrum appears when a frequency filter is active"); self._set_status()

    def save_current(self):
        record = self.current()
        if not record: return
        filename, _ = QFileDialog.getSaveFileName(self, "Save processed image", f"{record.path.stem}_processed.png", "PNG (*.png);;JPEG (*.jpg);;TIFF (*.tif)")
        if filename and not cv2.imwrite(filename, record.processed): QMessageBox.critical(self, "Save failed", "OpenCV could not write the selected file.")

    def batch_export(self):
        if not self.records: return
        folder = QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not folder: return
        destination = Path(folder); progress = QProgressDialog("Processing images…", "Cancel", 0, len(self.records), self); progress.setWindowTitle("Batch processing"); progress.setWindowModality(Qt.WindowModality.WindowModal)
        original_index = self.active_index
        for index, record in enumerate(self.records):
            if progress.wasCanceled(): break
            self.active_index = index; self.reprocess(); cv2.imwrite(str(destination / f"{record.path.stem}_processed.png"), record.processed); progress.setValue(index + 1); QApplication.processEvents()
        self.active_index = original_index; self.reprocess(); self.status.setText(f"Batch export complete: {destination}")

    def _set_status(self):
        record = self.current()
        if record:
            before, after = histogram(record.original), histogram(record.processed)
            self.status.setText(f"{record.path.name} — {record.original.shape[1]}×{record.original.shape[0]} — histogram totals: original {int(before.sum()):,}, processed {int(after.sum()):,}")
        else: self.status.setText("Add one or more images to begin.")

    def closeEvent(self, event) -> None:
        self.speech_player.stop()
        self.speech_player.setSource(QUrl())
        if self.speech:
            for temporary_path in self.speech.temporary_paths:
                try: temporary_path.unlink(missing_ok=True)
                except OSError: pass
        event.accept()


# Modern UI entry point
"""Signal Processing App entry point with the supplied modern UI theme.

Run with::

    python signal_processing_app.py

The processing implementation remains in ``image_processing_app.py`` and
this file provides the polished application entry point.
"""
import sys

import matplotlib
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtGui import QColor, QKeySequence, QPalette
from PyQt6.QtWidgets import (
    QAbstractSpinBox, QApplication, QButtonGroup, QComboBox, QFormLayout, QGridLayout,
    QLabel, QPushButton, QScrollArea, QSlider, QSplitter, QVBoxLayout, QWidget,
)

base = sys.modules[__name__]

BG, PANEL, FIELD, BORDER = "#15171c", "#1c1f26", "#252933", "#323744"
TEXT, MUTED, ACCENT, ACCENT_HOVER = "#e6e8ee", "#949bab", "#e8710a", "#ff8a24"

STYLE = f"""
QWidget {{ font-size: 10pt; }}
QPushButton {{ background:{FIELD}; border:1px solid {BORDER}; border-radius:8px; padding:8px 12px; }}
QPushButton:hover {{ border-color:{ACCENT}; }}
QPushButton:pressed {{ background:{BORDER}; }}
QPushButton:disabled {{ color:#5d6370; border-color:{FIELD}; }}
QPushButton:checked, QPushButton#primary {{ background:{ACCENT}; border-color:{ACCENT}; color:white; font-weight:600; }}
QPushButton#primary:hover {{ background:{ACCENT_HOVER}; }}
QListWidget {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; padding:4px; }}
QListWidget::item {{ padding:8px; border-radius:6px; }}
QListWidget::item:selected {{ background:{ACCENT}; color:white; }}
QTabWidget::pane {{ background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; }}
QScrollArea {{ border:none; }}
QSlider::groove:horizontal {{ height:4px; background:{BORDER}; border-radius:2px; }}
QSlider::sub-page:horizontal {{ background:{ACCENT}; border-radius:2px; }}
QSlider::handle:horizontal {{ width:16px; margin:-6px 0; border-radius:8px; background:{TEXT}; }}
QSplitter::handle {{ background:transparent; width:8px; }}
QLabel#heading {{ color:{MUTED}; font-weight:600; padding:4px 2px; }}
"""


class WheelGuard(QObject):
    """Stop the mouse wheel from changing a control the user has not clicked."""

    def eventFilter(self, widget, event):
        if event.type() == QEvent.Type.Wheel and not widget.hasFocus():
            event.ignore()
            return True
        return False


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    roles = QPalette.ColorRole
    for role, color in (
        (roles.Window, BG), (roles.WindowText, TEXT), (roles.Base, FIELD),
        (roles.AlternateBase, PANEL), (roles.Text, TEXT), (roles.Button, FIELD),
        (roles.ButtonText, TEXT), (roles.Highlight, ACCENT), (roles.HighlightedText, "#ffffff"),
        (roles.ToolTipBase, PANEL), (roles.ToolTipText, TEXT), (roles.PlaceholderText, MUTED),
    ):
        palette.setColor(role, QColor(color))
    for role in (roles.Text, roles.WindowText, roles.ButtonText):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#5d6370"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    # Must be set before the speech plot is created.
    matplotlib.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": BORDER,
        "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED,
    })


def heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("heading")
    return label


class ModernApp(base.App):
    def __init__(self):
        super().__init__()
        self._polish_panels()
        self._polish_viewers()
        self._polish_controls()
        self._add_navigation()
        self._add_shortcuts()
        self._orange_waveform()
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1500, screen.width() - 40), min(950, screen.height() - 60))

    def _polish_panels(self):
        splitter = self.centralWidget().findChild(QSplitter)
        self.centralWidget().layout().setContentsMargins(12, 12, 12, 12)
        splitter.setChildrenCollapsible(False)
        splitter.widget(0).setMinimumWidth(220)
        splitter.widget(2).setMinimumWidth(370)
        splitter.widget(2).setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 860, 390])
        self.add_button.setObjectName("primary")
        # A single "&" is read by Qt as a keyboard mnemonic and disappears.
        self.batch_button.setText("Process && Export All…")
        self.add_speech_button.setObjectName("primary")
        for button in (self.add_button, self.add_speech_button):
            button.style().unpolish(button)  # re-read the style after naming
            button.style().polish(button)

    def _polish_viewers(self):
        row = self.original_view.parentWidget()
        for view, title in ((self.original_view, "Original"), (self.processed_view, "Processed")):
            box = QWidget()
            layout = QVBoxLayout(box)
            layout.setContentsMargins(0, 0, 0, 0)
            row.replaceWidget(row.indexOf(view), box)
            layout.addWidget(heading(title))
            layout.addWidget(view, 1)
            view.show()
        layout = self.hist_view.parentWidget().layout()
        layout.insertWidget(layout.indexOf(self.hist_view), heading("FFT magnitude spectrum"))
        for view in (self.original_view, self.processed_view, self.hist_view):
            view.setStyleSheet(f"background:{PANEL}; border:1px solid {BORDER}; border-radius:10px; color:{MUTED};")
        self.hist_view.setMinimumHeight(130)
        self.status.setStyleSheet(f"color:{MUTED}; padding:4px;")
        self.speech_center_status.setStyleSheet(f"color:{MUTED}; padding:4px;")

    def _polish_controls(self):
        for form in self.tabs.findChildren(QFormLayout):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            form.setVerticalSpacing(8)
            form.setContentsMargins(10, 10, 10, 10)
        for label in self.tabs.findChildren(QLabel):
            label.setWordWrap(True)
        self._wheel_guard = WheelGuard(self)
        for kind in (QSlider, QAbstractSpinBox, QComboBox):
            for widget in self.tabs.findChildren(kind):
                widget.setMinimumHeight(24 if kind is QSlider else 32)
                widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                widget.installEventFilter(self._wheel_guard)
        for slider in self.tabs.findChildren(QSlider):
            slider.setMinimumWidth(120)
        # Four speech buttons in one line are too wide: use a 2 x 2 grid.
        grid = QGridLayout()
        buttons = (self.add_speech_button, self.play_original_button,
                   self.play_processed_button, self.stop_speech_button)
        for index, button in enumerate(buttons):
            grid.addWidget(button, index // 2, index % 2)
        self.speech_tab.layout().insertLayout(1, grid)
        self.speech_tab.layout().addStretch()

    def _add_navigation(self):
        """Replace the cramped 8-tab strip with a 2-column button grid."""
        names = ("Intensity", "Spatial", "Edges", "Transform",
                 "Sharpening", "Frequency", "Noise", "Speech")
        nav = QWidget()
        grid = QGridLayout(nav)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(6)
        self._nav = QButtonGroup(self)
        for index, name in enumerate(names):
            button = QPushButton(name)
            button.setCheckable(True)
            self._nav.addButton(button, index)
            grid.addWidget(button, index // 2, index % 2)
        self._nav.idClicked.connect(self.tabs.setCurrentIndex)
        self.tabs.currentChanged.connect(lambda i: self._nav.button(i).setChecked(True))
        self._nav.button(self.tabs.currentIndex()).setChecked(True)
        self.tabs.tabBar().hide()
        layout = self.tabs.parentWidget().layout()
        layout.insertWidget(layout.indexOf(self.tabs), nav)

    def _orange_waveform(self):
        plot = getattr(self, "speech_plot", None)
        if plot is None:
            return
        draw = plot.update_plots

        def update_plots(samples, rate):
            draw(samples, rate)
            for line in plot.axes[0].lines:
                line.set_color(ACCENT)
            plot.draw_idle()

        plot.update_plots = update_plots

    def _add_shortcuts(self):
        self.add_button.setShortcut(QKeySequence("Ctrl+O"))
        self.save_button.setShortcut(QKeySequence("Ctrl+S"))
        self.add_button.setToolTip("Import images or WAV speech (Ctrl+O)")
        self.save_button.setToolTip("Save the processed image (Ctrl+S)")


def main() -> int:
    app = QApplication(sys.argv)
    apply_theme(app)
    window = ModernApp()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
