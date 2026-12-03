import sys
import cv2
import os
import time
import shutil
import random
import re
import queue
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_torch
from torchvision.transforms import functional as F
import winsound # Import for beep sound
import threading
import subprocess

try:
    from ultralytics import YOLO as UltralyticsYOLO
except ImportError:
    UltralyticsYOLO = None

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    serial = None
    list_ports = None

try:
    import mvsdk_capture
except ImportError:
    mvsdk_capture = None

from PyQt6.QtWidgets import (
    QMainWindow, QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QLineEdit, QSlider, QCheckBox,
    QStatusBar, QComboBox, QSizePolicy, QMessageBox, QGroupBox, QDoubleSpinBox,
    QAbstractSpinBox, QDialog, QPlainTextEdit
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QSettings, QObject, pyqtSlot, QPoint, QTimer
from PyQt6.QtGui import QImage, QPixmap, QColor, QTextDocument, QFont
from PyQt6.QtPrintSupport import QPrinter, QPrintDialog
from PyQt6.QtMultimedia import QMediaDevices

DARK_THEME_STYLESHEET = """
QWidget { background-color: #2b2b2b; color: #f0f0f0; font-size: 10pt; border: none; }
QMainWindow { background-color: #3c3c3c; }
QPushButton { background-color: #555; border: 1px solid #777; padding: 5px 10px; border-radius: 4px; }
QPushButton:hover { background-color: #666; }
QPushButton:pressed { background-color: #777; }
QPushButton:disabled { background-color: #444; color: #888; border-color: #555; }
QLineEdit, QComboBox { background-color: #444; border: 1px solid #666; padding: 4px; border-radius: 4px; }
QSlider::groove:horizontal { border: 1px solid #555; height: 4px; background: #444; margin: 2px 0; border-radius: 2px; }
QSlider::handle:horizontal { background: #0078d7; border: 1px solid #f0f0f0; width: 14px; margin: -6px 0; border-radius: 8px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #777; border-radius: 3px; background: #444; }
QCheckBox::indicator:hover { border-color: #0078d7; }
QCheckBox::indicator:checked { background-color: #0078d7; border: 1px solid #0078d7; }
QStatusBar { background-color: #3c3c3c; font-size: 11pt; }
"""

def _fourcc_to_string(fourcc_value):
    """Convert numeric FOURCC to readable string."""
    try:
        fourcc_int = int(fourcc_value) & 0xFFFFFFFF
        if fourcc_int == 0:
            return "UNKNOWN (0x00000000)"
        chars = fourcc_int.to_bytes(4, byteorder="little")
        printable = "".join(chr(c) if 32 <= c <= 126 else "." for c in chars)
        return f"{printable} (0x{fourcc_int:08X})"
    except Exception:
        return f"UNKNOWN ({fourcc_value})"


def _apply_manual_exposure(cap, exposure_value):
    if cap is None or exposure_value is None:
        return None
    try:
        exposure_value = int(exposure_value)
    except (TypeError, ValueError):
        return None

    for manual_mode in (0.25, 1.0, 0.0):
        try:
            if cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual_mode):
                break
        except Exception:
            break

    try:
        set_ok = cap.set(cv2.CAP_PROP_EXPOSURE, float(exposure_value))
        readback = cap.get(cv2.CAP_PROP_EXPOSURE)
        print(
            f"[LOG {time.time():.2f}] Exposure request {exposure_value} applied "
            f"(set_ok={set_ok}, readback={readback})."
        )
        return readback
    except Exception as err:
        print(f"[WARN {time.time():.2f}] Unable to apply exposure {exposure_value}: {err}")
        return None


def open_camera_by_index(index, resolution=None, prefer_backend="DSHOW", fps=None, preferred_fourcc=None, exposure_value=None, warmup_frames=10):
    pref = (prefer_backend or "AUTO").upper()
    if pref in ("HUATENG SDK", "MVSDK"):
        if mvsdk_capture is None:
            print(f"[WARN {time.time():.2f}] HuaTeng SDK backend requested but mvsdk_capture is unavailable.")
            return None, None
        return mvsdk_capture.open_mvsdk_camera(index, resolution=resolution, exposure_value=exposure_value)
    if pref == "MSMF":
        backends = [cv2.CAP_MSMF, cv2.CAP_DSHOW, cv2.CAP_ANY]
    elif pref == "DSHOW":
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    else:
        backends = [cv2.CAP_ANY, cv2.CAP_MSMF, cv2.CAP_DSHOW]
    cap = None
    for be in backends:
        tmp = cv2.VideoCapture(index, be)
        if tmp.isOpened():
            cap = tmp
            break
        else:
            tmp.release()
    if cap is None:
        return None, None
    if resolution:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    if preferred_fourcc and preferred_fourcc.upper() != "AUTO":
        try:
            code = cv2.VideoWriter_fourcc(*preferred_fourcc[:4])
            if code:
                cap.set(cv2.CAP_PROP_FOURCC, code)
                print(f"[LOG {time.time():.2f}] Requested FOURCC {preferred_fourcc} for camera {index}.")
        except Exception as err:
            print(f"[WARN {time.time():.2f}] Unable to apply FOURCC {preferred_fourcc} on camera {index}: {err}")
    if exposure_value is not None:
        _apply_manual_exposure(cap, exposure_value)
    fourcc_value = cap.get(cv2.CAP_PROP_FOURCC)
    fourcc_mode = _fourcc_to_string(fourcc_value)
    return cap, fourcc_mode


class Autoencoder(nn.Module):
    """Reconstruction network matching src/train.py state_dict checkpoints."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


class ArduinoManager:
    """Thread-safe helper for communicating with an Arduino via serial."""

    def __init__(self):
        self._lock = threading.Lock()
        self._serial = None
        self._port = None
        self._baudrate = 9600

    def available_ports(self):
        if list_ports is None:
            return []
        ports = []
        for info in list_ports.comports():
            description = info.description or ""
            label = f"{info.device} ({description})" if description else info.device
            ports.append((info.device, label))
        return ports

    def is_connected(self):
        with self._lock:
            return bool(self._serial and self._serial.is_open)

    def current_port(self):
        with self._lock:
            return self._port

    def current_baudrate(self):
        with self._lock:
            return self._baudrate

    def connect(self, port, baudrate=9600):
        if serial is None:
            raise RuntimeError("pyserial is not installed.")
        if not port:
            raise RuntimeError("No serial port specified.")
        with self._lock:
            if self._serial:
                try:
                    if self._serial.is_open:
                        self._serial.close()
                except Exception:
                    pass
                finally:
                    self._serial = None
            try:
                self._serial = serial.Serial(port=port, baudrate=baudrate, timeout=1)
            except Exception:
                self._serial = None
                self._port = None
                self._baudrate = 9600
                raise
            else:
                self._port = port
                self._baudrate = baudrate

    def disconnect(self):
        with self._lock:
            if self._serial:
                try:
                    if self._serial.is_open:
                        self._serial.close()
                finally:
                    self._serial = None
                    self._port = None
                    self._baudrate = 9600

    def send_command(self, command):
        if not command:
            return
        with self._lock:
            if not self._serial or not self._serial.is_open:
                raise RuntimeError("Arduino is not connected.")
            if isinstance(command, str):
                data = command.encode("utf-8")
            else:
                data = bytes(command)
            if not data.endswith(b"\n"):
                data += b"\n"
            self._serial.write(data)
            self._serial.flush()






class AnomalyDetector:
    def __init__(self):
        self.model = None
        self.device = "cpu"
        self._torch_device = torch.device("cpu")
        self.cv_threshold = 40
        self.contour_area_threshold = 10
        self.mse_threshold = 0.001
        self.h_low, self.h_high = 15, 35
        self.s_min, self.v_min = 60, 120
        self.h2_low, self.h2_high = 75, 95
        self.s2_min, self.v2_min = 60, 120
        self.h3_low, self.h3_high = 105, 125
        self.s3_min, self.v3_min = 60, 120
        self.hue_tolerance = 5
        # V23: color/HSV masks are computed on a frame downscaled by this factor
        # (2 = half width/height = 1/4 of the pixels). 1 = full resolution.
        self.color_downscale = 2
        self._last_color_ms = 0.0
        self.recon_input_size = (128, 128)
        self.recon_state = "unloaded"
        self.recon_state_message = "Reconstruction model not loaded."
        self._pending_runtime_status_message = ""
        self._last_runtime_status_signature = None
        self.mode = 'recon'
        self.first_inference = True # <--- LOGGING FLAG
        self.primary_hue_enabled = True
        self.secondary_hue_enabled = True
        self.tertiary_hue_enabled = True
        self.yolo_model = None
        self.yolo_model_path = ''
        self.yolo_enabled = False
        self.yolo_confidence = 0.35
        self.yolo_relay_confidence = 0.75
        self._yolo_names = {}
        self.yolo_class_filter = set()
        self.yolo_dangerous_classes = set()
        self.yolo_capture_classes = set()
        self.yolo_relay_classes = set()
        self.yolo_device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._last_yolo_infer_ms = 0.0
        self._last_yolo_draw_ms = 0.0
        self._last_yolo_count = 0
        self._last_yolo_infer_device = None
        self.last_yolo_boxes = []
        self.last_yolo_detections = []
        self.last_yolo_class_ids = []
        self.last_yolo_confidences = []
        self.last_detection_sources = []

    def _device_display_name(self, device_value):
        device_text = str(device_value or "cpu").strip()
        if not device_text:
            device_text = "cpu"
        device_lower = device_text.lower()
        if device_lower.startswith("cuda"):
            return f"GPU ({device_text.upper()})"
        if device_lower == "cpu":
            return "CPU"
        return device_text.upper()

    def get_detection_runtime_message(self):
        active_devices = []
        mode = (self.mode or "").lower()

        if mode in ("recon", "color", "hybrid"):
            if self._torch_device.type == "cuda" and torch.cuda.is_available():
                active_devices.append(str(self._torch_device))
            else:
                active_devices.append("cpu")

        if mode in ("yolo", "hybrid") and self.yolo_enabled and self.yolo_model is not None:
            active_devices.append(self.yolo_device or "cpu")

        if not active_devices:
            active_devices.append("cpu")

        normalized = []
        for device_name in active_devices:
            device_key = str(device_name).strip().lower() or "cpu"
            if device_key not in normalized:
                normalized.append(device_key)

        if any(device_name.startswith("cuda") for device_name in normalized):
            gpu_name = next(device_name for device_name in normalized if device_name.startswith("cuda"))
            if any(device_name == "cpu" for device_name in normalized):
                return f"CPU + {self._device_display_name(gpu_name)}"
            return self._device_display_name(gpu_name)

        return "CPU"

    def set_mode(self, mode: str):
        self.mode = mode
    def has_reconstruction_model(self):
        return self.model is not None and callable(self.model) and self.recon_state == "ready"
    def _queue_runtime_status(self, signature, message):
        normalized_message = str(message or "").strip()
        if not normalized_message:
            return
        normalized_signature = (str(signature or "").strip(), normalized_message)
        if normalized_signature == self._last_runtime_status_signature:
            return
        self._last_runtime_status_signature = normalized_signature
        self._pending_runtime_status_message = normalized_message
    def consume_runtime_status_message(self):
        message = self._pending_runtime_status_message
        self._pending_runtime_status_message = ""
        return message
    def _set_reconstruction_state(self, state, message=None, queue_status=False):
        normalized_state = str(state or "unloaded").strip() or "unloaded"
        normalized_message = str(message or "").strip()
        self.recon_state = normalized_state
        self.recon_state_message = normalized_message
        if normalized_state == "ready":
            self._last_runtime_status_signature = None
        elif queue_status and normalized_message:
            self._queue_runtime_status(f"recon:{normalized_state}", normalized_message)
    def set_hsv_thresholds(self, h_low=None, h_high=None, s_min=None, v_min=None):
        if h_low is not None:  self.h_low  = int(max(0, min(179, h_low)))
        if h_high is not None: self.h_high = int(max(0, min(179, h_high)))
        if self.h_low > self.h_high:
            self.h_low, self.h_high = self.h_high, self.h_low
        if s_min is not None:  self.s_min  = int(max(0, min(255, s_min)))
        if v_min is not None:  self.v_min  = int(max(0, min(255, v_min)))

    def set_hsv_secondary(self, h_low=None, h_high=None, s_min=None, v_min=None):
        if h_low is not None:  self.h2_low  = int(max(0, min(179, h_low)))
        if h_high is not None: self.h2_high = int(max(0, min(179, h_high)))
        if self.h2_low > self.h2_high:
            self.h2_low, self.h2_high = self.h2_high, self.h2_low
        if s_min is not None:  self.s2_min  = int(max(0, min(255, s_min)))
        if v_min is not None:  self.v2_min  = int(max(0, min(255, v_min)))
    def set_hsv_tertiary(self, h_low=None, h_high=None, s_min=None, v_min=None):
        if h_low is not None:  self.h3_low  = int(max(0, min(179, h_low)))
        if h_high is not None: self.h3_high = int(max(0, min(179, h_high)))
        if self.h3_low > self.h3_high:
            self.h3_low, self.h3_high = self.h3_high, self.h3_low
        if s_min is not None:  self.s3_min  = int(max(0, min(255, s_min)))
        if v_min is not None:  self.v3_min  = int(max(0, min(255, v_min)))
    def set_cv_threshold(self, value):
        self.cv_threshold = int(value)
    def set_contour_threshold(self, value):
        self.contour_area_threshold = int(value)
    def set_threshold(self, value):
        self.mse_threshold = float(value)
    def set_hue_tolerance(self, value):
        try:
            tolerance = int(value)
        except (TypeError, ValueError):
            return
        self.hue_tolerance = max(0, min(20, tolerance))
    def set_yolo_confidence(self, value):
        try:
            conf = float(value)
        except (TypeError, ValueError):
            return
        self.yolo_confidence = max(0.01, min(0.99, conf))
    def set_yolo_relay_confidence(self, value):
        try:
            conf = float(value)
        except (TypeError, ValueError):
            return
        self.yolo_relay_confidence = max(0.01, min(0.99, conf))
    def _normalize_yolo_class_items(self, items):
        normalized = set()
        if isinstance(items, str):
            tokens = re.split(r'[,\n]+', items)
        elif items is None:
            tokens = []
        else:
            try:
                tokens = list(items)
            except TypeError:
                tokens = [items]
        for token in tokens:
            if token is None:
                continue
            if isinstance(token, (int, float)):
                normalized.add(str(int(token)).strip())
                continue
            text = str(token).strip()
            if not text:
                continue
            normalized.add(text.lower())
        return normalized

    def set_yolo_class_filter(self, items):
        """Accept comma/newline separated labels or class ids; empty disables filtering."""
        self.yolo_class_filter = self._normalize_yolo_class_items(items)

    def set_yolo_dangerous_classes(self, items):
        """Accept comma/newline separated labels or class ids; empty disables dangerous class checks."""
        self.yolo_dangerous_classes = self._normalize_yolo_class_items(items)

    def set_yolo_capture_classes(self, items):
        """Accept comma/newline separated labels or class ids; empty disables capture-only saving."""
        self.yolo_capture_classes = self._normalize_yolo_class_items(items)

    def set_yolo_relay_classes(self, items):
        """Accept comma/newline separated labels or class ids; empty means the relay fires on any anomaly."""
        self.yolo_relay_classes = self._normalize_yolo_class_items(items)
    def set_primary_hue_enabled(self, enabled: bool):
        self.primary_hue_enabled = bool(enabled)
    def set_secondary_hue_enabled(self, enabled: bool):
        self.secondary_hue_enabled = bool(enabled)
    def set_tertiary_hue_enabled(self, enabled: bool):
        self.tertiary_hue_enabled = bool(enabled)
    def set_yolo_enabled(self, enabled: bool):
        self.yolo_enabled = bool(enabled and self.yolo_model is not None)
    def load_yolo_model(self, model_path: str):
        self.yolo_model = None
        self.yolo_model_path = model_path or ''
        if not model_path:
            self.yolo_enabled = False
            return False, 'No YOLO model selected.'
        if UltralyticsYOLO is None:
            self.yolo_enabled = False
            return False, 'Ultralytics YOLO package is not installed.'
        try:
            self.yolo_model = UltralyticsYOLO(model_path)
            self._yolo_names = getattr(self.yolo_model, 'names', {}) or {}
            # self.yolo_model.device right after construction just reflects
            # Ultralytics' default placement (usually cpu) before any
            # forward pass; it is not where inference actually runs. Every
            # detection call below passes device=self.yolo_device explicitly,
            # so that is the value worth logging.
            print(f"[LOG {time.time():.2f}] YOLO will run on device: {self.yolo_device}")
            return True, f'YOLO model loaded from {os.path.basename(model_path)}.'
        except Exception as err:
            self.yolo_model = None
            self.yolo_enabled = False
            return False, f'Failed to load YOLO model: {err}'

    def load_model(self, model_path):
        if model_path and model_path.endswith('.pth'):
            self.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            self._torch_device = torch.device(self.device)
            self.model = None
            try:
                device = self._torch_device
                try:
                    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
                except TypeError:
                    checkpoint = torch.load(model_path, map_location=device)
                if isinstance(checkpoint, dict):
                    state_dict = checkpoint.get('state_dict', checkpoint)
                    model = Autoencoder().to(device)
                    model.load_state_dict(state_dict)
                    model.eval()
                    self.model = model
                    self._set_reconstruction_state("ready", "Reconstruction model ready.")
                    print(f"Reconstruction state_dict loaded into Autoencoder: {model_path}")
                else:
                    self.model = checkpoint
                    if hasattr(self.model, 'to'): self.model.to(device)
                    if hasattr(self.model, 'eval'): self.model.eval()
                    self._set_reconstruction_state("ready", "Reconstruction model ready.")
                print(f"Model loaded: {model_path}")
            except Exception as e:
                self.model = None
                self._set_reconstruction_state("load_error", f"Reconstruction model load failed: {e}")
                print(f"Model load failed: {e}")
                return False
            return self.model is not None
        return False

    def _contours_from_mask(self, mask):
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return [c for c in contours if cv2.contourArea(c) > self.contour_area_threshold]

    def _color_masks_fast(self, frame):
        """V23: hue masks for Hue1/Hue2/Hue3 on a downscaled CPU copy of the frame.

        The V21 path uploaded the full-size frame to the GPU, ran ~20 full-size
        tensor ops, waited for the GPU with .cpu(), then cleaned every full-size
        mask on the CPU (6 morphology passes per hue). That cost ~10-15 ms per
        frame at 1280x1024. Hue masking does not need full resolution, so this
        works at 1/color_downscale size with OpenCV and the contours are scaled
        back up by _contours_from_color_mask().

        Returns (mask1, mask2, mask3, scale). Masks are at the reduced size;
        a disabled hue returns None. Hue/sat/val limits match the V21 GPU path
        (OpenCV hue 0-179, sat/val 0-255, hue_tolerance widens the hue range).
        """
        enabled = (self.primary_hue_enabled, self.secondary_hue_enabled, self.tertiary_hue_enabled)
        if frame is None or not any(enabled):
            return None, None, None, 1
        scale = max(1, int(getattr(self, 'color_downscale', 1) or 1))
        img_h, img_w = frame.shape[:2]
        if scale > 1:
            small = cv2.resize(
                frame,
                (max(1, img_w // scale), max(1, img_h // scale)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        tolerance = int(self.hue_tolerance)
        params = (
            (self.h_low, self.h_high, self.s_min, self.v_min, enabled[0]),
            (self.h2_low, self.h2_high, self.s2_min, self.v2_min, enabled[1]),
            (self.h3_low, self.h3_high, self.s3_min, self.v3_min, enabled[2]),
        )
        masks = []
        for h_low, h_high, s_min, v_min, on in params:
            if not on:
                masks.append(None)
                continue
            h_low = int(max(0, min(179, h_low)))
            h_high = int(max(0, min(179, h_high)))
            if h_low > h_high:
                h_low, h_high = h_high, h_low
            lower = np.array(
                [max(h_low - tolerance, 0), int(max(0, min(255, s_min))), int(max(0, min(255, v_min)))],
                dtype=np.uint8,
            )
            upper = np.array([min(h_high + tolerance, 179), 255, 255], dtype=np.uint8)
            masks.append(cv2.inRange(hsv, lower, upper))
        return masks[0], masks[1], masks[2], scale

    def _contours_from_color_mask(self, mask, scale=1):
        """V23: clean a (possibly downscaled) color mask and return full-size contours."""
        if mask is None:
            return []
        if scale <= 1:
            return self._contours_from_mask(mask)
        # 5x5 at full size is about 3x3 at half size.
        k = max(1, int(round(5.0 / scale)))
        if k % 2 == 0:
            k += 1
        kernel = np.ones((k, k), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # contour_area_threshold is in full-size pixels.
        min_area = float(self.contour_area_threshold) / float(scale * scale)
        return [
            (c.astype(np.int32) * scale).astype(np.int32)
            for c in contours
            if cv2.contourArea(c) > min_area
        ]

    def _bbox_to_contour(self, bbox):
        x1, y1, x2, y2 = bbox
        return np.array(
            [[[x1, y1]],
             [[x2, y1]],
             [[x2, y2]],
             [[x1, y2]]],
            dtype=np.int32
        )

    def _run_yolo_detection(self, frame):
        if not (self.yolo_enabled and self.yolo_model is not None):
            return []
        start_infer = time.perf_counter()
        try:
            results = self.yolo_model(
                frame,
                conf=self.yolo_confidence,
                device=self.yolo_device,
                verbose=False,
            )
        except Exception as err:
            print(f"[WARN] YOLO inference failed: {err}")
            self._last_yolo_infer_ms = 0.0
            self._last_yolo_count = 0
            return []
        self._last_yolo_infer_ms = (time.perf_counter() - start_infer) * 1000.0
        if not results:
            self._last_yolo_count = 0
            return []
        result = results[0]
        device_hint = "unknown"
        try:
            boxes = getattr(result, "boxes", None)
            if boxes is not None and hasattr(boxes, "data"):
                device_hint = str(boxes.data.device)
        except Exception:
            pass
        if device_hint == "unknown":
            try:
                device_hint = str(getattr(self.yolo_model, "device", "unknown"))
            except Exception:
                pass
        if device_hint != self._last_yolo_infer_device:
            print(f"[LOG {time.time():.2f}] YOLO infer device: {device_hint}")
            self._last_yolo_infer_device = device_hint
        boxes = getattr(result, 'boxes', None)
        if boxes is None:
            self._last_yolo_count = 0
            return []
        xyxy = getattr(boxes, 'xyxy', None)
        confs = getattr(boxes, 'conf', None)
        classes = getattr(boxes, 'cls', None)
        if xyxy is None or confs is None or classes is None:
            self._last_yolo_count = 0
            return []
        xyxy = xyxy.detach().cpu().numpy()
        confs = confs.detach().cpu().numpy()
        classes = classes.detach().cpu().numpy().astype(int)
        frame_h, frame_w = frame.shape[:2]
        detections = []
        class_filter = self.yolo_class_filter
        capture_set = self.yolo_capture_classes
        relay_set = self.yolo_relay_classes
        filter_active = bool(class_filter)
        for idx, box in enumerate(xyxy):
            conf = float(confs[idx])
            if conf < self.yolo_confidence:
                continue
            cls_id = int(classes[idx])
            label = self._yolo_names.get(cls_id, f"class {cls_id}")
            label_key = label.lower()
            cls_key = str(cls_id)
            normal_detection = True
            capture_only_detection = False
            relay_only_detection = False
            if filter_active:
                normal_detection = label_key in class_filter or cls_key in class_filter
                capture_only_detection = label_key in capture_set or cls_key in capture_set
                relay_only_detection = label_key in relay_set or cls_key in relay_set
                if not normal_detection and not capture_only_detection and not relay_only_detection:
                    continue
            x1 = int(max(0, min(box[0], frame_w - 1)))
            y1 = int(max(0, min(box[1], frame_h - 1)))
            x2 = int(max(0, min(box[2], frame_w - 1)))
            y2 = int(max(0, min(box[3], frame_h - 1)))
            detections.append({
                'bbox': (x1, y1, x2, y2),
                'label': label,
                'conf': conf,
                'cls_id': cls_id,
                'capture_only': capture_only_detection and not normal_detection,
                'relay_only': relay_only_detection and not normal_detection,
            })
        self._last_yolo_count = len(detections)
        return detections

    def _apply_yolo_results(self, original_frame, annotated_frame, mse, is_anom, contours):
        if self.mode not in ('hybrid', 'yolo'):
            self.last_yolo_boxes = []
            self.last_yolo_detections = []
            self.last_yolo_class_ids = []
            self.last_yolo_confidences = []
            self._last_yolo_draw_ms = 0.0
            self._last_yolo_count = 0
            return annotated_frame, mse, is_anom, contours
        yolo_detections = self._run_yolo_detection(original_frame)
        # V25: boxes are kept for the count-line counter in DetectionWorker.
        self.last_yolo_boxes = [
            (tuple(det['bbox']), det['label'], float(det.get('conf', 0.0)))
            for det in yolo_detections
        ]
        self.last_yolo_detections = [det['label'] for det in yolo_detections]
        self.last_yolo_class_ids = [det.get('cls_id') for det in yolo_detections]
        self.last_yolo_confidences = [det.get('conf', 0.0) for det in yolo_detections]
        if not yolo_detections:
            self._last_yolo_draw_ms = 0.0
            return annotated_frame, mse, is_anom, contours
        combined_contours = list(contours) if contours else []
        draw_start = time.perf_counter()
        for det in yolo_detections:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
            text = f"{det['label']} {det['conf']:.2f}"
            text_y = y1 - 8 if y1 - 8 > 12 else y1 + 18
            cv2.putText(
                annotated_frame,
                text,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )
            if not det.get('capture_only') and not det.get('relay_only'):
                combined_contours.append(self._bbox_to_contour(det['bbox']))
        self._last_yolo_draw_ms = (time.perf_counter() - draw_start) * 1000.0
        cv2.putText(
            annotated_frame,
            'YOLO detections active',
            (10, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 0, 0),
            2
        )
        has_normal_yolo_detection = any(
            not det.get('capture_only') and not det.get('relay_only') for det in yolo_detections
        )
        return annotated_frame, mse, (is_anom or has_normal_yolo_detection), combined_contours

    def _compute_hsv_cpu(self, frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    def _mask_color_from_hsv(self, hsv, h_low, h_high, s_min, v_min, enabled=True):
        if not enabled or hsv is None:
            return None
        tolerance = self.hue_tolerance
        lower = np.array([max(h_low - tolerance, 0), s_min, v_min], dtype=np.uint8)
        upper = np.array([min(h_high + tolerance, 179), 255, 255], dtype=np.uint8)
        return cv2.inRange(hsv, lower, upper)

    def _hsv_from_bgr_torch(self, frame):
        if self._torch_device.type != 'cuda' or not torch.cuda.is_available():
            return None
        try:
            with torch.no_grad():
                bgr = torch.from_numpy(frame).to(self._torch_device)
                if bgr.dtype != torch.float32:
                    bgr = bgr.float()
                bgr = bgr / 255.0
                b = bgr[..., 0]
                g = bgr[..., 1]
                r = bgr[..., 2]
                maxc = torch.maximum(torch.maximum(r, g), b)
                minc = torch.minimum(torch.minimum(r, g), b)
                delta = maxc - minc
                v = maxc
                s = torch.where(maxc == 0, torch.zeros_like(maxc), delta / maxc)
                mask = delta > 1e-6
                mask_r = (maxc == r) & mask
                mask_g = (maxc == g) & mask
                # avoid div-by-zero on pixels where delta==0; their branch value is discarded below anyway
                safe_delta = torch.where(mask, delta, torch.ones_like(delta))
                h_r = ((g - b) / safe_delta) % 6.0
                h_g = ((b - r) / safe_delta) + 2.0
                h_b = ((r - g) / safe_delta) + 4.0
                h = torch.where(mask_r, h_r, torch.where(mask_g, h_g, h_b))
                h = torch.where(mask, h, torch.zeros_like(maxc))
                h = (h * 60.0) / 2.0
                h = h.clamp(0.0, 179.0)
                s = (s * 255.0).clamp(0.0, 255.0)
                v = (v * 255.0).clamp(0.0, 255.0)
                return h, s, v
        except Exception as err:
            print(f"[WARN] GPU HSV conversion failed, falling back to CPU: {err}")
            return None

    def _mask_from_hsv_torch(self, hsv, h_low, h_high, s_min, v_min, enabled=True):
        if not enabled or hsv is None:
            return None
        h, s, v = hsv
        h_low = int(max(0, min(179, h_low)))
        h_high = int(max(0, min(179, h_high)))
        if h_low > h_high:
            h_low, h_high = h_high, h_low
        tolerance = self.hue_tolerance
        hue_low = max(h_low - tolerance, 0)
        hue_high = min(h_high + tolerance, 179)
        mask = ((h >= hue_low) & (h <= hue_high) & (s >= s_min) & (v >= v_min)).to(torch.uint8) * 255
        return mask.detach()

    def _gpu_masks_to_numpy(self, mask_tensors):
        results = [None] * len(mask_tensors)
        valid_positions = [i for i, m in enumerate(mask_tensors) if m is not None]
        if not valid_positions:
            return results
        stacked = torch.stack([mask_tensors[i] for i in valid_positions], dim=0).cpu().numpy()
        for out_i, pos in enumerate(valid_positions):
            results[pos] = stacked[out_i]
        return results

    def _tensor_to_gray_uint8(self, tensor):
        tensor = tensor.detach()
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        tensor = tensor.squeeze(0).clamp(0.0, 1.0).cpu()
        if tensor.dim() == 3:
            if tensor.shape[0] == 1:
                tensor = tensor.squeeze(0)
            else:
                tensor = tensor.mean(dim=0)
        return tensor.mul(255.0).clamp(0.0, 255.0).to(torch.uint8).numpy()

    def _prepare_model_output_tensor(self, output):
        tensor = None
        if isinstance(output, torch.Tensor):
            tensor = output
        elif isinstance(output, (list, tuple)) and len(output) > 0:
            tensor = output[0]
        elif isinstance(output, dict) and len(output) > 0:
            for key in ('output', 'out', 'reconstruction', 'recon', 'x_hat', 'result'):
                if key in output:
                    tensor = output[key]
                    break
            if tensor is None:
                tensor = next(iter(output.values()))
        else:
            tensor = torch.as_tensor(output)
        if tensor.dim() == 3:
            tensor = tensor.unsqueeze(0)
        return tensor.to(self._torch_device).float()

    def _gpu_mask_from_tensors(self, original_tensor, recon_tensor, output_size=None):
        orig_gray = original_tensor if original_tensor.shape[1] == 1 else F.rgb_to_grayscale(original_tensor)
        recon_gray = recon_tensor if recon_tensor.shape[1] == 1 else F.rgb_to_grayscale(recon_tensor)
        diff_scaled = torch.abs(orig_gray - recon_gray) * 255.0
        mask = (diff_scaled >= float(self.cv_threshold)).float()
        mse = float((torch.square(diff_scaled).mean() / (255.0 * 255.0)).item())
        kernel = 11
        pad = kernel // 2
        dilated = F_torch.max_pool2d(mask, kernel_size=kernel, stride=1, padding=pad)
        eroded = -F_torch.max_pool2d(-dilated, kernel_size=kernel, stride=1, padding=pad)
        mask_uint8 = eroded.squeeze(0).squeeze(0).clamp(0.0, 1.0).mul(255.0).to(torch.uint8).cpu().numpy()
        if output_size and mask_uint8.shape[::-1] != output_size:
            mask_uint8 = cv2.resize(mask_uint8, output_size, interpolation=cv2.INTER_NEAREST)
        return mask_uint8, mse

    def _mask_reconstruction(self, frame, is_first_frame=False):
        use_gpu_post = self._torch_device.type == 'cuda' and torch.cuda.is_available()
        if not self.has_reconstruction_model():
            if self.recon_state in ("inference_error", "load_error") and self.recon_state_message:
                self._queue_runtime_status(f"recon:{self.recon_state}", self.recon_state_message)
            else:
                self._set_reconstruction_state(
                    "unavailable",
                    "Reconstruction model unavailable; recon-based detection is disabled.",
                    queue_status=True,
                )
            return None, 0.0
        try:
            with torch.no_grad():
                source_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                model_gray = cv2.resize(source_gray, self.recon_input_size, interpolation=cv2.INTER_AREA)
                inp = torch.from_numpy(model_gray).unsqueeze(0).unsqueeze(0)
                inp = inp.to(self._torch_device, non_blocking=use_gpu_post).float().div(255.0)
                if hasattr(self.model, 'eval'):
                    self.model.eval()

                if self.first_inference:  # <--- LOGGING
                    print(f"[LOG {time.time():.2f}]   - Performing FIRST model inference (model warm-up)...")
                    start_infer_time = time.time()

                rec = self.model(inp)
                rec_tensor = self._prepare_model_output_tensor(rec).clamp(0.0, 1.0)

                if self.first_inference:  # <--- LOGGING
                    end_infer_time = time.time()
                    print(f"[LOG {end_infer_time:.2f}]   - FIRST model inference took {end_infer_time - start_infer_time:.4f} seconds.")
                    self.first_inference = False

                if use_gpu_post and inp.is_cuda:
                    return self._gpu_mask_from_tensors(
                        inp,
                        rec_tensor,
                        output_size=(frame.shape[1], frame.shape[0]),
                    )

                reconstructed_gray = self._tensor_to_gray_uint8(rec_tensor)
                diff = cv2.absdiff(model_gray, reconstructed_gray)
                _, mask = cv2.threshold(diff, self.cv_threshold, 255, cv2.THRESH_BINARY)
                kernel = np.ones((11,11), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
                mask = cv2.resize(mask, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
                mse = float(np.square(diff.astype(np.float32)).mean() / (255.0 * 255.0))
                return mask, mse
        except Exception as e:
            message = f"Reconstruction inference failed: {e}"
            self._set_reconstruction_state("inference_error", message, queue_status=True)
            print(message)
            return None, 0.0

    def process_frame(self, frame, is_first_frame=False):
        self.last_detection_sources = []
        self._last_color_ms = 0.0
        if self.mode == 'yolo':
            out = frame.copy()
            return self._apply_yolo_results(frame, out, 0.0, False, [])
        if self.mode == 'color':
            color_start = time.perf_counter()
            mask_primary, mask_secondary, mask_tertiary, color_scale = self._color_masks_fast(frame)
            contours_primary = self._contours_from_color_mask(mask_primary, color_scale)
            contours_secondary = self._contours_from_color_mask(mask_secondary, color_scale)
            contours_tertiary = self._contours_from_color_mask(mask_tertiary, color_scale)
            self._last_color_ms = (time.perf_counter() - color_start) * 1000.0
            out = frame.copy()
            for c in contours_primary:
                x,y,w,h = cv2.boundingRect(c)
                cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,255), 2)
            for c in contours_secondary:
                x,y,w,h = cv2.boundingRect(c)
                cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,0), 2)
            for c in contours_tertiary:
                x,y,w,h = cv2.boundingRect(c)
                cv2.rectangle(out, (x,y), (x+w,y+h), (255,0,0), 2)
            all_contours = contours_primary + contours_secondary + contours_tertiary
            is_anom = len(all_contours) > 0
            if is_anom:
                self.last_detection_sources.append("Color")
                cv2.putText(out, 'Color Anomaly (Hue1/Hue2/Hue3)', (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,255,0), 3)
            mask_means = [
                float(mask_primary.mean()) if mask_primary is not None else 0.0,
                float(mask_secondary.mean()) if mask_secondary is not None else 0.0,
                float(mask_tertiary.mean()) if mask_tertiary is not None else 0.0,
            ]
            mse = float(sum(mask_means)/(len(mask_means)*255.0))
            return self._apply_yolo_results(frame, out, mse, is_anom, all_contours)

        if self.mode == 'recon':
            mask, mse = self._mask_reconstruction(frame, is_first_frame)
            if mask is None:
                out = frame.copy()
                cv2.putText(out, 'Recon unavailable', (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
                return self._apply_yolo_results(frame, out, mse, False, [])
            contours = self._contours_from_mask(mask)
            out = frame.copy()
            recon_mse_passed = mse >= self.mse_threshold
            active_contours = contours if recon_mse_passed else []
            for c in active_contours:
                x,y,w,h = cv2.boundingRect(c)
                cv2.rectangle(out, (x,y), (x+w, y+h), (0,0,255), 2)
            is_anom = bool(active_contours)
            if is_anom:
                self.last_detection_sources.append("Model")
                cv2.putText(out, 'Anomaly (Recon)', (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
            return self._apply_yolo_results(frame, out, mse, is_anom, active_contours)

        # HYBRID OR
        mask_recon, mse = self._mask_reconstruction(frame, is_first_frame)
        recon_available = mask_recon is not None
        if not recon_available:
            if self.recon_state == "unavailable":
                self._queue_runtime_status(
                    "hybrid:color-only",
                    "Hybrid is running in color-only mode because the reconstruction model is unavailable.",
                )
            mse = 0.0
        color_start = time.perf_counter()
        mask_color_primary, mask_color_secondary, mask_color_tertiary, color_scale = self._color_masks_fast(frame)
        contours_recon = self._contours_from_mask(mask_recon) if recon_available else []
        recon_mse_passed = recon_available and mse >= self.mse_threshold
        active_recon_contours = contours_recon if recon_mse_passed else []
        contours_color_primary = self._contours_from_color_mask(mask_color_primary, color_scale)
        contours_color_secondary = self._contours_from_color_mask(mask_color_secondary, color_scale)
        contours_color_tertiary = self._contours_from_color_mask(mask_color_tertiary, color_scale)
        self._last_color_ms = (time.perf_counter() - color_start) * 1000.0
        out = frame.copy()
        for c in active_recon_contours:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(out, (x,y), (x+w,y+h), (0,0,255), 2)
        for c in contours_color_primary:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,255), 2)
        for c in contours_color_secondary:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(out, (x,y), (x+w,y+h), (0,255,0), 2)
        for c in contours_color_tertiary:
            x,y,w,h = cv2.boundingRect(c)
            cv2.rectangle(out, (x,y), (x+w,y+h), (255,0,0), 2)
        all_contours = active_recon_contours + contours_color_primary + contours_color_secondary + contours_color_tertiary
        is_anom = len(all_contours) > 0
        if is_anom:
            if len(active_recon_contours) > 0:
                self.last_detection_sources.append("Model")
            if len(contours_color_primary) > 0 or len(contours_color_secondary) > 0 or len(contours_color_tertiary) > 0:
                self.last_detection_sources.append("Color")
            status_text = 'HYBRID: Color OR Recon' if recon_available else 'HYBRID: Color only'
            cv2.putText(out, status_text, (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255,255,255), 3)
        elif not recon_available:
            cv2.putText(out, 'HYBRID: Color only', (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,255), 3)
        mask_mean_component = (
            (float(mask_color_primary.mean()) if mask_color_primary is not None else 0.0)
            + (float(mask_color_secondary.mean()) if mask_color_secondary is not None else 0.0)
            + (float(mask_color_tertiary.mean()) if mask_color_tertiary is not None else 0.0)
        ) / (3*255.0)
        mse_hybrid = 0.5*mse + 0.5*mask_mean_component
        return self._apply_yolo_results(frame, out, float(mse_hybrid), is_anom, all_contours)

class VideoThread(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    fourcc_signal = pyqtSignal(str)
    def __init__(self, camera_index=0, resolution=None, fps_limit=None, prefer_backend="AUTO", preferred_fourcc=None, exposure_value=None):
        super().__init__()
        self.camera_index = camera_index
        self.resolution = resolution
        self._run_flag = True
        self.target_fps = fps_limit
        self.sleep_duration_ms = int(1000 / fps_limit) if fps_limit else 0
        self.prefer_backend = prefer_backend
        self.preferred_fourcc = preferred_fourcc
        self.exposure_value = exposure_value
        self._paused = False
        self.active_fourcc = None
        self._pending_exposure = exposure_value
        self._applied_exposure = exposure_value
        self._wb_requested = False
        self._setting_lock = threading.Lock()
    def run(self):
        print(f"[LOG {time.time():.2f}] VideoThread entered run() method.")
        print(f"[LOG {time.time():.2f}] Starting to open camera index {self.camera_index} using backend {self.prefer_backend}...")
        start_cam_time = time.time()
        requested_fourcc = self.preferred_fourcc or "Auto"
        print(f"[LOG {time.time():.2f}] Preferred FOURCC request: {requested_fourcc}")
        cap, fourcc_mode = open_camera_by_index(
            self.camera_index,
            self.resolution,
            prefer_backend=self.prefer_backend,
            fps=self.target_fps,
            preferred_fourcc=self.preferred_fourcc,
            exposure_value=self.exposure_value
        )
        end_cam_time = time.time()
        print(f"[LOG {end_cam_time:.2f}] Camera opened. Took {end_cam_time - start_cam_time:.4f} seconds.")
        if cap is None:
            print(f"Error: Cannot open camera {self.camera_index} with any backend")
            self.fourcc_signal.emit("Unavailable")
            return
        self.active_fourcc = fourcc_mode
        self.fourcc_signal.emit(fourcc_mode)
        print(f"[LOG {time.time():.2f}] Active FOURCC mode: {fourcc_mode}")
        print(f"[LOG {time.time():.2f}] Entering main capture loop...")
        while self._run_flag:
            if self._paused:
                self.msleep(50)
                continue
            pending_exposure = None
            with self._setting_lock:
                if self._pending_exposure != self._applied_exposure:
                    pending_exposure = self._pending_exposure
            if pending_exposure is not None:
                _apply_manual_exposure(cap, pending_exposure)
                with self._setting_lock:
                    self._applied_exposure = pending_exposure
            wb_requested = False
            with self._setting_lock:
                if self._wb_requested:
                    wb_requested = True
                    self._wb_requested = False
            if wb_requested:
                setter = getattr(cap, 'set_white_balance_once', None)
                if setter is not None:
                    ok = setter()
                    print(f"[LOG {time.time():.2f}] White balance (once) requested (ok={ok}).")
                else:
                    print(f"[WARN {time.time():.2f}] White balance (once) not supported by this camera backend.")
            ret, frame = cap.read()
            if ret:
                self.change_pixmap_signal.emit(frame)
                if self.sleep_duration_ms > 0:
                    self.msleep(self.sleep_duration_ms)
            else:
                self.msleep(50)
        cap.release()
        print(f"[LOG {time.time():.2f}] VideoThread capture loop finished.")

    def stop(self):
        self._run_flag = False
        self._paused = False
        self.wait()

    def pause(self):
        self._paused = True

    def resume(self):
        self._paused = False

    def set_exposure(self, value):
        try:
            requested_value = int(value)
        except (TypeError, ValueError):
            return
        with self._setting_lock:
            self._pending_exposure = requested_value

    def trigger_white_balance(self):
        with self._setting_lock:
            self._wb_requested = True

class DetectionWorker(QObject):
    result_ready = pyqtSignal(np.ndarray, np.ndarray, float, bool, int)
    status_update = pyqtSignal(str)
    arduino_state_changed = pyqtSignal(str)
    feeder_state_changed = pyqtSignal(str)
    fan_state_changed = pyqtSignal(str)
    relay_state_changed = pyqtSignal(str)
    detection_saved = pyqtSignal(str)
    service_breaker_triggered = pyqtSignal(str)
    pause_detection_requested = pyqtSignal()
    dangerous_detection_triggered = pyqtSignal(str)
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.is_busy = False
        self.auto_save = False
        self.last_save_time = 0
        self.auto_save_min_interval = 0.8
        self.random_save_enabled = False
        self.random_save_probability = 0.05
        self.random_save_min_interval = 2.0
        self.last_random_save_time = 0
        self.anomaly_count = 0
        self.beep_enabled = False
        self.stop_feeder_on_detect = False
        self._danger_alarm_active = False
        self.service_breaker_enabled = False
        self.service_breaker_limit =18
        self._consecutive_detection_events = 0
        self._service_breaker_fired = False
        self.detection_summary = {}
        # V25: count each object once when its centre crosses a horizontal line.
        self.count_line_enabled = True
        self.count_line_ratio = 0.3      # line position: 0 = top, 1 = bottom of the frame (V26: 0.3)
        self.count_match_max_dx = 80     # px: max sideways move between frames
        self.count_match_max_dy = 220    # px: max move along the rail between frames
        self.count_track_max_age = 0.30  # s: keep an unmatched point this long (missed frames)
        # V26: YOLO boxes only drive the machine (ejector, danger stop, servo,
        # stop-feeder) once their centre has reached the count line. Objects move
        # top -> bottom (count_flow_down = True). False = old behaviour (act at once).
        self.action_gate_enabled = True
        self.count_flow_down = True
        self._line_det_past = []
        self._line_lost_labels = []
        self.line_count_total = 0
        self.line_count_summary = {}
        self._line_points = []
        self.first_frame_processed = False # <--- LOGGING FLAG
        self.arduino_manager = None
        self.arduino_enabled = False
        self.arduino_trigger_command = "1"
        self.arduino_clear_command = "0"
        self.arduino_clear_enabled = False
        self.arduino_clear_delay = 1.0
        self.arduino_trigger_delay = 0.0
        self.arduino_trigger_angle = None
        self.arduino_clear_angle = None
        self._arduino_last_signal = "clear"
        self._arduino_last_feeder_signal = "OFF"
        self._arduino_last_fan_signal = "OFF"
        self._arduino_last_trigger_time = 0.0
        self._last_anomaly_seen_time = 0.0
        self._arduino_trigger_timer = None
        self.relay_enabled = False
        self.relay_trigger_command = "R1"
        self.relay_clear_command = "R0"
        self.relay_clear_enabled = False
        self.relay_clear_delay = 1.0
        self.relay_trigger_delay = 0.0
        self._relay_last_signal = "clear"
        self._relay_last_trigger_time = 0.0
        self._relay_last_anomaly_seen_time = 0.0
        self._relay_trigger_timer = None
        self.last_saved_detection_path = ""
        # Same cooldown for every class (per-label, in the rate_limit_state
        # dict passed to _enqueue_labeled_capture) — lowered from 0.8s so an
        # object crossing the rail gets several captures instead of just one.
        # How many captures an object actually gets is roughly its dwell
        # time in frame divided by this cooldown, not the camera's rated
        # FPS: a camera with a narrower field of view can show an object for
        # less real time despite a higher max FPS, needing a shorter
        # cooldown to still land the same number of shots. 0.04s keeps up
        # with a real achieved throughput of ~30fps (frame interval ~33ms).
        self.class_capture_min_interval = 0.04
        self._class_capture_last_save_time = {}
        self._relay_capture_last_save_time = {}
        self._recon_capture_last_save_time = 0.0
        self._save_queue = queue.Queue(maxsize=16)
        self._save_thread = threading.Thread(target=self._save_worker, daemon=True)
        self._save_thread.start()
        self.profile_interval = 30
        self.profile_threshold_ms = 50.0
        self._profile_frame_counter = 0

    def _beep_thread_target(self):
        try:
            winsound.Beep(1000, 200)
        except Exception as e:
            print(f"Error playing beep sound: {e}")

    def _play_beep_async(self):
        if not self.beep_enabled:
            return
        threading.Thread(target=self._beep_thread_target, daemon=True).start()

    def _pause_on_anomaly_beep_loop(self):
        try:
            for _ in range(5):
                winsound.Beep(1200, 400)
                time.sleep(0.15)
        except Exception as e:
            print(f"Error playing pause-on-anomaly beep sequence: {e}")

    def _play_pause_on_anomaly_beep(self):
        threading.Thread(target=self._pause_on_anomaly_beep_loop, daemon=True).start()

    def _play_service_breaker_alarm(self):
        def _alarm():
            try:
                for _ in range(5):
                    winsound.Beep(1500, 400)
                    time.sleep(2)
            except Exception as e:
                print(f"Error playing service breaker alarm: {e}")
        threading.Thread(target=_alarm, daemon=True).start()

    def _play_danger_alarm(self):
        def _alarm():
            try:
                for _ in range(3):
                    winsound.Beep(1800, 2000)
                    time.sleep(0.2)
            except Exception as e:
                print(f"Error playing danger alarm: {e}")
        threading.Thread(target=_alarm, daemon=True).start()

    def _get_dangerous_yolo_hits(self, labels, class_ids):
        dangerous_set = getattr(self.detector, 'yolo_dangerous_classes', set()) or set()
        if not dangerous_set:
            return []
        hits = []
        for label in labels or []:
            key = str(label).strip().lower()
            if key and key in dangerous_set:
                hits.append(str(label).strip())
        for cls_id in class_ids or []:
            try:
                cls_key = str(int(cls_id))
            except (TypeError, ValueError):
                continue
            if cls_key in dangerous_set and cls_key not in hits:
                hits.append(cls_key)
        return hits

    def _get_capture_only_yolo_hits(self, labels, class_ids):
        capture_set = getattr(self.detector, 'yolo_capture_classes', set()) or set()
        if not capture_set:
            return []
        hits = []
        for label in labels or []:
            key = str(label).strip().lower()
            if key and key in capture_set:
                hits.append(str(label).strip())
        for cls_id in class_ids or []:
            try:
                cls_key = str(int(cls_id))
            except (TypeError, ValueError):
                continue
            if cls_key in capture_set and cls_key not in hits:
                hits.append(cls_key)
        return hits

    def _get_relay_yolo_hits(self, labels, class_ids, confidences):
        relay_set = getattr(self.detector, 'yolo_relay_classes', set()) or set()
        if not relay_set:
            return []
        # Ejector fires at a separate, usually stricter confidence than the
        # general YOLO Confidence slider (this camera's higher resolution
        # makes for noisier/harder-to-train detections, so the ejector is
        # kept from firing on a borderline-confidence box even if that same
        # box is confident enough to count as a normal anomaly elsewhere).
        relay_confidence = getattr(self.detector, 'yolo_relay_confidence', 0.0) or 0.0
        labels = list(labels or [])
        class_ids = list(class_ids or [])
        confidences = list(confidences or [])
        hits = []
        for idx, label in enumerate(labels):
            label_key = str(label).strip().lower()
            cls_id = class_ids[idx] if idx < len(class_ids) else None
            try:
                cls_key = str(int(cls_id))
            except (TypeError, ValueError):
                cls_key = None
            if not ((label_key and label_key in relay_set) or (cls_key and cls_key in relay_set)):
                continue
            conf = confidences[idx] if idx < len(confidences) else 0.0
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                conf = 0.0
            if conf < relay_confidence:
                continue
            hit_text = str(label).strip() or (cls_key or "")
            if hit_text and hit_text not in hits:
                hits.append(hit_text)
        return hits

    def _enqueue_labeled_capture(
        self,
        processed_frame,
        original_frame,
        hits,
        now_ts,
        capture_dir,
        original_dir,
        rate_limit_state,
        min_interval,
        source,
    ):
        for label in dict.fromkeys(hits):
            last_ts = rate_limit_state.get(label, 0.0)
            if (now_ts - last_ts) < min_interval:
                continue
            rate_limit_state[label] = now_ts
            safe_label = re.sub(r'[\\/:*?"<>|]+', '_', label).strip() or 'unknown'
            ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            fname = f"{safe_label}_{ts}.png"
            task = {
                "kind": "class_capture",
                "capture_dir": capture_dir,
                "original_dir": original_dir,
                "capture_path": os.path.join(capture_dir, fname),
                "original_path": os.path.join(original_dir, fname),
                "label": label,
                "source": source,
                "processed_frame": processed_frame,
                "original_frame": original_frame,
            }
            try:
                self._save_queue.put_nowait(task)
            except queue.Full:
                pass

    def _enqueue_class_capture(self, processed_frame, original_frame, hits, now_ts):
        """Save matched YOLO capture classes with annotated and original frames."""
        self._enqueue_labeled_capture(
            processed_frame,
            original_frame,
            hits,
            now_ts,
            os.path.join('output', 'yolo_captures'),
            os.path.join('output', 'yolo_captures_original'),
            self._class_capture_last_save_time,
            self.class_capture_min_interval,
            "YOLO capture class",
        )

    def _enqueue_relay_capture(self, processed_frame, original_frame, hits, now_ts):
        """Save the frame(s) that caused the air ejector to fire, labeled by class so
        the filename shows which detection triggered that shot."""
        self._enqueue_labeled_capture(
            processed_frame,
            original_frame,
            hits,
            now_ts,
            os.path.join('output', 'ejector_captures'),
            os.path.join('output', 'ejector_captures_original'),
            self._relay_capture_last_save_time,
            self.class_capture_min_interval,
            "Ejector trigger",
        )

    def _reset_service_breaker_state(self):
        self._consecutive_detection_events = 0
        self._service_breaker_fired = False

    def reset_service_breaker(self):
        self._reset_service_breaker_state()

    def reset_danger_alarm(self):
        self._danger_alarm_active = False

    def stop_save_worker(self):
        if hasattr(self, '_save_queue') and self._save_queue is not None:
            try:
                self._save_queue.put_nowait(None)
            except queue.Full:
                pass
        if hasattr(self, '_save_thread') and self._save_thread is not None and self._save_thread.is_alive():
            try:
                self._save_thread.join(timeout=1.0)
            except Exception as e:
                print(f"Error joining save thread: {e}")

    def _save_worker(self):
        while True:
            task = self._save_queue.get()
            if task is None:
                self._save_queue.task_done()
                break
            try:
                kind = task.get("kind")
                if kind == "detection":
                    det_dir = task["det_dir"]
                    ori_dir = task["ori_dir"]
                    det_path = task["det_path"]
                    ori_path = task["ori_path"]
                    processed_frame = task["processed_frame"]
                    original_frame = task["original_frame"]
                    fname = task["fname"]
                    notify = task["notify"]
                    emit_detection_saved = task.get("emit_detection_saved", False)
                    os.makedirs(det_dir, exist_ok=True)
                    os.makedirs(ori_dir, exist_ok=True)
                    cv2.imwrite(det_path, processed_frame)
                    cv2.imwrite(ori_path, original_frame)
                    abs_det_path = os.path.abspath(det_path)
                    self.last_saved_detection_path = abs_det_path
                    if notify:
                        self.status_update.emit(f"Anomaly saved as {fname}")
                    if emit_detection_saved:
                        self.detection_saved.emit(abs_det_path)
                elif kind == "class_capture":
                    capture_dir = task["capture_dir"]
                    original_dir = task["original_dir"]
                    capture_path = task["capture_path"]
                    original_path = task["original_path"]
                    processed_frame = task["processed_frame"]
                    original_frame = task["original_frame"]
                    label = task.get("label", "")
                    source = task.get("source", "YOLO capture class")
                    os.makedirs(capture_dir, exist_ok=True)
                    os.makedirs(original_dir, exist_ok=True)
                    cv2.imwrite(capture_path, processed_frame)
                    cv2.imwrite(original_path, original_frame)
                    print(f"[LOG {time.time():.2f}] {source} '{label}' saved: {os.path.abspath(capture_path)}")
                elif kind == "training":
                    ori_dir = task["ori_dir"]
                    ori_path = task["ori_path"]
                    original_frame = task["original_frame"]
                    base_name = task["base_name"]
                    notify = task["notify"]
                    os.makedirs(ori_dir, exist_ok=True)
                    cv2.imwrite(ori_path, original_frame)
                    if notify:
                        self.status_update.emit(f"Training sample saved as {base_name}")
                else:
                    pass
            finally:
                self._save_queue.task_done()

    def _save_detection_snapshot(self, processed_frame, original_frame, now_ts, idx=None, notify=True, label_text=None):
        idx = idx if idx is not None else self.anomaly_count
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        if label_text is None:
            label_text = getattr(self, "_last_detection_label_text", "")
        suffix = f" {label_text}" if label_text else ""
        fname = f"anomaly_{idx:05d}_{ts}{suffix}.png"
        det_dir = os.path.join('output', 'detections')
        ori_dir = os.path.join('output', 'original')
        os.makedirs(det_dir, exist_ok=True)
        os.makedirs(ori_dir, exist_ok=True)
        det_path = os.path.join(det_dir, fname)
        ori_path = os.path.join(ori_dir, fname)
        cv2.imwrite(det_path, processed_frame)
        cv2.imwrite(ori_path, original_frame)
        abs_det_path = os.path.abspath(det_path)
        self.last_saved_detection_path = abs_det_path
        self.last_save_time = now_ts
        if notify:
            self.status_update.emit(f"Anomaly saved as {fname}")
        return abs_det_path

    def _enqueue_detection_snapshot(self, processed_frame, original_frame, now_ts, idx=None, notify=True, emit_detection_saved=False, label_text=None):
        idx = idx if idx is not None else self.anomaly_count
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        if label_text is None:
            label_text = getattr(self, "_last_detection_label_text", "")
        suffix = f" {label_text}" if label_text else ""
        fname = f"anomaly_{idx:05d}_{ts}{suffix}.png"
        det_dir = os.path.join('output', 'detections')
        ori_dir = os.path.join('output', 'original')
        det_path = os.path.join(det_dir, fname)
        ori_path = os.path.join(ori_dir, fname)
        self.last_save_time = now_ts
        task = {
            "kind": "detection",
            "det_dir": det_dir,
            "ori_dir": ori_dir,
            "det_path": det_path,
            "ori_path": ori_path,
            "processed_frame": processed_frame,
            "original_frame": original_frame,
            "fname": fname,
            "notify": notify,
            "emit_detection_saved": emit_detection_saved,
        }
        try:
            self._save_queue.put_nowait(task)
        except queue.Full:
            return ""
        return os.path.abspath(det_path)

    def _sanitize_label_for_filename(self, text, max_len=120):
        cleaned = re.sub(r'[\\/:*?"<>|]+', ' ', str(text))
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        if len(cleaned) > max_len:
            cleaned = cleaned[:max_len].rstrip()
        return cleaned

    def _build_detection_label_text(self, yolo_labels, detection_sources):
        parts = []
        seen = set()
        def _add(item):
            label = str(item).strip()
            if not label:
                return
            key = label.lower()
            if key in seen:
                return
            seen.add(key)
            parts.append(label)
        for label in yolo_labels or []:
            _add(label)
        for source in detection_sources or []:
            if source == "Color":
                _add("Color")
            elif source == "Model":
                _add("Model")
            else:
                _add(source)
        return self._sanitize_label_for_filename(" ".join(parts))

    def _enqueue_training_sample(self, original_frame, base_name, notify=True):
        ori_dir = os.path.join('output', 'training_samples', 'original')
        ori_path = os.path.join(ori_dir, base_name)
        task = {
            "kind": "training",
            "ori_dir": ori_dir,
            "ori_path": ori_path,
            "original_frame": original_frame,
            "base_name": base_name,
            "notify": notify,
        }
        try:
            self._save_queue.put_nowait(task)
        except queue.Full:
            return False
        return True

    def _format_arduino_command(self, command, angle):
        if not command:
            return ""
        original_cmd = str(command)
        cmd = original_cmd.strip()
        if angle is None:
            return cmd
        try:
            angle_value = int(round(float(angle)))
        except (TypeError, ValueError):
            return cmd
        if "{angle}" in original_cmd:
            return cmd.replace("{angle}", str(angle_value))
        if "{ANGLE}" in original_cmd:
            return cmd.replace("{ANGLE}", str(angle_value))
        return cmd

    def _send_arduino_command(self, command, state_label=None, require_enabled=True, angle=None):
        if not command or self.arduino_manager is None:
            return False
        if require_enabled and not self.arduino_enabled:
            return False
        formatted_command = self._format_arduino_command(command, angle).strip()
        if not formatted_command:
            return False
        if not self.arduino_manager.is_connected():
            if require_enabled:
                self.status_update.emit("Arduino not connected.")
            return False
        try:
            self.arduino_manager.send_command(formatted_command)
        except Exception as err:
            self.status_update.emit(f"Arduino error: {err}")
            return False
        if state_label:
            self._arduino_last_signal = state_label
            self.arduino_state_changed.emit(state_label)
        return True

    def _send_arduino_trigger(self, require_enabled=True):
        sent = self._send_arduino_command(
            self.arduino_trigger_command,
            "trigger",
            require_enabled=require_enabled,
            angle=self.arduino_trigger_angle,
        )
        if sent:
            if require_enabled and self.arduino_enabled:
                self._arduino_last_trigger_time = time.time()
        return sent

    def _send_arduino_clear(self, require_enabled=True):
        self._cancel_arduino_trigger_timer()
        return self._send_arduino_command(
            self.arduino_clear_command,
            "clear",
            require_enabled=require_enabled,
            angle=self.arduino_clear_angle,
        )

    def _cancel_arduino_trigger_timer(self):
        timer = self._arduino_trigger_timer
        if timer is not None:
            try:
                if timer.is_alive():
                    timer.cancel()
            finally:
                self._arduino_trigger_timer = None

    def _delayed_arduino_trigger_fire(self):
        self._arduino_trigger_timer = None
        self._send_arduino_trigger(require_enabled=True)

    def _schedule_arduino_trigger(self):
        if not self.arduino_enabled:
            return
        delay = max(0.0, float(self.arduino_trigger_delay or 0.0))
        self._cancel_arduino_trigger_timer()
        if delay <= 0.0:
            self._send_arduino_trigger()
            return
        timer = threading.Timer(delay, self._delayed_arduino_trigger_fire)
        timer.daemon = True
        self._arduino_trigger_timer = timer
        timer.start()

    def _send_relay_command(self, command, state_label=None, require_enabled=True):
        if not command or self.arduino_manager is None:
            return False
        if require_enabled and not self.relay_enabled:
            return False
        formatted_command = str(command).strip()
        if not formatted_command:
            return False
        if not self.arduino_manager.is_connected():
            if require_enabled:
                self.status_update.emit("Arduino not connected.")
            return False
        try:
            self.arduino_manager.send_command(formatted_command)
        except Exception as err:
            self.status_update.emit(f"Arduino error: {err}")
            return False
        if state_label:
            self._relay_last_signal = state_label
            self.relay_state_changed.emit(state_label)
        return True

    def _send_relay_trigger(self, require_enabled=True):
        sent = self._send_relay_command(self.relay_trigger_command, "trigger", require_enabled=require_enabled)
        if sent:
            if require_enabled and self.relay_enabled:
                self._relay_last_trigger_time = time.time()
        return sent

    def _send_relay_clear(self, require_enabled=True):
        self._cancel_relay_trigger_timer()
        return self._send_relay_command(self.relay_clear_command, "clear", require_enabled=require_enabled)

    def _cancel_relay_trigger_timer(self):
        timer = self._relay_trigger_timer
        if timer is not None:
            try:
                if timer.is_alive():
                    timer.cancel()
            finally:
                self._relay_trigger_timer = None

    def _delayed_relay_trigger_fire(self):
        self._relay_trigger_timer = None
        self._send_relay_trigger(require_enabled=True)

    def _schedule_relay_trigger(self):
        if not self.relay_enabled:
            return
        delay = max(0.0, float(self.relay_trigger_delay or 0.0))
        self._cancel_relay_trigger_timer()
        if delay <= 0.0:
            self._send_relay_trigger()
            return
        timer = threading.Timer(delay, self._delayed_relay_trigger_fire)
        timer.daemon = True
        self._relay_trigger_timer = timer
        timer.start()

    @pyqtSlot(np.ndarray)
    def process_frame(self, cv_img):
        if self.is_busy:
            return
        self.is_busy = True
        try:
            self._process_frame_impl(cv_img)
        except Exception as err:
            message = f"Frame processing error: {err}"
            print(f"[WARN {time.time():.2f}] {message}")
            self.status_update.emit(message)
        finally:
            self.is_busy = False

    def _process_frame_impl(self, cv_img):
        if self._service_breaker_fired:
            return

        self._profile_frame_counter += 1
        frame_start = time.perf_counter()
        is_first_frame = not self.first_frame_processed
        if is_first_frame:
            print(f"[LOG {time.time():.2f}] Processing FIRST frame in DetectionWorker...")
            start_process_time = time.time()

        original_frame = cv_img.copy()
        detect_start = time.perf_counter()
        processed_frame, mse, is_anomaly_present, contours = self.detector.process_frame(cv_img, is_first_frame)
        detect_ms = (time.perf_counter() - detect_start) * 1000.0
        runtime_status = self.detector.consume_runtime_status_message()
        if runtime_status:
            self.status_update.emit(runtime_status)

        now_ts = time.time()
        # Reconstruction mode only collects training images: a detection is
        # saved and counted, but nothing downstream (servo, feeder, pause,
        # beep, breaker, auto-save popup) sees it as an anomaly.
        recon_detected = False
        if getattr(self.detector, 'mode', '') == 'recon':
            recon_detected = bool(is_anomaly_present)
            is_anomaly_present = False
            if recon_detected and (now_ts - self._recon_capture_last_save_time) >= self.class_capture_min_interval:
                self._recon_capture_last_save_time = now_ts
                # V24: Recon samples are still saved, but not counted.
                self._enqueue_labeled_capture(
                    processed_frame,
                    original_frame,
                    ['recon'],
                    now_ts,
                    os.path.join('output', 'recon_training'),
                    os.path.join('output', 'recon_training_original'),
                    {},
                    0.0,
                    "Recon training sample",
                )
        yolo_labels = list(getattr(self.detector, 'last_yolo_detections', []))
        try:
            self._update_line_count(
                list(getattr(self.detector, 'last_yolo_boxes', []) or []),
                int(processed_frame.shape[0]) if processed_frame is not None else 0,
                now_ts,
            )
        except Exception as err:
            print(f"[WARN] count line update failed: {err}")
        detection_sources = list(getattr(self.detector, 'last_detection_sources', []))
        yolo_ids = list(getattr(self.detector, 'last_yolo_class_ids', []))
        yolo_confs = list(getattr(self.detector, 'last_yolo_confidences', []))
        # Capture-only images are saved as soon as the class is seen (not gated).
        capture_only_hits = self._get_capture_only_yolo_hits(yolo_labels, yolo_ids)
        if self.action_gate_enabled and self.count_line_enabled:
            # V26: only boxes that reached the count line drive the machine.
            armed = list(getattr(self, '_line_det_past', []))
            if len(armed) == len(yolo_labels):
                had_yolo = bool(yolo_labels)
                yolo_labels = [v for v, a in zip(yolo_labels, armed) if a]
                yolo_ids = [v for v, a in zip(yolo_ids, armed) if a] if len(yolo_ids) == len(armed) else []
                yolo_confs = [v for v, a in zip(yolo_confs, armed) if a] if len(yolo_confs) == len(armed) else []
                # Late fallback: a dangerous object lost before reaching the line
                # still triggers the danger actions (and is counted once).
                for lost_label in list(getattr(self, '_line_lost_labels', [])):
                    if self._get_dangerous_yolo_hits([lost_label], []):
                        print(f"[LINE] {lost_label} lost before the line -> danger fallback")
                        yolo_labels.append(lost_label)
                        if len(yolo_ids) == len(yolo_labels) - 1:
                            yolo_ids.append(None)
                        if len(yolo_confs) == len(yolo_labels) - 1:
                            yolo_confs.append(1.0)
                        self.line_count_summary[lost_label] = self.line_count_summary.get(lost_label, 0) + 1
                        self.line_count_total += 1
                # A frame whose only anomaly was a YOLO box still before the line
                # is not an anomaly yet (Color/Recon anomalies are unchanged).
                if had_yolo and not yolo_labels and not detection_sources:
                    is_anomaly_present = False
        if capture_only_hits:
            self._enqueue_class_capture(processed_frame, original_frame, capture_only_hits, now_ts)
        relay_class_filter_active = bool(getattr(self.detector, 'yolo_relay_classes', set()))
        relay_hits = self._get_relay_yolo_hits(yolo_labels, yolo_ids, yolo_confs) if relay_class_filter_active else []
        relay_class_ok = bool(relay_hits) if relay_class_filter_active else True
        label_text = self._build_detection_label_text(yolo_labels, detection_sources)
        self._last_detection_label_text = label_text
        dangerous_hits = self._get_dangerous_yolo_hits(yolo_labels, yolo_ids)
        dangerous_hit = bool(dangerous_hits)
        if not dangerous_hit and self._danger_alarm_active:
            self._danger_alarm_active = False
        danger_event_started = dangerous_hit and not self._danger_alarm_active
        # The servo only ever acts on dangerous YOLO classes.
        servo_detection_active = bool(dangerous_hit)
        is_new_anomaly_found = False

        is_anomaly = is_anomaly_present
        if is_anomaly:
            is_new_anomaly_found = True

        if dangerous_hit:
            is_anomaly = True
            is_new_anomaly_found = True

        # "Stop feeder on anomaly" is used to collect training samples, so any
        # YOLO box on screen counts here — including classes only listed under
        # Capture or Air Ejector, which never count as an anomaly otherwise.
        if self.stop_feeder_on_detect and yolo_labels:
            is_anomaly = True
            is_new_anomaly_found = True

        if servo_detection_active:
            self._last_anomaly_seen_time = now_ts

        if is_anomaly_present:
            self._consecutive_detection_events += 1
        else:
            self._consecutive_detection_events = 0

        should_trip_breaker = (
            self.service_breaker_enabled
            and not self._service_breaker_fired
            and self._consecutive_detection_events >= self.service_breaker_limit
        )


        if is_first_frame:
            end_process_time = time.time()
            print(f"[LOG {end_process_time:.2f}] FIRST frame processed. Took {end_process_time - start_process_time:.4f} seconds.")
            self.first_frame_processed = True

        if danger_event_started:
            self._danger_alarm_active = True
            self.send_arduino_feed_off()
            self._play_danger_alarm()
            message = "Dangerous YOLO class detected"
            if dangerous_hits:
                message = f"{message}: {', '.join(dangerous_hits)}"
            self.dangerous_detection_triggered.emit(message)

        general_pause_triggered = False
        if is_new_anomaly_found:
            # V24: only YOLO detections are counted (Detections counter and summary).
            # Color / Recon boxes still draw, beep, save and pause as before, but
            # are not counted, so the summary reflects YOLO classes only.
            if yolo_labels:
                self.anomaly_count += 1
                self._record_detection_summary(yolo_labels, [])
            self._play_beep_async()
            if self.stop_feeder_on_detect and not dangerous_hit:
                general_pause_triggered = True
                self.send_arduino_feed_off()
                self._play_pause_on_anomaly_beep()
                self.pause_detection_requested.emit()
        recon_mode = getattr(self.detector, 'mode', '') == 'recon'
        if recon_mode:
            # Reconstruction mode never moves the servo, not even to auto-clear.
            self._cancel_arduino_trigger_timer()
        elif (
            self.arduino_enabled
            and is_new_anomaly_found
            and servo_detection_active
            and self._arduino_last_signal != "trigger"
            and self._arduino_trigger_timer is None
        ):
            self._schedule_arduino_trigger()
        elif self.arduino_enabled and self.arduino_clear_enabled and not servo_detection_active:
            if self._arduino_last_signal == "trigger" and self._arduino_last_trigger_time > 0:
                last_active_ts = max(self._arduino_last_trigger_time, self._last_anomaly_seen_time)
                if now_ts - last_active_ts >= self.arduino_clear_delay:
                    self._send_arduino_clear()

        # The ejector decides on its own, independent of Servo/Color/Recon:
        # it only cares whether one of the listed YOLO classes showed up this
        # frame. Blank list = disabled (never fires), matching the "blank =
        # none" convention used by Dangerous/Capture Classes.
        #
        # One deliberate exception: a dangerous-class hit, or an unrelated
        # anomaly that pauses detection via "Stop feeder on anomaly", always
        # wins over the ejector, even on the very same frame that triggers
        # it. Both pause detection, and no more frames get processed while
        # paused, so nothing would normally re-issue a clear command until
        # resume — an unknown object (e.g. a stray screw) pausing detection
        # while an unrelated Ejector-class object happens to also be in
        # frame would otherwise leave the ejector stuck firing air for the
        # entire pause. Forcing it off here (on the worker thread,
        # synchronously) guarantees the ejector stays idle through any such
        # pause instead of depending on the cross-thread pause signal
        # winning a race against this same frame's relay trigger.
        relay_detection_active = relay_class_ok if relay_class_filter_active else False
        if relay_detection_active:
            self._relay_last_anomaly_seen_time = now_ts
        if dangerous_hit or general_pause_triggered:
            if self._relay_last_signal == "trigger" or self._relay_trigger_timer is not None:
                self._send_relay_clear()
        elif (
            self.relay_enabled
            and relay_detection_active
            and self._relay_last_signal != "trigger"
            and self._relay_trigger_timer is None
        ):
            if relay_hits:
                self._enqueue_relay_capture(processed_frame, original_frame, relay_hits, now_ts)
                # An ejector-class object is a foreign object too, so it counts
                # as a detection. Skip if this frame was already counted as a
                # normal anomaly above, to avoid double counting.
                if not is_new_anomaly_found:
                    self.anomaly_count += 1
                    self._record_detection_summary(relay_hits, [])
                    self._play_beep_async()
            self._schedule_relay_trigger()
        elif self.relay_enabled and self.relay_clear_enabled and not relay_detection_active:
            if self._relay_last_signal == "trigger" and self._relay_last_trigger_time > 0:
                last_active_ts = max(self._relay_last_trigger_time, self._relay_last_anomaly_seen_time)
                if now_ts - last_active_ts >= self.relay_clear_delay:
                    self._send_relay_clear()

        should_auto_save = self.auto_save and is_anomaly_present
        save_due = (now_ts - self.last_save_time) >= self.auto_save_min_interval
        emit_popup_snapshot = self.stop_feeder_on_detect or danger_event_started
        save_ms = 0.0
        if should_auto_save and (is_new_anomaly_found or save_due):
            save_start = time.perf_counter()
            saved_path = self._enqueue_detection_snapshot(
                processed_frame,
                original_frame,
                now_ts,
                idx=self.anomaly_count,
                notify=True,
                emit_detection_saved=emit_popup_snapshot,
                label_text=label_text,
            )
            save_ms = (time.perf_counter() - save_start) * 1000.0
        elif danger_event_started or general_pause_triggered:
            # Danger and "Stop feeder on anomaly" stops always save a snapshot, even with auto-save off.
            save_start = time.perf_counter()
            self._enqueue_detection_snapshot(
                processed_frame,
                original_frame,
                now_ts,
                idx=self.anomaly_count,
                notify=True,
                emit_detection_saved=True,
                label_text=label_text,
            )
            save_ms = (time.perf_counter() - save_start) * 1000.0

        if should_trip_breaker:
            self._service_breaker_fired = True
            trip_path = self.last_saved_detection_path if self.auto_save else ""
            if not trip_path or not os.path.exists(trip_path):
                trip_path = self._save_detection_snapshot(
                    processed_frame,
                    original_frame,
                    now_ts,
                    idx=self.anomaly_count,
                    notify=not self.auto_save,
                    label_text=label_text,
                )
            self.send_arduino_feed_off()
            self._play_service_breaker_alarm()
            self.service_breaker_triggered.emit(trip_path or "")
            return

        can_random_save = (
            self.random_save_enabled
            and not is_anomaly_present  # only keep clean frames for training
            and not recon_detected
            and (now_ts - self.last_random_save_time) >= self.random_save_min_interval
        )
        if can_random_save:
            if random.random() < self.random_save_probability:
                rand_save_start = time.perf_counter()
                ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
                rand_suffix = random.randint(0, 9999)
                base_name = f"train_{ts}_{rand_suffix:04d}.png"
                self._enqueue_training_sample(original_frame, base_name, notify=True)
                self.last_random_save_time = now_ts
                save_ms += (time.perf_counter() - rand_save_start) * 1000.0

        total_ms = (time.perf_counter() - frame_start) * 1000.0
        if self._profile_frame_counter % max(1, int(self.profile_interval)) == 0:
            yolo_infer_ms = float(getattr(self.detector, '_last_yolo_infer_ms', 0.0))
            yolo_draw_ms = float(getattr(self.detector, '_last_yolo_draw_ms', 0.0))
            yolo_count = int(getattr(self.detector, '_last_yolo_count', 0))
            color_ms = float(getattr(self.detector, '_last_color_ms', 0.0))
            print(
                f"[PERF] total={total_ms:.2f}ms "
                f"detect={detect_ms:.2f}ms "
                f"color={color_ms:.2f}ms "
                f"yolo_infer={yolo_infer_ms:.2f}ms "
                f"yolo_draw={yolo_draw_ms:.2f}ms "
                f"yolo_count={yolo_count} "
                f"save={save_ms:.2f}ms"
            )
        if total_ms >= float(self.profile_threshold_ms):
            yolo_infer_ms = float(getattr(self.detector, '_last_yolo_infer_ms', 0.0))
            yolo_draw_ms = float(getattr(self.detector, '_last_yolo_draw_ms', 0.0))
            yolo_count = int(getattr(self.detector, '_last_yolo_count', 0))
            color_ms = float(getattr(self.detector, '_last_color_ms', 0.0))
            print(
                f"[PERF][SLOW] total={total_ms:.2f}ms "
                f"detect={detect_ms:.2f}ms "
                f"color={color_ms:.2f}ms "
                f"yolo_infer={yolo_infer_ms:.2f}ms "
                f"yolo_draw={yolo_draw_ms:.2f}ms "
                f"yolo_count={yolo_count} "
                f"save={save_ms:.2f}ms"
            )

        self._draw_count_line(processed_frame)
        self.result_ready.emit(processed_frame, original_frame, mse, is_anomaly, self.anomaly_count)

    def preview_detection(self, cv_img):
        original_frame = cv_img.copy()
        processed_frame, mse, is_anomaly_present, contours = self.detector.process_frame(cv_img, False)
        detection_count = len(contours) if contours is not None else 0
        is_anomaly = bool(is_anomaly_present)
        return processed_frame, original_frame, mse, is_anomaly, detection_count

    def _update_line_count(self, yolo_boxes, frame_h, now_ts):
        """V25/V26: link YOLO boxes between frames and handle the count line.

        Each box centre is linked to the nearest point from the previous frames
        (within count_match_max_dx / _dy; unmatched points are kept for
        count_track_max_age seconds to cover missed frames).

        Results:
        - self._line_det_past[i]: True if box i (same order as yolo_boxes) has
          reached the line, i.e. it may drive the machine (V26 action gate).
        - An object is counted once, when it reaches the line: either a link
          crosses the line, or it is first seen just past the line (within
          count_match_max_dy of it). Class = label with the highest summed
          confidence over that object's frames.
        - self._line_lost_labels: labels of objects that were seen before the
          line, never reached it, and have now been lost (no match for longer
          than count_track_max_age). The worker uses these as a late fallback
          for dangerous classes so they are never silently skipped.
        """
        boxes = list(yolo_boxes or [])
        self._line_det_past = [False] * len(boxes)
        self._line_lost_labels = []
        if not self.count_line_enabled or frame_h <= 0:
            self._line_points = []
            self._line_det_past = [True] * len(boxes)
            return
        line_y = float(frame_h) * float(self.count_line_ratio)
        flow_down = bool(getattr(self, 'count_flow_down', True))

        def is_past(y):
            return y >= line_y if flow_down else y <= line_y

        max_dx = float(self.count_match_max_dx)
        max_dy = float(self.count_match_max_dy)
        max_age = float(self.count_track_max_age)
        # After a pause (danger stop, Stop feeder, Stop/Start) the old points are
        # stale: drop them without the lost-object fallback, otherwise an object
        # that is simply still lying on the stopped rail would fire again.
        last_ts = getattr(self, '_line_last_ts', None)
        self._line_last_ts = now_ts
        if last_ts is None or now_ts - last_ts > 1.0:
            self._line_points = []
        prev = []
        for p in self._line_points:
            if now_ts - p['t'] <= max_age:
                prev.append(p)
            elif not p['counted'] and not p['past']:
                # Seen before the line, lost before reaching it.
                self._line_lost_labels.append(max(p['votes'], key=p['votes'].get))
        used = set()
        new_points = []
        order = sorted(range(len(boxes)), key=lambda i: -float(boxes[i][2] or 0.0))
        for idx in order:
            bbox, label, conf = boxes[idx]
            try:
                x1, y1, x2, y2 = [float(v) for v in bbox]
            except (TypeError, ValueError):
                self._line_det_past[idx] = True
                continue
            conf = float(conf or 0.0)
            label = str(label).strip() or "YOLO"
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            past = is_past(cy)
            self._line_det_past[idx] = past
            best_i = None
            best_d = None
            for i, p in enumerate(prev):
                if i in used:
                    continue
                dx = abs(cx - p['cx'])
                dy = abs(cy - p['cy'])
                if dx > max_dx or dy > max_dy:
                    continue
                d = dx * dx + dy * dy
                if best_d is None or d < best_d:
                    best_i, best_d = i, d
            votes = {label: conf}
            counted = False
            if best_i is not None:
                used.add(best_i)
                p = prev[best_i]
                votes = dict(p['votes'])
                votes[label] = votes.get(label, 0.0) + conf
                counted = p['counted']
                reached = past and not p['past']
            else:
                # New object: count it only if it appears just past the line
                # (it crossed while not detected); farther away it is most
                # likely an object that was already counted and then lost.
                reached = past and abs(cy - line_y) <= max_dy
            if reached and not counted:
                cls = max(votes, key=votes.get)
                self.line_count_summary[cls] = self.line_count_summary.get(cls, 0) + 1
                self.line_count_total += 1
                counted = True
            if past:
                # Past the line: never count this object again.
                counted = True
            new_points.append({'cx': cx, 'cy': cy, 't': now_ts, 'counted': counted,
                               'past': past, 'votes': votes})
        # Points not seen this frame are kept briefly in case the object was missed.
        self._line_points = new_points + [p for i, p in enumerate(prev) if i not in used]

    def _draw_count_line(self, frame):
        if not self.count_line_enabled or frame is None:
            return
        try:
            h, w = frame.shape[:2]
            y = int(h * float(self.count_line_ratio))
            cv2.line(frame, (0, y), (w - 1, y), (255, 0, 0), 2)
            gate = ' (action line)' if self.action_gate_enabled else ''
            cv2.putText(frame, f'Line count: {self.line_count_total}{gate}', (10, max(25, y - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 2)
        except Exception:
            pass

    def _record_detection_summary(self, yolo_labels, detection_sources):
        recorded = False
        if yolo_labels:
            for label in yolo_labels:
                key = str(label).strip() or "YOLO"
                self.detection_summary[key] = self.detection_summary.get(key, 0) + 1
            recorded = True
        if detection_sources:
            for source in detection_sources:
                if source == "Color":
                    key = "Anomaly (Color)"
                elif source == "Model":
                    key = "Anomaly (Model)"
                else:
                    key = f"Anomaly ({source})"
                self.detection_summary[key] = self.detection_summary.get(key, 0) + 1
            recorded = True
        if recorded:
            return
        mode = getattr(self.detector, 'mode', 'unknown')
        if mode == 'color':
            key = "Anomaly (Color)"
        elif mode == 'hybrid':
            key = "Anomaly (Hybrid)"
        else:
            key = "Anomaly (Model)"
        self.detection_summary[key] = self.detection_summary.get(key, 0) + 1

    def get_detection_summary_text(self):
        total = int(self.anomaly_count or 0)
        if total <= 0:
            return "สรุปการตรวจจับ\nไม่พบสิ่งผิดปกติ"
        line_total = int(getattr(self, 'line_count_total', 0) or 0)
        lines = ["สรุปการตรวจจับ (นับเฉพาะ YOLO, ไม่รวม Color/Recon)", ""]
        lines.append(f"นับตอนข้ามเส้น (จำนวนชิ้น): {line_total}")
        for key, count in sorted((getattr(self, 'line_count_summary', {}) or {}).items(), key=lambda item: (-item[1], item[0])):
            lines.append(f"- {key}: {count}")
        lines.append("")
        lines.append(f"นับทุกเฟรม (จำนวนเฟรมที่เห็น): {total}")
        if self.detection_summary:
            lines.append("รายการ:")
            for key, count in sorted(self.detection_summary.items(), key=lambda item: (-item[1], item[0])):
                lines.append(f"- {key}: {count}")
        else:
            lines.append("รายการ: ไม่มีรายละเอียด")
        return "\n".join(lines)

    @pyqtSlot(bool)
    def set_beep_enabled(self, status):
        self.beep_enabled = status
    @pyqtSlot(bool)
    def set_auto_save(self, status):
        self.auto_save = status
    @pyqtSlot(bool)
    def set_random_save_enabled(self, status):
        self.random_save_enabled = status
        if not status:
            self.last_random_save_time = 0
    @pyqtSlot(object)
    def set_arduino_manager(self, manager):
        self.arduino_manager = manager

    @pyqtSlot(bool, str, str, bool, float, float, object, object)
    def configure_arduino(
        self,
        enabled,
        trigger_command,
        clear_command,
        clear_enabled,
        clear_delay,
        trigger_delay,
        trigger_angle,
        clear_angle,
    ):
        self.arduino_enabled = bool(enabled)
        self.arduino_trigger_command = (trigger_command or "").strip()
        self.arduino_clear_command = (clear_command or "").strip()
        self.arduino_clear_enabled = bool(clear_enabled)
        try:
            delay = float(clear_delay)
        except (TypeError, ValueError):
            delay = 0.0
        self.arduino_clear_delay = max(0.0, delay)
        try:
            trig_delay = float(trigger_delay)
        except (TypeError, ValueError):
            trig_delay = 0.0
        self.arduino_trigger_delay = max(0.0, trig_delay)
        def _coerce_angle(value):
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                return None
            return max(0, min(180, int(round(numeric))))
        self.arduino_trigger_angle = _coerce_angle(trigger_angle)
        self.arduino_clear_angle = _coerce_angle(clear_angle)
        if not self.arduino_enabled:
            self._cancel_arduino_trigger_timer()

    @pyqtSlot(bool, str, str, bool, float, float)
    def configure_relay(
        self,
        enabled,
        trigger_command,
        clear_command,
        clear_enabled,
        clear_delay,
        trigger_delay,
    ):
        self.relay_enabled = bool(enabled)
        self.relay_trigger_command = (trigger_command or "").strip()
        self.relay_clear_command = (clear_command or "").strip()
        self.relay_clear_enabled = bool(clear_enabled)
        try:
            delay = float(clear_delay)
        except (TypeError, ValueError):
            delay = 0.0
        self.relay_clear_delay = max(0.0, delay)
        try:
            trig_delay = float(trigger_delay)
        except (TypeError, ValueError):
            trig_delay = 0.0
        self.relay_trigger_delay = max(0.0, trig_delay)
        if not self.relay_enabled:
            self._cancel_relay_trigger_timer()

    @pyqtSlot()
    def send_arduino_trigger_test(self):
        self._send_arduino_trigger(require_enabled=False)

    @pyqtSlot()
    def send_arduino_clear_now(self):
        self._send_arduino_clear(require_enabled=False)

    @pyqtSlot()
    def send_relay_trigger_test(self):
        self._send_relay_trigger(require_enabled=False)

    @pyqtSlot()
    def send_relay_clear_now(self):
        self._send_relay_clear(require_enabled=False)

    @pyqtSlot()
    def send_arduino_feed_on(self):
        if self._send_arduino_command("FEEDON", require_enabled=False):
            self._arduino_last_feeder_signal = "ON"
            self.feeder_state_changed.emit("ON")

    @pyqtSlot()
    def send_arduino_feed_off(self):
        if self._send_arduino_command("FEEDOFF", require_enabled=False):
            self._arduino_last_feeder_signal = "OFF"
            self.feeder_state_changed.emit("OFF")

    @pyqtSlot()
    def send_arduino_fan_on(self):
        if self._send_arduino_command("FANON", require_enabled=False):
            self._arduino_last_fan_signal = "ON"
            self.fan_state_changed.emit("ON")

    @pyqtSlot()
    def send_arduino_fan_off(self):
        if self._send_arduino_command("FANOFF", require_enabled=False):
            self._arduino_last_fan_signal = "OFF"
            self.fan_state_changed.emit("OFF")

    @pyqtSlot(bool)
    def set_stop_feeder_on_detect(self, status):
        self.stop_feeder_on_detect = bool(status)
    @pyqtSlot(bool)
    def set_service_breaker_enabled(self, status):
        self.service_breaker_enabled = bool(status)
        if not self.service_breaker_enabled:
            self._reset_service_breaker_state()

    def set_capture_interval(self, value):
        """Cooldown (seconds) per class label shared by YOLO Capture Classes
        and the ejector-trigger capture; see class_capture_min_interval."""
        try:
            interval = float(value)
        except (TypeError, ValueError):
            return
        self.class_capture_min_interval = max(0.0, interval)

    def reset_counter(self, force_clear=False):
        self.anomaly_count = 0
        self.detection_summary = {}
        self.line_count_total = 0
        self.line_count_summary = {}
        self._line_points = []
        self._line_det_past = []
        self._line_lost_labels = []
        self.first_frame_processed = False
        self._reset_service_breaker_state()
        self.detector.first_inference = True
        self._last_anomaly_seen_time = 0.0
        self._relay_last_anomaly_seen_time = 0.0
        self._danger_alarm_active = False
        if hasattr(self.detector, 'last_yolo_detections'):
            self.detector.last_yolo_boxes = []
            self.detector.last_yolo_detections = []
        if hasattr(self.detector, 'last_yolo_class_ids'):
            self.detector.last_yolo_class_ids = []
        if hasattr(self.detector, 'last_yolo_confidences'):
            self.detector.last_yolo_confidences = []
        if hasattr(self.detector, 'last_detection_sources'):
            self.detector.last_detection_sources = []
        self._cancel_arduino_trigger_timer()
        # Only close the arm if it was actually left open by a danger trigger,
        # so Start Detection doesn't move the servo on its own.
        recon_mode = getattr(self.detector, 'mode', '') == 'recon'
        if (
            self.arduino_enabled
            and (self.arduino_clear_enabled or force_clear)
            and not recon_mode
            and self._arduino_last_signal == "trigger"
        ):
            self._send_arduino_clear()
        self._cancel_relay_trigger_timer()
        if self.relay_enabled and (self.relay_clear_enabled or force_clear):
            self._send_relay_clear()

class ClickableLabel(QLabel):
    clicked = pyqtSignal(int, int)
    wheel = pyqtSignal(int)
    pan = pyqtSignal(int, int)

    def __init__(self, main_window, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.main_window = main_window
        self._panning = False
        self._pan_start_pos = QPoint()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            if self.main_window.zoom_level > 1.0:
                self._panning = True
                self._pan_start_pos = event.pos()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                event.accept()
            else:
                pos = event.position() if hasattr(event, "position") else event.pos()
                point = pos.toPoint() if hasattr(pos, "toPoint") else QPoint(int(pos.x()), int(pos.y()))
                self.clicked.emit(point.x(), point.y())
                super().mousePressEvent(event)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning:
            delta = event.pos() - self._pan_start_pos
            self.pan.emit(delta.x(), delta.y())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        self.wheel.emit(delta)
        event.accept()


class DelaySpinBox(QDoubleSpinBox):
    """Internal spinbox with hidden native buttons."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.setAccelerated(True)
        self.setKeyboardTracking(False)
        self.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)


class DelayControl(QWidget):
    """Compound control with a numeric entry and explicit +/- buttons."""

    valueChanged = pyqtSignal(float)

    def __init__(self, minimum=0.0, maximum=30.0, step=0.1, value=0.0, decimals=1, parent=None):
        super().__init__(parent)
        self._spin = DelaySpinBox(self)
        self._spin.setRange(minimum, maximum)
        self._spin.setDecimals(decimals)
        self._spin.setSingleStep(step)
        self._spin.setValue(value)
        self._spin.valueChanged.connect(self._on_value_changed)

        self._minus_btn = QPushButton('-')
        self._minus_btn.setFixedWidth(26)
        self._minus_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._minus_btn.clicked.connect(self._spin.stepDown)

        self._plus_btn = QPushButton('+')
        self._plus_btn.setFixedWidth(26)
        self._plus_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._plus_btn.clicked.connect(self._spin.stepUp)

        for btn in (self._minus_btn, self._plus_btn):
            btn.setProperty("class", "delay-button")
            btn.setAutoDefault(False)
            btn.setDefault(False)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self._spin)
        layout.addWidget(self._minus_btn)
        layout.addWidget(self._plus_btn)

    def _on_value_changed(self, new_value):
        self.valueChanged.emit(new_value)

    def value(self):
        return self._spin.value()

    def setValue(self, value):
        self._spin.setValue(value)

    def setRange(self, minimum, maximum):
        self._spin.setRange(minimum, maximum)

    def setDecimals(self, decimals):
        self._spin.setDecimals(decimals)

    def setSingleStep(self, step):
        self._spin.setSingleStep(step)

    def blockSignals(self, block):
        return self._spin.blockSignals(block)

    def setEnabled(self, enabled):
        self._spin.setEnabled(enabled)
        self._minus_btn.setEnabled(enabled)
        self._plus_btn.setEnabled(enabled)

    def setToolTip(self, text):
        self._spin.setToolTip(text)
        self._minus_btn.setToolTip(text)
        self._plus_btn.setToolTip(text)

    def setSuffix(self, suffix):
        self._spin.setSuffix(suffix)

    def setFocusPolicy(self, policy):
        self._spin.setFocusPolicy(policy)

    def setMinimum(self, minimum):
        self._spin.setMinimum(minimum)

    def setMaximum(self, maximum):
        self._spin.setMaximum(maximum)

    def keyboardTracking(self):
        return self._spin.keyboardTracking()

    def setKeyboardTracking(self, tracking):
        self._spin.setKeyboardTracking(tracking)


class TrainingWorker(QObject):
    progress = pyqtSignal(str)
    progress_percent = pyqtSignal(int)
    error = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, scripts, working_dir):
        super().__init__()
        self.scripts = scripts
        self.working_dir = working_dir
        self._epoch_pattern = re.compile(r"Epoch\s*\[\s*(\d+)\s*/\s*(\d+)\s*\]")

    def _emit_progress_line(self, line):
        self.progress.emit(line)
        print(line)
        match = self._epoch_pattern.search(line)
        if match:
            current = int(match.group(1))
            total = int(match.group(2)) if match.group(2) != '0' else 0
            if total > 0:
                percent = int(max(0, min(100, round(current * 100 / total))))
                self.progress_percent.emit(percent)

    def _run_training_script(self, script_path):
        env = os.environ.copy()
        env.setdefault('PYTHONUNBUFFERED', '1')
        process = subprocess.Popen(
            [sys.executable, script_path],
            cwd=self.working_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
            env=env,
        )
        try:
            if process.stdout is not None:
                for raw_line in process.stdout:
                    line = raw_line.rstrip()
                    if line:
                        self._emit_progress_line(line)
            return_code = process.wait()
        finally:
            if process.stdout is not None:
                process.stdout.close()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, [sys.executable, script_path])

    @pyqtSlot()
    def run(self):
        current_script = ''
        try:
            for description, script_path in self.scripts:
                if not os.path.isabs(script_path):
                    script_path = os.path.join(self.working_dir, script_path)
                current_script = script_path
                if not os.path.exists(script_path):
                    raise FileNotFoundError(f'Script not found: {script_path}')
                display_name = os.path.basename(script_path)
                message = f'Running {description} ({display_name})...'
                self.progress.emit(message)
                print(message)
                if display_name == 'train.py':
                    self.progress_percent.emit(0)
                    self._run_training_script(script_path)
                    self.progress_percent.emit(100)
                else:
                    subprocess.run([sys.executable, script_path], cwd=self.working_dir, check=True)
                done_message = f'Finished {description}.'
                self.progress.emit(done_message)
                print(done_message)
        except subprocess.CalledProcessError as err:
            script_name = os.path.basename(current_script) if current_script else 'script'
            error_message = f'Error while running {script_name} (exit code {err.returncode}).'
            self.error.emit(error_message)
            print(error_message)
        except Exception as exc:
            error_message = f'Training pipeline failed: {exc}'
            self.error.emit(error_message)
            print(error_message)
        else:
            self.finished.emit()


class VideoWindow(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.setWindowTitle('Live Feed')
        self.resize(960, 720)
        self.setStyleSheet('background-color:#000;')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.video_label = ClickableLabel(main_window, "Press 'Start Detection' or 'Test Image' to begin")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        layout.addWidget(self.video_label)


class MonitorWindow(QWidget):
    def __init__(self, main_window):
        super().__init__()
        self.main_window = main_window
        self.setWindowTitle('Monitor Live View')
        self.resize(640, 480)
        self.setStyleSheet('background-color:#000;')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.video_label = QLabel("Press 'Start Monitor' to begin")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.video_label.setStyleSheet('background-color:#000; color:#f0f0f0;')
        layout.addWidget(self.video_label)

    def closeEvent(self, event):
        if self.main_window is not None:
            self.main_window._stop_monitor(notify=False)
        event.accept()


class MainWindow(QMainWindow):
    detection_frame_ready = pyqtSignal(np.ndarray)

    def __init__(self):
        super().__init__()
        self.setWindowTitle('Live Anomaly Detection GUI (Hybrid OR + Folder Clear)')
        self.setGeometry(100,100,1200,800)
        self.detector = AnomalyDetector()
        self.arduino_manager = ArduinoManager()
        self.project_root = os.path.abspath(os.path.dirname(__file__))
        self.training_thread = None
        self.training_worker = None
        self.is_detection_running = False
        self.is_paused = False
        self.current_frame = None
        self.last_tested_image = None
        self.frame_count = 0
        self.start_time = 0
        self.fps = 0.0
        self.detection_timer_start = None
        self.detection_elapsed_total = 0.0
        self._last_pixmap_size = (0, 0)
        self._last_paused_live_display_time = 0.0
        self.focus_measure = 0.0
        self.show_video_labels = True
        self.zoom_level = 1.0
        self.pan_offset = QPoint(0, 0)
        self._detection_popup = None
        self._detection_popup_image_label = None
        self._detection_popup_path_label = None
        self._summary_dialog = None
        self._summary_text_edit = None
        self._danger_delayed_snapshot_pending = False
        self.danger_fan_start_delay_ms = 3000
        self.danger_fan_clear_ms = 10000
        self.danger_ejector_delay_ms = 3000
        self.danger_ejector_blast_ms = 500
        self.danger_feeder_resume_delay_ms = 5000
        self._danger_clear_sequence_id = 0
        self._danger_clear_sequence_active = False
        self._sample_state = {
            'primary': {'pending': None, 'timestamp': 0.0, 'first': None, 'second': None, 'combined': None},
            'secondary': {'pending': None, 'timestamp': 0.0, 'first': None, 'second': None, 'combined': None},
            'tertiary': {'pending': None, 'timestamp': 0.0, 'first': None, 'second': None, 'combined': None},
        }
        self._current_sample_target = 'primary'
        self.hsv_target_locked = False
        self.center_marker_enabled = True
        self.video_window = VideoWindow(self)
        self.monitor_window = MonitorWindow(self)
        self.monitor_video_thread = None
        self.is_monitor_running = False
        self.monitor_resolution = (1280, 720)
        self.monitor_fps_limit = 30
        self.monitor_exposure_value = 0
        self.monitor_preferred_fourcc = 'MJPG'
        self.monitor_active_fourcc_text = self.monitor_preferred_fourcc
        self.video_window.video_label.clicked.connect(self._handle_video_click)
        self.video_window.video_label.wheel.connect(self._handle_zoom)
        self.video_window.video_label.pan.connect(self._handle_pan)
        self.central_widget = QWidget(); self.main_layout = QVBoxLayout(self.central_widget); self.setCentralWidget(self.central_widget)
        self.main_layout.setContentsMargins(12, 8, 12, 12)
        self.main_layout.setSpacing(8)
        self._create_video_display(); self._create_controls(); self._create_status_bar(); self._setup_detection_thread()
        self.setStyleSheet(DARK_THEME_STYLESHEET)
        self._load_settings()

    def _format_duration(self, seconds):
        total_seconds = max(0, int(seconds))
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _get_detection_elapsed_seconds(self):
        elapsed = float(self.detection_elapsed_total or 0.0)
        if self.is_detection_running and not self.is_paused and self.detection_timer_start:
            elapsed += time.time() - self.detection_timer_start
        return elapsed

    def _setup_detection_thread(self):
        self.detection_thread = QThread()
        self.detection_worker = DetectionWorker(self.detector)
        self.detection_worker.moveToThread(self.detection_thread)
        self.detection_worker.result_ready.connect(self.display_processed_frame)
        self.detection_worker.status_update.connect(lambda msg: self.status_bar.showMessage(msg, 3000))
        self.detection_worker.arduino_state_changed.connect(self._handle_servo_state_changed)
        self.detection_worker.feeder_state_changed.connect(self._handle_feeder_state_changed)
        self.detection_worker.fan_state_changed.connect(self._handle_fan_state_changed)
        self.detection_worker.relay_state_changed.connect(self._handle_relay_state_changed)
        self.detection_worker.detection_saved.connect(self._handle_stop_feed_detection_popup)
        self.detection_worker.service_breaker_triggered.connect(self._handle_service_breaker_trigger)
        self.detection_worker.pause_detection_requested.connect(self._handle_pause_detection_request)
        self.detection_worker.dangerous_detection_triggered.connect(self._handle_dangerous_detection)
        self.detection_frame_ready.connect(self.detection_worker.process_frame)
        if hasattr(self, 'service_breaker_check'):
            self.service_breaker_check.toggled.connect(self.detection_worker.set_service_breaker_enabled)
        self.auto_save_check.toggled.connect(self.detection_worker.set_auto_save)
        if hasattr(self, 'stop_feed_on_detect_check'):
            self.stop_feed_on_detect_check.toggled.connect(self.detection_worker.set_stop_feeder_on_detect)
        self.detection_thread.start()
        self.detection_worker.set_arduino_manager(self.arduino_manager)
        self.detection_worker.set_beep_enabled(self.beep_check.isChecked())
        if hasattr(self, 'stop_feed_on_detect_check'):
            self.detection_worker.set_stop_feeder_on_detect(self.stop_feed_on_detect_check.isChecked())
        if hasattr(self, 'service_breaker_check'):
            self.detection_worker.set_service_breaker_enabled(self.service_breaker_check.isChecked())
        self._update_random_save_status(self.random_save_check.isChecked())
        if hasattr(self, 'capture_interval_spin'):
            self.detection_worker.set_capture_interval(self.capture_interval_spin.value())
        self._push_arduino_config()
        self._push_relay_config()
        self._handle_servo_state_changed(self.detection_worker._arduino_last_signal)
        self._handle_relay_state_changed(self.detection_worker._relay_last_signal)

    @pyqtSlot(str)
    def _handle_servo_state_changed(self, state):
        self._apply_servo_state_to_indicator(state)

    @pyqtSlot(str)
    def _handle_feeder_state_changed(self, state):
        self._apply_feeder_state_to_indicator(state)

    @pyqtSlot(str)
    def _handle_fan_state_changed(self, state):
        self._apply_fan_state_to_indicator(state)

    @pyqtSlot(str)
    def _handle_relay_state_changed(self, state):
        self._apply_relay_state_to_indicator(state)

    @pyqtSlot()
    def _handle_pause_detection_request(self):
        if not self.is_detection_running:
            return
        self._pause_detection()
        # Redundant safety net (same pattern as _handle_dangerous_detection):
        # the worker thread already force-clears the ejector synchronously
        # when this pause fires, but if it was already mid-fire from an
        # earlier frame, make sure it doesn't stay stuck on through the
        # whole pause.
        if hasattr(self, 'detection_worker'):
            self.detection_worker.send_relay_clear_now()
        self.status_bar.showMessage(
            'Anomaly detected — feeder stopped, detection paused. Remove the item, then click Resume Detection.',
            8000,
        )

    @pyqtSlot(str)
    def _handle_dangerous_detection(self, message):
        if not self.is_detection_running:
            return
        if self._danger_clear_sequence_active:
            self.status_bar.showMessage('Danger detected during active auto-clear; waiting for current sequence.', 3000)
            return
        self._pause_detection()
        self._schedule_danger_delayed_snapshot()
        # Force the air ejector idle for the whole danger pause/auto-cleansing
        # window. No frames are processed while paused, so nothing would
        # normally turn it back on until detection resumes; this just makes
        # sure it isn't left blowing if it happened to be active already.
        if hasattr(self, 'detection_worker'):
            self.detection_worker.send_relay_clear_now()
        if self._start_danger_auto_fan_clear_sequence(message):
            return
        self.status_bar.showMessage(f"{message}. Detection paused.", 8000)

    def _danger_auto_fan_clear_enabled(self):
        check = getattr(self, 'danger_auto_fan_clear_check', None)
        return bool(check is not None and check.isChecked())

    def _handle_danger_auto_fan_clear_toggled(self, checked):
        if checked or not self._danger_clear_sequence_active:
            return
        self._cancel_danger_clear_sequence(stop_fan=True)
        self.status_bar.showMessage('Danger fan auto-clear canceled.', 5000)

    def _cancel_danger_clear_sequence(self, stop_fan=False):
        was_active = self._danger_clear_sequence_active
        self._danger_clear_sequence_id += 1
        self._danger_clear_sequence_active = False
        if stop_fan and was_active and serial is not None and self.arduino_manager.is_connected():
            self.detection_worker.send_arduino_fan_off()
            self.detection_worker.send_relay_clear_now()

    def _start_danger_auto_fan_clear_sequence(self, message):
        if not self._danger_auto_fan_clear_enabled():
            return False
        if serial is None or not self.arduino_manager.is_connected():
            self.status_bar.showMessage(
                f"{message}. Detection paused. Arduino not connected; danger fan auto-clear skipped.",
                8000,
            )
            return True

        self._cancel_danger_clear_sequence(stop_fan=True)
        self._danger_clear_sequence_id += 1
        sequence_id = self._danger_clear_sequence_id
        self._danger_clear_sequence_active = True

        self.detection_worker.send_arduino_feed_off()
        self.status_bar.showMessage(
            f"{message}. Feeder OFF. Fan starts in {self.danger_fan_start_delay_ms // 1000}s.",
            8000,
        )
        QTimer.singleShot(
            self.danger_fan_start_delay_ms,
            lambda sid=sequence_id: self._start_danger_fan_clear(sid),
        )
        return True

    def _start_danger_fan_clear(self, sequence_id):
        if sequence_id != self._danger_clear_sequence_id or not self._danger_clear_sequence_active:
            return
        if serial is None or not self.arduino_manager.is_connected():
            self._danger_clear_sequence_active = False
            self.status_bar.showMessage('Danger fan auto-clear stopped: Arduino disconnected before fan ON. Detection remains paused.', 8000)
            return

        self.detection_worker.send_arduino_fan_on()
        QTimer.singleShot(
            self.danger_ejector_delay_ms,
            lambda sid=sequence_id: self._fire_danger_ejector_blast(sid),
        )
        self.status_bar.showMessage(
            f'Danger fan clearing rail for {self.danger_fan_clear_ms // 1000}s '
            f'(ejector blast {self.danger_ejector_blast_ms / 1000:g}s after '
            f'{self.danger_ejector_delay_ms / 1000:.0f}s).',
            8000,
        )
        QTimer.singleShot(
            self.danger_fan_clear_ms,
            lambda sid=sequence_id: self._finish_danger_fan_clear(sid),
        )

    def _fire_danger_ejector_blast(self, sequence_id):
        if sequence_id != self._danger_clear_sequence_id or not self._danger_clear_sequence_active:
            return
        if serial is None or not self.arduino_manager.is_connected():
            return
        # The OFF is sent unconditionally so a canceled or interrupted
        # sequence can never leave the ejector blowing.
        self.detection_worker.send_relay_trigger_test()
        QTimer.singleShot(self.danger_ejector_blast_ms, self.detection_worker.send_relay_clear_now)

    def _finish_danger_fan_clear(self, sequence_id):
        if sequence_id != self._danger_clear_sequence_id or not self._danger_clear_sequence_active:
            return
        if serial is None or not self.arduino_manager.is_connected():
            self._danger_clear_sequence_active = False
            self.status_bar.showMessage('Danger fan auto-clear stopped: Arduino disconnected. Detection remains paused.', 8000)
            return

        self.detection_worker.send_arduino_fan_off()
        if not self.is_detection_running:
            self._danger_clear_sequence_active = False
            return
        if self.is_paused:
            self._resume_detection(reset_danger_alarm=False)

        self.status_bar.showMessage(
            f'Danger fan clear complete. Feeder ON in {self.danger_feeder_resume_delay_ms // 1000}s.',
            5000,
        )
        QTimer.singleShot(
            self.danger_feeder_resume_delay_ms,
            lambda sid=sequence_id: self._finish_danger_feeder_resume(sid),
        )

    def _finish_danger_feeder_resume(self, sequence_id):
        if sequence_id != self._danger_clear_sequence_id or not self._danger_clear_sequence_active:
            return
        self._danger_clear_sequence_active = False
        if not self.is_detection_running or self.is_paused:
            self.status_bar.showMessage('Danger fan auto-clear complete. Feeder remains OFF because detection is not running.', 5000)
            return
        if serial is None or not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Danger fan auto-clear complete. Arduino disconnected before feeder ON.', 5000)
            return
        self.detection_worker.send_arduino_feed_on()
        self.status_bar.showMessage('Danger fan auto-clear complete. Feeder ON command sent.', 5000)

    def _apply_servo_state_to_indicator(self, state):
        light = getattr(self, "arduino_servo_light", None)
        label = getattr(self, "arduino_servo_status_label", None)
        if light is None or label is None:
            return
        normalized = (state or "").strip().lower()
        if normalized == "trigger":
            color = "#2ecc71"
            text = "Open"
        elif normalized == "clear":
            color = "#e74c3c"
            text = "Closed"
        else:
            color = "#7f8c8d"
            text = "Unknown"
        light.setStyleSheet(
            f"background-color: {color}; border-radius: 9px; border: 1px solid #111;"
        )
        label.setText(text)

    def _apply_relay_state_to_indicator(self, state):
        light = getattr(self, "relay_light", None)
        label = getattr(self, "relay_status_label", None)
        if light is None or label is None:
            return
        normalized = (state or "").strip().lower()
        if normalized == "trigger":
            color = "#2ecc71"
            text = "Active"
        elif normalized == "clear":
            color = "#e74c3c"
            text = "Idle"
        else:
            color = "#7f8c8d"
            text = "Unknown"
        light.setStyleSheet(
            f"background-color: {color}; border-radius: 9px; border: 1px solid #111;"
        )
        label.setText(text)

    def _apply_feeder_state_to_indicator(self, state):
        light = getattr(self, "arduino_feeder_light", None)
        label = getattr(self, "arduino_feeder_status_label", None)
        if light is None or label is None:
            return
        normalized = (state or "").strip().upper()
        if normalized == "ON":
            color = "#2ecc71"
            text = "ON"
        elif normalized == "OFF":
            color = "#e74c3c"
            text = "OFF"
        else:
            color = "#7f8c8d"
            text = "Unknown"
        light.setStyleSheet(
            f"background-color: {color}; border-radius: 9px; border: 1px solid #111;"
        )
        label.setText(text)

    def _apply_fan_state_to_indicator(self, state):
        light = getattr(self, "arduino_fan_light", None)
        label = getattr(self, "arduino_fan_status_label", None)
        if light is None or label is None:
            return
        normalized = (state or "").strip().upper()
        if normalized == "ON":
            color = "#2ecc71"
            text = "ON"
        elif normalized == "OFF":
            color = "#e74c3c"
            text = "OFF"
        else:
            color = "#7f8c8d"
            text = "Unknown"
        light.setStyleSheet(
            f"background-color: {color}; border-radius: 9px; border: 1px solid #111;"
        )
        label.setText(text)

    def _ensure_detection_popup(self):
        if self._detection_popup is not None:
            return self._detection_popup
        dialog = QDialog(self)
        dialog.setWindowTitle('Last Detection Snapshot')
        dialog.setModal(False)
        dialog.resize(720, 520)
        layout = QVBoxLayout(dialog)
        img_label = QLabel('ยังไม่มีภาพที่บันทึก')
        img_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_label.setStyleSheet('background-color:#111; border:1px solid #555; padding:4px;')
        layout.addWidget(img_label)
        path_label = QLabel('')
        path_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        path_label.setWordWrap(True)
        path_label.setMinimumHeight(44)
        path_label.setStyleSheet('color:#f0f0f0; font-size:13pt; font-weight:600; padding:6px 8px;')
        layout.addWidget(path_label)
        close_btn = QPushButton('Close')
        close_btn.clicked.connect(dialog.close)
        layout.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        self._detection_popup = dialog
        self._detection_popup_image_label = img_label
        self._detection_popup_path_label = path_label
        return dialog

    def _ensure_summary_dialog(self):
        if self._summary_dialog is not None:
            return self._summary_dialog
        dialog = QDialog(self)
        dialog.setWindowTitle('Detection Summary')
        dialog.setModal(False)
        dialog.resize(520, 360)
        layout = QVBoxLayout(dialog)
        text_edit = QPlainTextEdit()
        text_edit.setReadOnly(True)
        text_edit.setStyleSheet('background-color:#111; border:1px solid #555; padding:6px; color:#ddd;')
        layout.addWidget(text_edit)
        btn_row = QHBoxLayout()
        print_btn = QPushButton('Print')
        copy_btn = QPushButton('Copy')
        close_btn = QPushButton('Close')
        print_btn.clicked.connect(self._print_detection_summary)
        copy_btn.clicked.connect(lambda: QApplication.clipboard().setText(text_edit.toPlainText()))
        close_btn.clicked.connect(dialog.close)
        btn_row.addStretch(1)
        btn_row.addWidget(print_btn)
        btn_row.addWidget(copy_btn)
        btn_row.addWidget(close_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        self._summary_dialog = dialog
        self._summary_text_edit = text_edit
        return dialog

    def _print_detection_summary(self):
        if self._summary_text_edit is None:
            return
        printer = QPrinter(QPrinter.PrinterMode.HighResolution)
        dialog = QPrintDialog(printer, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            doc = QTextDocument()
            doc.setDefaultFont(QFont("Arial", 16))
            doc.setPlainText(self._summary_text_edit.toPlainText())
            doc.print(printer)

    def _show_detection_summary(self):
        if not hasattr(self, 'detection_worker'):
            return
        summary_text = self.detection_worker.get_detection_summary_text()
        duration_text = self._format_duration(self._get_detection_elapsed_seconds())
        summary_text = f"{summary_text}\n\nเวลาที่ใช้ทั้งหมด: {duration_text}"
        dialog = self._ensure_summary_dialog()
        if self._summary_text_edit is not None:
            self._summary_text_edit.setPlainText(summary_text)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @pyqtSlot(str)
    def _handle_stop_feed_detection_popup(self, image_path):
        if not image_path:
            return
        abs_path = os.path.abspath(image_path)
        if not os.path.exists(abs_path):
            QMessageBox.warning(self, 'Last Detection', 'ไม่พบไฟล์ภาพล่าสุดที่บันทึกไว้')
            return
        dialog = self._ensure_detection_popup()
        pixmap = QPixmap(abs_path)
        if pixmap.isNull():
            self._detection_popup_image_label.setText('ไม่สามารถเปิดไฟล์ภาพได้')
            self._detection_popup_image_label.setPixmap(QPixmap())
        else:
            max_w, max_h = 900, 600
            scaled = pixmap.scaled(
                max_w,
                max_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            self._detection_popup_image_label.setPixmap(scaled)
            self._detection_popup_image_label.setText('')
        self._detection_popup_path_label.setText(abs_path)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @pyqtSlot(str)
    def _handle_service_breaker_trigger(self, image_path):
        self.status_bar.showMessage('Service breaker triggered: repeated detections. Detection paused.', 6000)
        if hasattr(self, 'detection_worker'):
            self.detection_worker._play_service_breaker_alarm()
            self.detection_worker.send_relay_clear_now()
        self._pause_detection()
        if image_path:
            self._handle_stop_feed_detection_popup(image_path)

    def _schedule_danger_delayed_snapshot(self):
        if self._danger_delayed_snapshot_pending:
            return
        self._danger_delayed_snapshot_pending = True
        QTimer.singleShot(1000, self._save_danger_delayed_snapshot)

    def _save_danger_delayed_snapshot(self):
        self._danger_delayed_snapshot_pending = False
        if not self.is_detection_running or self.current_frame is None:
            self.status_bar.showMessage('Danger delayed snapshot skipped: no live frame available.', 4000)
            return
        frame = self.current_frame.copy()
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        fname = f'danger_delayed_{ts}.png'
        out_dir = os.path.join('output', 'danger_delayed')
        try:
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, fname)
            if cv2.imwrite(path, frame):
                self.status_bar.showMessage(f'Danger delayed snapshot saved as {fname}', 5000)
            else:
                self.status_bar.showMessage('Failed to save danger delayed snapshot.', 5000)
        except Exception as err:
            self.status_bar.showMessage(f'Failed to save danger delayed snapshot: {err}', 5000)

    def _create_top_bar(self):
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        top.addWidget(QLabel('Model Path:'))
        self.model_path_edit = QLineEdit(); self.model_path_edit.setReadOnly(True); top.addWidget(self.model_path_edit)
        self.browse_btn = QPushButton('Browse...'); self.browse_btn.clicked.connect(self._browse_model); top.addWidget(self.browse_btn)
        return top

    def _create_video_display(self):
        self.video_window.show()
        self.video_window.raise_()
        self.video_window.activateWindow()

    def _create_controls(self):
        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(16)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(8)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(4)

        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 6, 0, 0)
        buttons.setSpacing(8)
        top_bar_layout = self._create_top_bar()

        # thresholds
        thr = QHBoxLayout(); thr.addWidget(QLabel('MSE Threshold:'))
        self.thresh_slider = QSlider(Qt.Orientation.Horizontal); self.thresh_slider.setRange(1,1000); self.thresh_slider.setValue(10); self.thresh_slider.valueChanged.connect(self._update_mse_threshold)
        self.thresh_label = QLabel(f"{self.thresh_slider.value()/10000:.4f}")
        thr.addWidget(self.thresh_slider); thr.addWidget(self.thresh_label)
        cvthr = QHBoxLayout(); cvthr.addWidget(QLabel('CV Threshold:'))
        self.cv_thresh_slider = QSlider(Qt.Orientation.Horizontal); self.cv_thresh_slider.setRange(5,200); self.cv_thresh_slider.setValue(40); self.cv_thresh_slider.valueChanged.connect(self._update_cv_threshold)
        self.cv_thresh_label = QLabel(str(self.cv_thresh_slider.value()))
        cvthr.addWidget(self.cv_thresh_slider); cvthr.addWidget(self.cv_thresh_label)
        cont = QHBoxLayout(); cont.addWidget(QLabel('Contour Area:'))
        self.contour_slider = QSlider(Qt.Orientation.Horizontal); self.contour_slider.setRange(1,200); self.contour_slider.setValue(10); self.contour_slider.valueChanged.connect(self._update_contour_threshold)
        self.contour_label = QLabel(str(self.contour_slider.value()))
        cont.addWidget(self.contour_slider); cont.addWidget(self.contour_label)

        thresholds_group = QGroupBox('Model & Detection Thresholds')
        thresholds_group.setStyleSheet(
            'QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 6px; margin-top: 4px; }'
            'QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }'
        )
        thresholds_layout = QVBoxLayout()
        thresholds_layout.setSpacing(8)
        thresholds_layout.setContentsMargins(10, 10, 10, 10)
        thresholds_layout.addLayout(top_bar_layout)

        yolo_row = QHBoxLayout()
        yolo_row.addWidget(QLabel('YOLO Model:'))
        self.yolo_model_path_edit = QLineEdit()
        self.yolo_model_path_edit.setReadOnly(True)
        self.yolo_model_path_edit.setPlaceholderText('Select YOLO model (.pt/.onnx)')
        yolo_row.addWidget(self.yolo_model_path_edit)
        self.yolo_browse_btn = QPushButton('Browse YOLO...')
        self.yolo_browse_btn.clicked.connect(self._browse_yolo_model)
        yolo_row.addWidget(self.yolo_browse_btn)
        self.yolo_enable_check = QCheckBox('Enable YOLO detection')
        self.yolo_enable_check.setEnabled(False)
        self.yolo_enable_check.toggled.connect(self._toggle_yolo_detection)
        yolo_row.addWidget(self.yolo_enable_check)
        self.yolo_status_label = QLabel('Not loaded')
        self.yolo_status_label.setStyleSheet('color: #d35400; font-weight: bold;')
        yolo_row.addWidget(self.yolo_status_label)
        yolo_row.addStretch()
        thresholds_layout.addLayout(yolo_row)
        yolo_conf_row = QHBoxLayout()
        yolo_conf_row.addWidget(QLabel('YOLO Confidence:'))
        self.yolo_conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.yolo_conf_slider.setRange(5, 99)
        default_yolo_conf = int(max(1, min(99, round(self.detector.yolo_confidence * 100))))
        self.yolo_conf_slider.setValue(default_yolo_conf)
        self.yolo_conf_slider.valueChanged.connect(self._update_yolo_confidence)
        self.yolo_conf_label = QLabel(f"{self.yolo_conf_slider.value()/100:.2f}")
        yolo_conf_row.addWidget(self.yolo_conf_slider)
        yolo_conf_row.addWidget(self.yolo_conf_label)
        thresholds_layout.addLayout(yolo_conf_row)
        yolo_class_row = QHBoxLayout()
        yolo_class_row.addWidget(QLabel('YOLO Class Filter:'))
        self.yolo_class_filter_edit = QLineEdit()
        self.yolo_class_filter_edit.setPlaceholderText('e.g. Black_Head, White_Spot (blank = all classes)')
        self.yolo_class_filter_edit.textChanged.connect(self._update_yolo_class_filter)
        yolo_class_row.addWidget(self.yolo_class_filter_edit, 1)
        self.yolo_class_filter_status = QLabel('All classes')
        self.yolo_class_filter_status.setStyleSheet('color: #bdc3c7;')
        yolo_class_row.addWidget(self.yolo_class_filter_status)
        thresholds_layout.addLayout(yolo_class_row)
        self._update_yolo_class_filter('')
        yolo_danger_row = QHBoxLayout()
        yolo_danger_row.addWidget(QLabel('YOLO Dangerous Classes:'))
        self.yolo_danger_class_edit = QLineEdit()
        self.yolo_danger_class_edit.setPlaceholderText('e.g. Black_Head, 2 (blank = none)')
        self.yolo_danger_class_edit.textChanged.connect(self._update_yolo_dangerous_classes)
        yolo_danger_row.addWidget(self.yolo_danger_class_edit, 1)
        self.yolo_danger_class_status = QLabel('None')
        self.yolo_danger_class_status.setStyleSheet('color: #bdc3c7;')
        yolo_danger_row.addWidget(self.yolo_danger_class_status)
        thresholds_layout.addLayout(yolo_danger_row)
        self._update_yolo_dangerous_classes('')
        yolo_capture_row = QHBoxLayout()
        yolo_capture_row.addWidget(QLabel('YOLO Capture Classes:'))
        self.yolo_capture_class_edit = QLineEdit()
        self.yolo_capture_class_edit.setPlaceholderText('e.g. Broken, 3 (blank = none; just saves image, no alarm/trigger)')
        self.yolo_capture_class_edit.textChanged.connect(self._update_yolo_capture_classes)
        yolo_capture_row.addWidget(self.yolo_capture_class_edit, 1)
        self.yolo_capture_class_status = QLabel('None')
        self.yolo_capture_class_status.setStyleSheet('color: #bdc3c7;')
        yolo_capture_row.addWidget(self.yolo_capture_class_status)
        thresholds_layout.addLayout(yolo_capture_row)
        self._update_yolo_capture_classes('')
        yolo_relay_row = QHBoxLayout()
        yolo_relay_row.addWidget(QLabel('YOLO Air Ejector Classes:'))
        self.yolo_relay_class_edit = QLineEdit()
        self.yolo_relay_class_edit.setPlaceholderText('e.g. Stone, rice_worm (blank = none; ejector never fires)')
        self.yolo_relay_class_edit.setToolTip('Classes listed here always reach the ejector, even if YOLO Class Filter above would otherwise exclude them. Blank = ejector disabled.')
        self.yolo_relay_class_edit.textChanged.connect(self._update_yolo_relay_classes)
        yolo_relay_row.addWidget(self.yolo_relay_class_edit, 1)
        self.yolo_relay_class_status = QLabel('None')
        self.yolo_relay_class_status.setStyleSheet('color: #bdc3c7;')
        yolo_relay_row.addWidget(self.yolo_relay_class_status)
        thresholds_layout.addLayout(yolo_relay_row)
        self._update_yolo_relay_classes('')
        yolo_relay_conf_row = QHBoxLayout()
        yolo_relay_conf_row.addWidget(QLabel('YOLO Air Ejector Confidence:'))
        self.yolo_relay_conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.yolo_relay_conf_slider.setRange(5, 99)
        default_yolo_relay_conf = int(max(1, min(99, round(self.detector.yolo_relay_confidence * 100))))
        self.yolo_relay_conf_slider.setValue(default_yolo_relay_conf)
        self.yolo_relay_conf_slider.setToolTip(
            'Separate, usually higher confidence just for the ejector — a box below this never fires the '
            'ejector even if it is confident enough to count as a normal anomaly elsewhere.'
        )
        self.yolo_relay_conf_slider.valueChanged.connect(self._update_yolo_relay_confidence)
        self.yolo_relay_conf_label = QLabel(f"{self.yolo_relay_conf_slider.value()/100:.2f}")
        yolo_relay_conf_row.addWidget(self.yolo_relay_conf_slider)
        yolo_relay_conf_row.addWidget(self.yolo_relay_conf_label)
        thresholds_layout.addLayout(yolo_relay_conf_row)
        capture_interval_row = QHBoxLayout()
        capture_interval_row.addWidget(QLabel('Capture Interval (s):'))
        self.capture_interval_spin = DelayControl(minimum=0.0, maximum=2.0, step=0.01, value=0.04, decimals=2)
        self.capture_interval_spin.setToolTip(
            'Cooldown per class name before another image is saved — shared by "YOLO Capture Classes" '
            'and the ejector-trigger capture. Lower = more images per object crossing the rail; '
            'too low just re-saves the same object repeatedly without adding useful shots.'
        )
        self.capture_interval_spin.valueChanged.connect(self._update_capture_interval)
        capture_interval_row.addWidget(self.capture_interval_spin)
        capture_interval_hint = QLabel('Used by: YOLO Capture, Ejector capture, Recon training  (0 = every frame)')
        capture_interval_hint.setStyleSheet('color: gray;')
        capture_interval_row.addWidget(capture_interval_hint)
        capture_interval_row.addStretch()
        thresholds_layout.addLayout(capture_interval_row)
        thresholds_layout.addLayout(thr)
        thresholds_layout.addLayout(cvthr)
        thresholds_layout.addLayout(cont)
        thresholds_group.setLayout(thresholds_layout)
        left.addWidget(thresholds_group)
        # camera & fps
        cr = QHBoxLayout(); cr.addWidget(QLabel('Source:'))
        self.cam_combo = QComboBox(); cr.addWidget(self.cam_combo)
        self.list_cam_btn = QPushButton('List Cameras'); self.list_cam_btn.clicked.connect(self._list_cameras); cr.addWidget(self.list_cam_btn)
        cr.addWidget(QLabel('Backend:'))
        self.backend_combo = QComboBox(); self.backend_options = ['Auto','MSMF','DSHOW','HuaTeng SDK']; self.backend_combo.addItems(self.backend_options)
        self.backend_combo.currentIndexChanged.connect(lambda _: (self._list_cameras(), self._update_fourcc_combo_enabled()))
        cr.addWidget(self.backend_combo)
        cr.addWidget(QLabel('FourCC:'))
        self.fourcc_combo = QComboBox()
        self.fourcc_options = ['Auto', 'YUY2', 'MJPG', 'NV12', 'I420', 'H264']
        self.fourcc_combo.addItems(self.fourcc_options)
        cr.addWidget(self.fourcc_combo)
        cr.addWidget(QLabel('Frame Rate:'))
        self.fps_combo = QComboBox(); self.fps_options = ['Uncapped','120','60','50','30','20','15','5','2']; self.fps_combo.addItems(self.fps_options); cr.addWidget(self.fps_combo)
        cr.addWidget(QLabel('Resolution:'))
        self.res_combo = QComboBox(); self.resolution_options = ['Source/Native','2592x1944','2592x1440','2560x1440','2048x1536','2304x1296','1920x1080','1600x1200','1600x900','1280x1024','1280X960','1280x720','1024x768','960X720','1024x576','960x540','800x600','848x480','800x450','640x480','640x360']; self.res_combo.addItems(self.resolution_options); cr.addWidget(self.res_combo)
        left.addLayout(cr)
        monitor_row = QHBoxLayout()
        monitor_row.addWidget(QLabel('Monitor Camera:'))
        self.monitor_cam_combo = QComboBox()
        monitor_row.addWidget(self.monitor_cam_combo)
        self.start_monitor_btn = QPushButton('Start Monitor')
        self.start_monitor_btn.clicked.connect(self._start_monitor)
        self.stop_monitor_btn = QPushButton('Stop Monitor')
        self.stop_monitor_btn.clicked.connect(self._stop_monitor)
        self.stop_monitor_btn.setDisabled(True)
        self.monitor_fourcc_status_label = QLabel('Monitor: 1280x720 @ 30fps | Exp 0 | NV12')
        self.monitor_fourcc_status_label.setStyleSheet('color: #bdc3c7;')
        monitor_row.addWidget(self.start_monitor_btn)
        monitor_row.addWidget(self.stop_monitor_btn)
        monitor_row.addWidget(self.monitor_fourcc_status_label)
        monitor_row.addStretch()
        left.addLayout(monitor_row)
        monitor_exposure_row = QHBoxLayout()
        monitor_exposure_row.addWidget(QLabel('Monitor Exposure:'))
        self.monitor_exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self.monitor_exposure_slider.setRange(-13, 0)
        self.monitor_exposure_slider.setValue(self.monitor_exposure_value)
        self.monitor_exposure_slider.setToolTip('Monitor camera exposure only. More negative = faster/darker, 0 = slower/brighter.')
        self.monitor_exposure_slider.valueChanged.connect(self._update_monitor_exposure)
        self.monitor_exposure_label = QLabel(self._format_exposure_label(self.monitor_exposure_slider.value()))
        monitor_exposure_row.addWidget(self.monitor_exposure_slider, 1)
        monitor_exposure_row.addWidget(self.monitor_exposure_label)
        monitor_exposure_row.addStretch()
        left.addLayout(monitor_exposure_row)
        exposure_row = QHBoxLayout()
        exposure_row.addWidget(QLabel('Exposure:'))
        self.exposure_slider = QSlider(Qt.Orientation.Horizontal)
        self.exposure_slider.setRange(-13, 0)
        self.exposure_slider.setValue(-6)
        self.exposure_slider.setToolTip('More negative = faster/darker, closer to 0 = slower/brighter.')
        self.exposure_slider.valueChanged.connect(self._update_exposure)
        self.exposure_label = QLabel(self._format_exposure_label(self.exposure_slider.value()))
        exposure_row.addWidget(self.exposure_slider, 1)
        exposure_row.addWidget(self.exposure_label)
        exposure_row.addStretch()
        left.addLayout(exposure_row)
        left.addStretch()

        # right panel
        # general controls group (moved to left column)
        general_group = QGroupBox('General Controls')
        general_group.setStyleSheet(
            'QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 6px; margin-top: 4px; }'
            'QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }'
        )
        general_layout = QVBoxLayout()
        general_layout.setSpacing(6)
        general_layout.setContentsMargins(12, 12, 12, 12)

        auto_beep_row = QHBoxLayout()
        self.auto_save_check = QCheckBox('Auto-save Detections')
        self.auto_save_status_label = QLabel('Disabled')
        self.auto_save_status_label.setStyleSheet('color: #d35400; font-weight: bold;')
        self.auto_save_check.toggled.connect(self._update_auto_save_status)
        auto_beep_row.addWidget(self.auto_save_check)
        auto_beep_row.addWidget(self.auto_save_status_label)
        auto_beep_row.addSpacing(24)
        self.stop_feed_on_detect_check = QCheckBox('Stop feeder on anomaly')
        self.stop_feed_on_detect_check.setToolTip(
            'On any detection — Color/Recon anomaly or any YOLO box, including Capture and Air Ejector '
            'classes: send FEEDOFF, beep 5 times, save a snapshot, and pause detection (the ejector does '
            'not fire). Remove the item, then click Resume Detection manually.'
        )
        auto_beep_row.addWidget(self.stop_feed_on_detect_check)
        auto_beep_row.addSpacing(24)
        self.service_breaker_check = QCheckBox('Service Breaker')
        self.service_breaker_check.setToolTip('Stop feeder and detection if repeated detections happen back-to-back.')
        auto_beep_row.addWidget(self.service_breaker_check)
        auto_beep_row.addSpacing(24)
        self.danger_auto_fan_clear_check = QCheckBox('Auto cleansing')
        self.danger_auto_fan_clear_check.setToolTip('When a dangerous YOLO class pauses detection, turn feeder off, wait 3s, run the fan for 10s (with a 0.5s air ejector blast 3s after the fan starts), resume detection, then turn the feeder on after 5s.')
        self.danger_auto_fan_clear_check.toggled.connect(self._handle_danger_auto_fan_clear_toggled)
        auto_beep_row.addWidget(self.danger_auto_fan_clear_check)
        auto_beep_row.addSpacing(24)
        self.beep_check = QCheckBox('Enable Beep Sound')
        self.beep_check.toggled.connect(self._update_beep_status)
        auto_beep_row.addWidget(self.beep_check)
        auto_beep_row.addStretch()
        general_layout.addLayout(auto_beep_row)

        mid_controls_row = QHBoxLayout()
        self.center_marker_check = QCheckBox('Show Center Marker')
        self.center_marker_check.setChecked(self.center_marker_enabled)
        self.center_marker_check.toggled.connect(self._toggle_center_marker)
        mid_controls_row.addWidget(self.center_marker_check)
        mid_controls_row.addSpacing(16)
        self.random_save_check = QCheckBox('Random Save for Training')
        self.random_save_check.toggled.connect(self._update_random_save_status)
        mid_controls_row.addWidget(self.random_save_check)
        mid_controls_row.addSpacing(16)
        self.video_labels_check = QCheckBox('Show Video Labels')
        self.video_labels_check.setChecked(True)
        self.video_labels_check.toggled.connect(self._toggle_video_labels)
        mid_controls_row.addWidget(self.video_labels_check)
        mid_controls_row.addStretch()
        general_layout.addLayout(mid_controls_row)

        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel('Mode:'))
        self.mode_combo = QComboBox(); self.mode_combo.addItems(['Reconstruction/Model','Color (HSV)','Hybrid (OR)','YOLO Only'])
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        mode_row.addWidget(self.mode_combo)
        mode_row.addSpacing(24)
        self.wb_once_btn = QPushButton('White Balance (Once)')
        self.wb_once_btn.setToolTip('Point the camera at an empty/neutral part of the rail first, then click. HuaTeng SDK cameras only.')
        self.wb_once_btn.clicked.connect(self._trigger_white_balance_once)
        mode_row.addWidget(self.wb_once_btn)
        wb_hint = QLabel('Aim at empty rail (no grain) before clicking, then re-sample Hue1/2/3.')
        wb_hint.setStyleSheet('color: #bdc3c7; font-size: 9pt;')
        mode_row.addWidget(wb_hint)
        mode_row.addStretch()
        general_layout.addLayout(mode_row)

        general_group.setLayout(general_layout)
        left.addWidget(general_group)

        self.arduino_group = self._create_arduino_group()
        left.addWidget(self.arduino_group)
        self._refresh_arduino_ports(initial=True)

        def build_hue_group(title, enable_attr, enable_slot, slider_specs, summary_attr):
            group = QGroupBox(title)
            group.setStyleSheet(
                'QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 6px; margin-top: 8px; }'
                'QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }'
            )
            group_layout = QVBoxLayout()
            group_layout.setSpacing(8)
            group_layout.setContentsMargins(10, 10, 10, 10)

            toggle_row = QHBoxLayout()
            toggle = QCheckBox('Enable detection')
            toggle.setChecked(True)
            toggle.toggled.connect(enable_slot)
            setattr(self, enable_attr, toggle)
            toggle_row.addWidget(toggle)
            toggle_row.addStretch()
            group_layout.addLayout(toggle_row)

            for label_text, slider_attr, value_attr, minimum, maximum, default, handler in slider_specs:
                row = QHBoxLayout()
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(8)
                row.addWidget(QLabel(label_text))
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setRange(minimum, maximum)
                slider.setValue(default)
                setattr(self, slider_attr, slider)
                slider.valueChanged.connect(handler)
                value_label = QLabel(str(default))
                value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                setattr(self, value_attr, value_label)
                row.addWidget(slider, 1)
                row.addWidget(value_label)
                group_layout.addLayout(row)

            summary_label = QLabel()
            summary_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
            summary_label.setStyleSheet(
                'padding: 6px 8px; border: 1px solid #555; border-radius: 5px; '
                'background-color: #222; font-weight: bold; font-size: 10pt; min-height: 28px; color: #f0f0f0;'
            )
            setattr(self, summary_attr, summary_label)
            group_layout.addWidget(summary_label)
            group_layout.addStretch()

            group.setLayout(group_layout)
            return group

        hue1_group = build_hue_group(
            'Hue1 (Yellow)',
            'hue1_enable_check',
            self._toggle_primary_hue_enabled,
            [
                ('Hue Low:', 'h_low_slider', 'h_low_label', 0, 179, 15, self._update_hsv),
                ('Hue High:', 'h_high_slider', 'h_high_label', 0, 179, 35, self._update_hsv),
                ('Saturation Min:', 's_min_slider', 's_min_label', 0, 255, 60, self._update_hsv),
                ('Value Min:', 'v_min_slider', 'v_min_label', 0, 255, 120, self._update_hsv),
            ],
            'hsv_summary_label'
        )
        right.addWidget(hue1_group)

        hue2_group = build_hue_group(
            'Hue2 (Green)',
            'hue2_enable_check',
            self._toggle_secondary_hue_enabled,
            [
                ('Hue2 Low:', 'h2_low_slider', 'h2_low_label', 0, 179, 75, self._update_hsv_secondary),
                ('Hue2 High:', 'h2_high_slider', 'h2_high_label', 0, 179, 95, self._update_hsv_secondary),
                ('Saturation2 Min:', 's2_min_slider', 's2_min_label', 0, 255, 60, self._update_hsv_secondary),
                ('Value2 Min:', 'v2_min_slider', 'v2_min_label', 0, 255, 120, self._update_hsv_secondary),
            ],
            'hsv2_summary_label'
        )
        right.addWidget(hue2_group)

        hue3_group = build_hue_group(
            'Hue3 (Blue)',
            'hue3_enable_check',
            self._toggle_tertiary_hue_enabled,
            [
                ('Hue3 Low:', 'h3_low_slider', 'h3_low_label', 0, 179, 105, self._update_hsv_tertiary),
                ('Hue3 High:', 'h3_high_slider', 'h3_high_label', 0, 179, 125, self._update_hsv_tertiary),
                ('Saturation3 Min:', 's3_min_slider', 's3_min_label', 0, 255, 60, self._update_hsv_tertiary),
                ('Value3 Min:', 'v3_min_slider', 'v3_min_label', 0, 255, 120, self._update_hsv_tertiary),
            ],
            'hsv3_summary_label'
        )
        right.addWidget(hue3_group)

        tolerance_row = QHBoxLayout()
        tolerance_row.addWidget(QLabel('Hue Tolerance:'))
        self.hue_tolerance_slider = QSlider(Qt.Orientation.Horizontal)
        self.hue_tolerance_slider.setRange(0, 20)
        self.hue_tolerance_slider.setValue(5)
        self.hue_tolerance_slider.setToolTip('Expands each hue range on both sides; 5 matches the previous behavior.')
        self.hue_tolerance_slider.valueChanged.connect(self._update_hue_tolerance)
        self.hue_tolerance_label = QLabel(str(self.hue_tolerance_slider.value()))
        self.hue_tolerance_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        tolerance_row.addWidget(self.hue_tolerance_slider, 1)
        tolerance_row.addWidget(self.hue_tolerance_label)
        right.addLayout(tolerance_row)

        right.addSpacing(6)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel('Sample Target:'))
        self.hsv_target_combo = QComboBox(); self.hsv_target_combo.addItems(['Hue1 (Yellow)', 'Hue2 (Green)', 'Hue3 (Blue)'])
        self.hsv_target_combo.currentIndexChanged.connect(self._change_sample_target)
        target_row.addWidget(self.hsv_target_combo)
        self.hsv_lock_check = QCheckBox('Hue Target Lock')
        self.hsv_lock_check.toggled.connect(self._toggle_hsv_target_lock)
        target_row.addWidget(self.hsv_lock_check)
        target_row.addStretch()
        right.addLayout(target_row)

        self.hsv_sample1_label = QLabel('Sample 1: -')
        self.hsv_sample2_label = QLabel('Sample 2: -')
        self.hsv_sample_avg_label = QLabel('Combined: -')

        # All three sample labels share one row instead of one row each.
        sample_row = QHBoxLayout()
        for lbl in (self.hsv_sample1_label, self.hsv_sample2_label, self.hsv_sample_avg_label):
            lbl.setStyleSheet('padding: 4px 8px; border: 1px solid #555; border-radius: 4px; background-color: #222; color: #f0f0f0;')
            sample_row.addWidget(lbl, 1)
        right.addLayout(sample_row)

        # Soak up any leftover vertical space here instead of letting Qt
        # distribute it into the Hue group boxes above (which would puff
        # them out with dead space to match the left column's height).
        right.addStretch()

        # buttons row
        self.start_btn = QPushButton('Start Detection'); self.start_btn.clicked.connect(self._start_detection); self.start_btn.setDisabled(True)
        self.pause_btn = QPushButton('Pause Detection'); self.pause_btn.clicked.connect(self._pause_detection); self.pause_btn.setDisabled(True)
        self.resume_btn = QPushButton('Resume Detection'); self.resume_btn.clicked.connect(self._resume_detection); self.resume_btn.setDisabled(True)
        self.stop_btn = QPushButton('Stop Detection'); self.stop_btn.clicked.connect(self._stop_detection); self.stop_btn.setDisabled(True)
        self.test_image_btn = QPushButton('Test Image'); self.test_image_btn.clicked.connect(self._test_image); self.test_image_btn.setDisabled(True)
        self.capture_btn = QPushButton('Capture Image'); self.capture_btn.clicked.connect(self._capture_image); self.capture_btn.setDisabled(True)
        self.clear_all_btn = QPushButton('Clear ALL output')
        self.clear_all_btn.clicked.connect(self._clear_output_folder)
        self.train_btn = QPushButton('Train Model')
        self.train_btn.clicked.connect(self._start_training_pipeline)
        self.save_settings_btn = QPushButton('Save Settings')
        self.save_settings_btn.setToolTip('Save all current settings to config.ini. Settings are no longer saved automatically on close.')
        self.save_settings_btn.clicked.connect(self._save_settings_clicked)

        buttons.addWidget(self.start_btn)
        buttons.addWidget(self.pause_btn)
        buttons.addWidget(self.resume_btn)
        buttons.addWidget(self.stop_btn)
        buttons.addWidget(self.test_image_btn)
        buttons.addWidget(self.capture_btn)
        buttons.addWidget(self.train_btn)
        buttons.addWidget(self.clear_all_btn)
        buttons.addWidget(self.save_settings_btn)
        buttons.addStretch()

        controls.addLayout(left,3); controls.addLayout(right,2)
        self.main_layout.addLayout(controls)
        self.main_layout.setAlignment(controls, Qt.AlignmentFlag.AlignTop)
        self.main_layout.addLayout(buttons)
        self._update_hsv_summary()
        self._update_hsv_sample_labels()

        self._list_cameras(); self._enable_hsv_controls(False); self._update_fourcc_combo_enabled()

    def _create_arduino_group(self):
        group = QGroupBox('Arduino Integration')
        group.setStyleSheet(
            'QGroupBox { font-weight: bold; border: 1px solid #555; border-radius: 6px; margin-top: 4px; }'
            'QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 4px; }'
        )
        layout = QVBoxLayout()
        layout.setSpacing(6)
        layout.setContentsMargins(12, 12, 12, 12)

        port_row = QHBoxLayout()
        port_row.addWidget(QLabel('Port:'))
        self.arduino_port_combo = QComboBox()
        self.arduino_port_combo.setEditable(True)
        self.arduino_port_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        port_row.addWidget(self.arduino_port_combo, 1)
        self.arduino_refresh_btn = QPushButton('Refresh')
        self.arduino_refresh_btn.clicked.connect(self._refresh_arduino_ports)
        port_row.addWidget(self.arduino_refresh_btn)
        layout.addLayout(port_row)

        connect_row = QHBoxLayout()
        connect_row.addWidget(QLabel('Baud:'))
        self.arduino_baud_combo = QComboBox()
        self.arduino_baud_combo.addItems(['9600', '19200', '38400', '57600', '115200'])
        connect_row.addWidget(self.arduino_baud_combo)
        self.arduino_connect_btn = QPushButton('Connect')
        self.arduino_connect_btn.clicked.connect(self._handle_arduino_connect)
        connect_row.addWidget(self.arduino_connect_btn)
        self.arduino_status_label = QLabel('Not connected' if serial is not None else 'pyserial not installed')
        self.arduino_status_label.setStyleSheet('color: #d35400; font-weight: bold;')
        connect_row.addWidget(self.arduino_status_label, 1)
        connect_row.addStretch()
        layout.addLayout(connect_row)

        hardware_row = QHBoxLayout()
        hardware_row.addWidget(QLabel('Servo (Pin 9):'))
        self.arduino_servo_light = QLabel()
        self.arduino_servo_light.setFixedSize(18, 18)
        self.arduino_servo_light.setStyleSheet('background-color: #7f8c8d; border-radius: 9px; border: 1px solid #111;')
        hardware_row.addWidget(self.arduino_servo_light)
        self.arduino_servo_status_label = QLabel('Unknown')
        hardware_row.addWidget(self.arduino_servo_status_label)
        hardware_row.addSpacing(16)

        hardware_row.addWidget(QLabel('Feeder (Pin 7):'))
        self.arduino_feeder_light = QLabel()
        self.arduino_feeder_light.setFixedSize(18, 18)
        self.arduino_feeder_light.setStyleSheet('background-color: #7f8c8d; border-radius: 9px; border: 1px solid #111;')
        hardware_row.addWidget(self.arduino_feeder_light)
        self.arduino_feeder_status_label = QLabel('Unknown')
        hardware_row.addWidget(self.arduino_feeder_status_label)
        hardware_row.addSpacing(16)

        hardware_row.addWidget(QLabel('Fan (Pin 8):'))
        self.arduino_fan_light = QLabel()
        self.arduino_fan_light.setFixedSize(18, 18)
        self.arduino_fan_light.setStyleSheet('background-color: #7f8c8d; border-radius: 9px; border: 1px solid #111;')
        hardware_row.addWidget(self.arduino_fan_light)
        self.arduino_fan_status_label = QLabel('Unknown')
        hardware_row.addWidget(self.arduino_fan_status_label)
        hardware_row.addSpacing(16)

        hardware_row.addWidget(QLabel('Air Ejector:'))
        self.relay_light = QLabel()
        self.relay_light.setFixedSize(18, 18)
        self.relay_light.setStyleSheet('background-color: #7f8c8d; border-radius: 9px; border: 1px solid #111;')
        hardware_row.addWidget(self.relay_light)
        self.relay_status_label = QLabel('Unknown')
        hardware_row.addWidget(self.relay_status_label)
        hardware_row.addStretch()
        layout.addLayout(hardware_row)

        enable_row = QHBoxLayout()
        self.arduino_enable_check = QCheckBox('Enable servo on danger')
        self.arduino_enable_check.setToolTip('Open the servo gate (Pin 9) only when a YOLO Dangerous Class is detected. Other anomalies never move the servo.')
        self.arduino_enable_check.toggled.connect(self._arduino_config_changed)
        enable_row.addWidget(self.arduino_enable_check)
        enable_row.addSpacing(12)
        enable_row.addWidget(QLabel('Trigger delay (s):'))
        self.arduino_trigger_delay_spin = DelayControl(minimum=0.0, maximum=30.0, step=0.1, value=0.0, decimals=1)
        self.arduino_trigger_delay_spin.valueChanged.connect(lambda _: self._arduino_config_changed())
        enable_row.addWidget(self.arduino_trigger_delay_spin)
        enable_row.addSpacing(24)
        self.arduino_auto_clear_check = QCheckBox('Auto-clear')
        self.arduino_auto_clear_check.toggled.connect(self._arduino_config_changed)
        enable_row.addWidget(self.arduino_auto_clear_check)
        enable_row.addSpacing(12)
        enable_row.addWidget(QLabel('Delay (s):'))
        self.arduino_clear_delay_spin = DelayControl(minimum=0.0, maximum=30.0, step=0.1, value=1.0, decimals=1)
        self.arduino_clear_delay_spin.valueChanged.connect(lambda _: self._arduino_config_changed())
        enable_row.addWidget(self.arduino_clear_delay_spin)
        enable_row.addStretch()
        layout.addLayout(enable_row)

        command_row = QHBoxLayout()
        command_row.addWidget(QLabel('Trigger cmd:'))
        self.arduino_trigger_edit = QLineEdit('1')
        self.arduino_trigger_edit.setMaxLength(64)
        self.arduino_trigger_edit.editingFinished.connect(self._arduino_config_changed)
        command_row.addWidget(self.arduino_trigger_edit)
        command_row.addWidget(QLabel('Clear cmd:'))
        self.arduino_clear_edit = QLineEdit('0')
        self.arduino_clear_edit.setMaxLength(64)
        self.arduino_clear_edit.editingFinished.connect(self._arduino_config_changed)
        command_row.addWidget(self.arduino_clear_edit)
        command_row.addStretch()
        layout.addLayout(command_row)

        test_row = QHBoxLayout()
        self.arduino_trigger_test_btn = QPushButton('Test Trigger (Pin 9)')
        self.arduino_trigger_test_btn.clicked.connect(self._send_arduino_test_trigger)
        test_row.addWidget(self.arduino_trigger_test_btn)
        self.arduino_clear_test_btn = QPushButton('Send Clear (Pin 9)')
        self.arduino_clear_test_btn.clicked.connect(self._send_arduino_test_clear)
        test_row.addWidget(self.arduino_clear_test_btn)
        self.arduino_feed_on_btn = QPushButton('Feeder ON (Pin 7)')
        self.arduino_feed_on_btn.clicked.connect(self._send_arduino_feed_on)
        self.arduino_feed_on_btn.setStyleSheet(
            'QPushButton { background-color: #27ae60; border: 1px solid #1e8449; font-weight: bold; }'
            'QPushButton:hover { background-color: #2ecc71; }'
            'QPushButton:pressed { background-color: #1e8449; }'
            'QPushButton:disabled { background-color: #3d6b52; color: #aaa; border-color: #2f4f3f; }'
        )
        test_row.addWidget(self.arduino_feed_on_btn)
        self.arduino_feed_off_btn = QPushButton('Feeder OFF (Pin 7)')
        self.arduino_feed_off_btn.clicked.connect(self._send_arduino_feed_off)
        self.arduino_feed_off_btn.setStyleSheet(
            'QPushButton { background-color: #c0392b; border: 1px solid #922b21; font-weight: bold; }'
            'QPushButton:hover { background-color: #e74c3c; }'
            'QPushButton:pressed { background-color: #922b21; }'
            'QPushButton:disabled { background-color: #6b3630; color: #aaa; border-color: #4f2a26; }'
        )
        test_row.addWidget(self.arduino_feed_off_btn)
        self.arduino_fan_on_btn = QPushButton('Fan ON (Pin 8)')
        self.arduino_fan_on_btn.clicked.connect(self._send_arduino_fan_on)
        test_row.addWidget(self.arduino_fan_on_btn)
        self.arduino_fan_off_btn = QPushButton('Fan OFF (Pin 8)')
        self.arduino_fan_off_btn.clicked.connect(self._send_arduino_fan_off)
        test_row.addWidget(self.arduino_fan_off_btn)
        test_row.addStretch()
        layout.addLayout(test_row)

        relay_enable_row = QHBoxLayout()
        self.relay_enable_check = QCheckBox('Enable air ejector on anomaly')
        self.relay_enable_check.toggled.connect(self._relay_config_changed)
        relay_enable_row.addWidget(self.relay_enable_check)
        relay_enable_row.addSpacing(12)
        relay_enable_row.addWidget(QLabel('Trigger delay (s):'))
        self.relay_trigger_delay_spin = DelayControl(minimum=0.0, maximum=30.0, step=0.1, value=0.0, decimals=1)
        self.relay_trigger_delay_spin.valueChanged.connect(lambda _: self._relay_config_changed())
        relay_enable_row.addWidget(self.relay_trigger_delay_spin)
        relay_enable_row.addSpacing(24)
        self.relay_auto_clear_check = QCheckBox('Auto-clear')
        self.relay_auto_clear_check.toggled.connect(self._relay_config_changed)
        relay_enable_row.addWidget(self.relay_auto_clear_check)
        relay_enable_row.addSpacing(12)
        relay_enable_row.addWidget(QLabel('Delay (s):'))
        self.relay_clear_delay_spin = DelayControl(minimum=0.0, maximum=30.0, step=0.1, value=1.0, decimals=1)
        self.relay_clear_delay_spin.valueChanged.connect(lambda _: self._relay_config_changed())
        relay_enable_row.addWidget(self.relay_clear_delay_spin)
        relay_enable_row.addStretch()
        layout.addLayout(relay_enable_row)

        relay_command_row = QHBoxLayout()
        relay_command_row.addWidget(QLabel('Ejector ON cmd:'))
        self.relay_trigger_edit = QLineEdit('R1')
        self.relay_trigger_edit.setMaxLength(64)
        self.relay_trigger_edit.editingFinished.connect(self._relay_config_changed)
        relay_command_row.addWidget(self.relay_trigger_edit)
        relay_command_row.addWidget(QLabel('Ejector OFF cmd:'))
        self.relay_clear_edit = QLineEdit('R0')
        self.relay_clear_edit.setMaxLength(64)
        self.relay_clear_edit.editingFinished.connect(self._relay_config_changed)
        relay_command_row.addWidget(self.relay_clear_edit)
        relay_command_row.addStretch()
        layout.addLayout(relay_command_row)

        relay_test_row = QHBoxLayout()
        self.relay_trigger_test_btn = QPushButton('Test Ejector ON')
        self.relay_trigger_test_btn.clicked.connect(self._send_relay_test_trigger)
        relay_test_row.addWidget(self.relay_trigger_test_btn)
        self.relay_clear_test_btn = QPushButton('Send Ejector OFF')
        self.relay_clear_test_btn.clicked.connect(self._send_relay_test_clear)
        relay_test_row.addWidget(self.relay_clear_test_btn)
        relay_test_row.addStretch()
        layout.addLayout(relay_test_row)

        group.setLayout(layout)

        if serial is None:
            for widget in (
                self.arduino_port_combo,
                self.arduino_refresh_btn,
                self.arduino_connect_btn,
                self.arduino_enable_check,
                self.arduino_auto_clear_check,
                self.arduino_trigger_delay_spin,
                self.arduino_clear_delay_spin,
                self.arduino_trigger_edit,
                self.arduino_clear_edit,
                self.arduino_trigger_test_btn,
                self.arduino_clear_test_btn,
                self.arduino_feed_on_btn,
                self.arduino_feed_off_btn,
                self.arduino_fan_on_btn,
                self.arduino_fan_off_btn,
                self.arduino_baud_combo,
                self.relay_enable_check,
                self.relay_auto_clear_check,
                self.relay_trigger_delay_spin,
                self.relay_clear_delay_spin,
                self.relay_trigger_edit,
                self.relay_clear_edit,
                self.relay_trigger_test_btn,
                self.relay_clear_test_btn,
            ):
                widget.setEnabled(False)
        self._update_arduino_ui_state()
        self._update_arduino_delay_spin_states()
        return group

    def _refresh_arduino_ports(self, initial=False):
        if not hasattr(self, 'arduino_port_combo'):
            return
        if serial is None:
            self.arduino_port_combo.clear()
            self.arduino_port_combo.addItem('pyserial not installed', None)
            self.arduino_port_combo.setCurrentIndex(0)
            return
        ports = self.arduino_manager.available_ports()
        previous = self.arduino_manager.current_port() or self.arduino_port_combo.currentData()
        self.arduino_port_combo.blockSignals(True)
        self.arduino_port_combo.clear()
        if ports:
            for device, label in ports:
                self.arduino_port_combo.addItem(label, device)
            if previous:
                idx = self.arduino_port_combo.findData(previous)
                if idx != -1:
                    self.arduino_port_combo.setCurrentIndex(idx)
        else:
            self.arduino_port_combo.addItem('No ports found', None)
            self.arduino_port_combo.setCurrentIndex(0)
        self.arduino_port_combo.blockSignals(False)
        if not initial and serial is not None:
            self.status_bar.showMessage('Arduino ports refreshed.', 2000)

    def _update_arduino_ui_state(self):
        connected = self.arduino_manager.is_connected() if serial is not None else False
        if connected:
            port = self.arduino_manager.current_port()
            baud = self.arduino_manager.current_baudrate()
            self.arduino_status_label.setText(f'Connected: {port} @ {baud}')
            self.arduino_status_label.setStyleSheet('color: #27ae60; font-weight: bold;')
            self.arduino_connect_btn.setText('Disconnect')
            self.arduino_trigger_test_btn.setEnabled(True)
            self.arduino_clear_test_btn.setEnabled(True)
            if hasattr(self, 'arduino_feed_on_btn'):
                self.arduino_feed_on_btn.setEnabled(True)
            if hasattr(self, 'arduino_feed_off_btn'):
                self.arduino_feed_off_btn.setEnabled(True)
            if hasattr(self, 'arduino_fan_on_btn'):
                self.arduino_fan_on_btn.setEnabled(True)
            if hasattr(self, 'arduino_fan_off_btn'):
                self.arduino_fan_off_btn.setEnabled(True)
            if hasattr(self, 'relay_trigger_test_btn'):
                self.relay_trigger_test_btn.setEnabled(True)
            if hasattr(self, 'relay_clear_test_btn'):
                self.relay_clear_test_btn.setEnabled(True)
            if hasattr(self, 'detection_worker'):
                if hasattr(self.detection_worker, '_arduino_last_signal'):
                    self._handle_servo_state_changed(self.detection_worker._arduino_last_signal)
                if hasattr(self.detection_worker, '_arduino_last_feeder_signal'):
                    self._handle_feeder_state_changed(self.detection_worker._arduino_last_feeder_signal)
                if hasattr(self.detection_worker, '_arduino_last_fan_signal'):
                    self._handle_fan_state_changed(self.detection_worker._arduino_last_fan_signal)
                if hasattr(self.detection_worker, '_relay_last_signal'):
                    self._handle_relay_state_changed(self.detection_worker._relay_last_signal)
        else:
            default_text = 'Not connected' if serial is not None else 'pyserial not installed'
            self.arduino_status_label.setText(default_text)
            self.arduino_status_label.setStyleSheet('color: #d35400; font-weight: bold;')
            self.arduino_connect_btn.setText('Connect')
            self.arduino_trigger_test_btn.setEnabled(False)
            self.arduino_clear_test_btn.setEnabled(False)
            if hasattr(self, 'arduino_feed_on_btn'):
                self.arduino_feed_on_btn.setEnabled(False)
            if hasattr(self, 'arduino_feed_off_btn'):
                self.arduino_feed_off_btn.setEnabled(False)
            if hasattr(self, 'arduino_fan_on_btn'):
                self.arduino_fan_on_btn.setEnabled(False)
            if hasattr(self, 'arduino_fan_off_btn'):
                self.arduino_fan_off_btn.setEnabled(False)
            if hasattr(self, 'relay_trigger_test_btn'):
                self.relay_trigger_test_btn.setEnabled(False)
            if hasattr(self, 'relay_clear_test_btn'):
                self.relay_clear_test_btn.setEnabled(False)
            self._apply_servo_state_to_indicator('unknown')
            self._apply_feeder_state_to_indicator('unknown')
            self._apply_fan_state_to_indicator('unknown')
            self._apply_relay_state_to_indicator('unknown')
        self._update_arduino_delay_spin_states()

    def _handle_arduino_connect(self):
        if serial is None:
            QMessageBox.warning(self, 'Arduino', 'pyserial is not installed. Install it to enable Arduino support.')
            return
        if self.arduino_manager.is_connected():
            self.arduino_manager.disconnect()
            self.status_bar.showMessage('Arduino disconnected.', 2000)
            self._update_arduino_ui_state()
            self._push_arduino_config()
            return

        port = self.arduino_port_combo.currentData()
        if not port:
            port = (self.arduino_port_combo.currentText() or "").strip()
        if not port:
            QMessageBox.warning(self, 'Arduino', 'Select or enter a serial port.')
            return
        try:
            baudrate = int(self.arduino_baud_combo.currentText())
        except ValueError:
            baudrate = 9600
        try:
            self.arduino_manager.connect(port, baudrate)
        except Exception as err:
            QMessageBox.critical(self, 'Arduino', f'Failed to connect: {err}')
        else:
            self.status_bar.showMessage(f'Arduino connected on {port} ({baudrate} baud).', 3000)
            self._refresh_arduino_ports(initial=True)
        self._update_arduino_ui_state()
        self._push_arduino_config()

    def _arduino_config_changed(self, *_):
        self._update_arduino_delay_spin_states()
        self._push_arduino_config()

    def _push_arduino_config(self):
        if not hasattr(self, 'detection_worker'):
            return
        enabled = self.arduino_enable_check.isChecked() if hasattr(self, 'arduino_enable_check') else False
        trigger_cmd = self.arduino_trigger_edit.text() if hasattr(self, 'arduino_trigger_edit') else ''
        clear_cmd = self.arduino_clear_edit.text() if hasattr(self, 'arduino_clear_edit') else ''
        auto_clear = self.arduino_auto_clear_check.isChecked() if hasattr(self, 'arduino_auto_clear_check') else False
        clear_delay = self.arduino_clear_delay_spin.value() if hasattr(self, 'arduino_clear_delay_spin') else 1.0
        trigger_delay = self.arduino_trigger_delay_spin.value() if hasattr(self, 'arduino_trigger_delay_spin') else 0.0
        self.detection_worker.configure_arduino(
            enabled,
            trigger_cmd,
            clear_cmd,
            auto_clear,
            clear_delay,
            trigger_delay,
            None,
            None,
        )

    def _send_arduino_test_trigger(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_arduino_trigger_test()
        self.status_bar.showMessage('Trigger command sent to Servo (Pin 9).', 2000)

    def _send_arduino_test_clear(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_arduino_clear_now()
        self.status_bar.showMessage('Clear command sent to Servo (Pin 9).', 2000)

    def _send_arduino_feed_on(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_arduino_feed_on()
        self.status_bar.showMessage('Feeder ON command sent to Arduino (Pin 7).', 2000)

    def _send_arduino_feed_off(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_arduino_feed_off()
        self.status_bar.showMessage('Feeder OFF command sent to Arduino (Pin 7).', 2000)

    def _send_arduino_fan_on(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_arduino_fan_on()
        self.status_bar.showMessage('Fan ON command sent to Arduino (Pin 8).', 2000)

    def _send_arduino_fan_off(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_arduino_fan_off()
        self.status_bar.showMessage('Fan OFF command sent to Arduino (Pin 8).', 2000)

    def _relay_config_changed(self, *_):
        self._update_arduino_delay_spin_states()
        self._push_relay_config()

    def _push_relay_config(self):
        if not hasattr(self, 'detection_worker'):
            return
        enabled = self.relay_enable_check.isChecked() if hasattr(self, 'relay_enable_check') else False
        trigger_cmd = self.relay_trigger_edit.text() if hasattr(self, 'relay_trigger_edit') else ''
        clear_cmd = self.relay_clear_edit.text() if hasattr(self, 'relay_clear_edit') else ''
        auto_clear = self.relay_auto_clear_check.isChecked() if hasattr(self, 'relay_auto_clear_check') else False
        clear_delay = self.relay_clear_delay_spin.value() if hasattr(self, 'relay_clear_delay_spin') else 1.0
        trigger_delay = self.relay_trigger_delay_spin.value() if hasattr(self, 'relay_trigger_delay_spin') else 0.0
        self.detection_worker.configure_relay(
            enabled,
            trigger_cmd,
            clear_cmd,
            auto_clear,
            clear_delay,
            trigger_delay,
        )

    def _send_relay_test_trigger(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_relay_trigger_test()
        self.status_bar.showMessage('Ejector ON command sent.', 2000)

    def _send_relay_test_clear(self):
        if serial is None:
            return
        if not self.arduino_manager.is_connected():
            self.status_bar.showMessage('Arduino not connected.', 2000)
            return
        self.detection_worker.send_relay_clear_now()
        self.status_bar.showMessage('Ejector OFF command sent.', 2000)

    def _update_arduino_delay_spin_states(self):
        trigger_spin = getattr(self, 'arduino_trigger_delay_spin', None)
        if trigger_spin is not None:
            trigger_spin.setEnabled(serial is not None)
        clear_spin = getattr(self, 'arduino_clear_delay_spin', None)
        if clear_spin is not None:
            clear_spin.setEnabled(serial is not None)
        relay_trigger_spin = getattr(self, 'relay_trigger_delay_spin', None)
        if relay_trigger_spin is not None:
            relay_trigger_spin.setEnabled(serial is not None)
        relay_clear_spin = getattr(self, 'relay_clear_delay_spin', None)
        if relay_clear_spin is not None:
            relay_clear_spin.setEnabled(serial is not None)

    def _create_status_bar(self):
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('Ready. Load a model or choose Color/Hybrid/YOLO mode.')
        self.fourcc_status_label = QLabel('Active FourCC: -')
        self.status_bar.addPermanentWidget(self.fourcc_status_label, 0)

    def _start_training_pipeline(self):
        if self.is_detection_running:
            QMessageBox.warning(self, 'Training Pipeline', 'Stop detection before starting training.')
            return
        if self.training_thread is not None and self.training_thread.isRunning():
            QMessageBox.information(self, 'Training Pipeline', 'Training pipeline is already running.')
            return
        scripts = [
            ('Data preprocessing', os.path.join('src', 'data_preprocessing.py')),
            ('Model training', os.path.join('src', 'train.py')),
        ]
        missing = [
            os.path.join(self.project_root, rel_path)
            for _, rel_path in scripts
            if not os.path.exists(os.path.join(self.project_root, rel_path))
        ]
        if missing:
            QMessageBox.critical(self, 'Training Pipeline', f'Script not found: {missing[0]}')
            return

        self.train_btn.setDisabled(True)
        self.status_bar.showMessage('Starting training pipeline...', 3000)
        self.training_thread = QThread()
        self.training_worker = TrainingWorker(scripts, self.project_root)
        self.training_worker.moveToThread(self.training_thread)
        self.training_thread.started.connect(self.training_worker.run)
        self.training_worker.progress.connect(self._on_training_progress)
        self.training_worker.error.connect(self._on_training_error)
        self.training_worker.finished.connect(self._on_training_finished)
        self.training_worker.finished.connect(self.training_thread.quit)
        self.training_worker.error.connect(self.training_thread.quit)
        self.training_worker.finished.connect(self.training_worker.deleteLater)
        self.training_worker.error.connect(self.training_worker.deleteLater)
        self.training_thread.finished.connect(self.training_thread.deleteLater)
        self.training_thread.finished.connect(self._on_training_thread_finished)
        self.training_thread.start()

    def _on_training_progress(self, message):
        self.status_bar.showMessage(message, 4000)

    def _on_training_error(self, message):
        self.status_bar.showMessage(message, 5000)
        QMessageBox.critical(self, 'Training Pipeline', message)

    def _on_training_finished(self):
        self.status_bar.showMessage('Training pipeline completed.', 5000)
        QMessageBox.information(self, 'Training Pipeline', 'Training pipeline completed successfully.')

    def _on_training_thread_finished(self):
        self.train_btn.setDisabled(False)
        self.training_thread = None
        self.training_worker = None

    def _browse_model(self):
        file_name, _ = QFileDialog.getOpenFileName(self, 'Open Model', '', 'PyTorch Model Files (*.pth)')
        if file_name: self._load_model_action(file_name)

    def _load_model_action(self, file_name):
        if self.detector.load_model(file_name):
            self.model_path_edit.setText(file_name)
            if 'cuda' in self.detector.device:
                try:
                    gpu_index = torch.cuda.current_device()
                except Exception:
                    gpu_index = 0
                disp = f"CUDA:{gpu_index} ({torch.cuda.get_device_name(gpu_index)})"
            else:
                disp = 'CPU'
            self.status_bar.showMessage(f"Model loaded on {disp}")
            self.start_btn.setDisabled(False); self.test_image_btn.setDisabled(False)
        else:
            self.model_path_edit.setText(''); self.status_bar.showMessage('Failed to load model.')
            if self.mode_combo.currentIndex() == 0:
                self.start_btn.setDisabled(True); self.test_image_btn.setDisabled(True)

    def _browse_yolo_model(self):
        file_name, _ = QFileDialog.getOpenFileName(
            self,
            'Open YOLO Model',
            '',
            'YOLO Model Files (*.pt *.onnx);;All Files (*.*)'
        )
        if file_name:
            self._load_yolo_model_action(file_name)

    def _load_yolo_model_action(self, file_name, notify=True):
        success, message = self.detector.load_yolo_model(file_name)
        if success:
            self.yolo_model_path_edit.setText(file_name)
            self.yolo_status_label.setText('Loaded')
            self.yolo_status_label.setStyleSheet('color: #27ae60; font-weight: bold;')
            self.yolo_enable_check.setEnabled(True)
            if notify:
                self.status_bar.showMessage(message, 4000)
        else:
            self.yolo_model_path_edit.setText('')
            self.yolo_status_label.setText('Load failed')
            self.yolo_status_label.setStyleSheet('color: #e74c3c; font-weight: bold;')
            self.yolo_enable_check.blockSignals(True)
            self.yolo_enable_check.setChecked(False)
            self.yolo_enable_check.blockSignals(False)
            self.yolo_enable_check.setEnabled(False)
            self.detector.set_yolo_enabled(False)
            if notify:
                self.status_bar.showMessage(message, 5000)
        return success

    def _toggle_yolo_detection(self, checked, notify=True):
        if checked and self.detector.yolo_model is None:
            if notify:
                self.status_bar.showMessage('Load a YOLO model before enabling detection.', 4000)
            self.yolo_enable_check.blockSignals(True)
            self.yolo_enable_check.setChecked(False)
            self.yolo_enable_check.blockSignals(False)
            return
        self.detector.set_yolo_enabled(checked)
        if checked:
            self.yolo_status_label.setText('Enabled')
            self.yolo_status_label.setStyleSheet('color: #27ae60; font-weight: bold;')
        else:
            if self.detector.yolo_model is None:
                self.yolo_status_label.setText('Not loaded')
                self.yolo_status_label.setStyleSheet('color: #d35400; font-weight: bold;')
            else:
                self.yolo_status_label.setText('Loaded')
                self.yolo_status_label.setStyleSheet('color: #27ae60; font-weight: bold;')
        if not self.is_detection_running and self.last_tested_image is not None and notify:
            self._reprocess_image()
        if notify:
            self.status_bar.showMessage(
                'YOLO detection enabled.' if checked else 'YOLO detection disabled.',
                3000
            )

    def _list_cameras(self):
        if getattr(self, 'is_monitor_running', False):
            if hasattr(self, 'status_bar'):
                self.status_bar.showMessage('Stop monitor before refreshing the camera list.', 3000)
            return
        previous_detect_index = self.cam_combo.currentIndex() if hasattr(self, 'cam_combo') else -1
        previous_monitor_index = self.monitor_cam_combo.currentIndex() if hasattr(self, 'monitor_cam_combo') else -1
        self.cam_combo.clear()
        if hasattr(self, 'monitor_cam_combo'):
            self.monitor_cam_combo.clear()
        prefer_backend = getattr(self, 'backend_combo', None)
        backend_label = prefer_backend.currentText() if prefer_backend else 'Auto'
        if backend_label == 'HuaTeng SDK':
            # Industrial camera driven via mvsdk; it never registers as an
            # OS multimedia device, so QMediaDevices can't see it.
            devices = mvsdk_capture.list_devices() if mvsdk_capture else []
            detection_cameras = [name for _, name in devices]
        else:
            detection_cameras = [d.description() or f'Camera {i}' for i, d in enumerate(QMediaDevices.videoInputs())]
        monitor_cameras = [d.description() or f'Camera {i}' for i, d in enumerate(QMediaDevices.videoInputs())]
        if not detection_cameras:
            self.cam_combo.addItem('No Camera Found')
        else:
            for description in detection_cameras:
                self.cam_combo.addItem(description)
        if hasattr(self, 'monitor_cam_combo'):
            if monitor_cameras:
                for description in monitor_cameras:
                    self.monitor_cam_combo.addItem(description)
            else:
                self.monitor_cam_combo.addItem('No Camera Found')
        if 0 <= previous_detect_index < self.cam_combo.count():
            self.cam_combo.setCurrentIndex(previous_detect_index)
        if hasattr(self, 'monitor_cam_combo') and 0 <= previous_monitor_index < self.monitor_cam_combo.count():
            self.monitor_cam_combo.setCurrentIndex(previous_monitor_index)
        if hasattr(self, 'status_bar'):
            self.status_bar.showMessage(
                f'Detection cameras: {len(detection_cameras)} ({backend_label}); '
                f'Monitor cameras: {len(monitor_cameras)} (normal).',
                3000,
            )
        if hasattr(self, 'start_monitor_btn'):
            self._toggle_monitor_controls()

    def _update_fourcc_combo_enabled(self):
        if not hasattr(self, 'fourcc_combo'):
            return
        # FourCC is a UVC/DirectShow concept (container/codec negotiated with
        # the OS). The HuaTeng SDK path talks to the sensor directly and its
        # ISP outputs BGR8/MONO8 with no such negotiation, so the selector
        # doesn't apply there.
        is_mvsdk = hasattr(self, 'backend_combo') and self.backend_combo.currentText() == 'HuaTeng SDK'
        self.fourcc_combo.setToolTip(
            'Not applicable for HuaTeng SDK cameras (no FourCC negotiation).' if is_mvsdk else ''
        )
        if is_mvsdk:
            self.fourcc_combo.setDisabled(True)
        elif not getattr(self, 'is_detection_running', False):
            self.fourcc_combo.setDisabled(False)

    def _format_exposure_label(self, value):
        if value <= -10:
            hint = 'Fast/Dark'
        elif value <= -7:
            hint = 'Fast'
        elif value <= -4:
            hint = 'Balanced'
        else:
            hint = 'Slow/Bright'
        return f'{value} ({hint})'

    def _trigger_white_balance_once(self):
        backend_choice = self.backend_combo.currentText() if hasattr(self, 'backend_combo') else 'Auto'
        if backend_choice != 'HuaTeng SDK':
            self.status_bar.showMessage('White balance is only available on the HuaTeng SDK camera backend.', 4000)
            return
        thread = getattr(self, 'video_thread', None)
        if thread is None or not thread.isRunning():
            self.status_bar.showMessage('Start detection first, then aim at empty rail and set white balance.', 4000)
            return
        thread.trigger_white_balance()
        self.status_bar.showMessage('White balance calibration requested — re-sample Hue1/2/3 afterwards.', 5000)

    def _update_mse_threshold(self, value):
        threshold = value / 10000.0
        self.thresh_label.setText(f"{threshold:.4f}"); self.detector.set_threshold(threshold); self._reprocess_image()
    def _update_cv_threshold(self, value):
        self.cv_thresh_label.setText(str(value)); self.detector.set_cv_threshold(value); self._reprocess_image()
    def _update_exposure(self, value):
        self.exposure_label.setText(self._format_exposure_label(value))
        if not hasattr(self, 'status_bar'):
            return
        if hasattr(self, 'video_thread') and self.is_detection_running and self.video_thread.isRunning():
            self.video_thread.set_exposure(value)
            self.status_bar.showMessage(f'Camera exposure set to {self._format_exposure_label(value)}.', 2500)
        else:
            self.status_bar.showMessage(
                f'Camera exposure set to {self._format_exposure_label(value)} (applies on next start).',
                2500
            )

    def _update_monitor_exposure(self, value):
        try:
            value = int(value)
        except (TypeError, ValueError):
            return
        self.monitor_exposure_value = value
        if hasattr(self, 'monitor_exposure_label'):
            self.monitor_exposure_label.setText(self._format_exposure_label(value))
        if hasattr(self, 'monitor_fourcc_status_label'):
            self.monitor_fourcc_status_label.setText(self._monitor_status_text())
        monitor_thread = getattr(self, 'monitor_video_thread', None)
        monitor_running = self.is_monitor_running and monitor_thread is not None and monitor_thread.isRunning()
        if monitor_running:
            monitor_thread.set_exposure(value)
            if hasattr(self, 'status_bar'):
                self.status_bar.showMessage(f'Monitor exposure set to {self._format_exposure_label(value)}.', 2500)
        elif hasattr(self, 'status_bar'):
            self.status_bar.showMessage(
                f'Monitor exposure set to {self._format_exposure_label(value)} (applies on next monitor start).',
                2500
            )
    def _update_yolo_confidence(self, value):
        conf = max(1, min(99, int(value))) / 100.0
        self.yolo_conf_label.setText(f"{conf:.2f}")
        self.detector.set_yolo_confidence(conf)
        self._reprocess_image()
    def _update_yolo_relay_confidence(self, value):
        conf = max(1, min(99, int(value))) / 100.0
        self.yolo_relay_conf_label.setText(f"{conf:.2f}")
        self.detector.set_yolo_relay_confidence(conf)
    def _update_capture_interval(self, value):
        if hasattr(self, 'detection_worker'):
            self.detection_worker.set_capture_interval(value)
    def _update_hue_tolerance(self, value):
        tolerance = max(0, min(20, int(value)))
        self.hue_tolerance_label.setText(str(tolerance))
        self.detector.set_hue_tolerance(tolerance)
        self._update_hsv_summary()
        self._reprocess_image()
    def _update_yolo_class_filter(self, text):
        self.detector.set_yolo_class_filter(text or "")
        status_label = getattr(self, 'yolo_class_filter_status', None)
        if status_label is not None:
            if self.detector.yolo_class_filter:
                count = len(self.detector.yolo_class_filter)
                status_label.setText(f"Filtering {count} class{'es' if count != 1 else ''}")
                status_label.setStyleSheet('color: #f1c40f;')
            else:
                status_label.setText('All classes')
                status_label.setStyleSheet('color: #bdc3c7;')
        self._reprocess_image()
    def _update_yolo_dangerous_classes(self, text):
        self.detector.set_yolo_dangerous_classes(text or "")
        status_label = getattr(self, 'yolo_danger_class_status', None)
        if status_label is not None:
            if self.detector.yolo_dangerous_classes:
                count = len(self.detector.yolo_dangerous_classes)
                status_label.setText(f"Danger: {count} class{'es' if count != 1 else ''}")
                status_label.setStyleSheet('color: #e74c3c;')
            else:
                status_label.setText('None')
                status_label.setStyleSheet('color: #bdc3c7;')
        self._reprocess_image()
    def _update_yolo_capture_classes(self, text):
        self.detector.set_yolo_capture_classes(text or "")
        status_label = getattr(self, 'yolo_capture_class_status', None)
        if status_label is not None:
            if self.detector.yolo_capture_classes:
                count = len(self.detector.yolo_capture_classes)
                status_label.setText(f"Capturing {count} class{'es' if count != 1 else ''}")
                status_label.setStyleSheet('color: #3498db;')
            else:
                status_label.setText('None')
                status_label.setStyleSheet('color: #bdc3c7;')
    def _update_yolo_relay_classes(self, text):
        self.detector.set_yolo_relay_classes(text or "")
        status_label = getattr(self, 'yolo_relay_class_status', None)
        if status_label is not None:
            if self.detector.yolo_relay_classes:
                count = len(self.detector.yolo_relay_classes)
                status_label.setText(f"Ejector on {count} class{'es' if count != 1 else ''}")
                status_label.setStyleSheet('color: #9b59b6;')
            else:
                status_label.setText('None')
                status_label.setStyleSheet('color: #bdc3c7;')
    def _update_contour_threshold(self, value):
        self.contour_label.setText(str(value)); self.detector.set_contour_threshold(value); self._reprocess_image()
    def _update_auto_save_status(self, checked):
        if checked:
            self.auto_save_status_label.setText('Enabled')
            self.auto_save_status_label.setStyleSheet('color: #27ae60; font-weight: bold;')
        else:
            self.auto_save_status_label.setText('Disabled')
            self.auto_save_status_label.setStyleSheet('color: #d35400; font-weight: bold;')
        self.status_bar.showMessage('Auto-save enabled.' if checked else 'Auto-save disabled.', 2000)

    def _update_beep_status(self, checked):
        if checked:
            self.status_bar.showMessage('Beep sound enabled.', 2000)
        else:
            self.status_bar.showMessage('Beep sound disabled.', 2000)
        if hasattr(self, 'detection_worker'):
            self.detection_worker.set_beep_enabled(checked)

    def _update_random_save_status(self, checked):
        if hasattr(self, 'detection_worker'):
            self.detection_worker.set_random_save_enabled(checked)
        self.status_bar.showMessage(
            'Random training capture enabled.' if checked else 'Random training capture disabled.',
            2000
        )

    def _toggle_center_marker(self, checked):
        self.center_marker_enabled = checked
        if hasattr(self, 'status_bar'):
            msg = 'Center marker enabled.' if checked else 'Center marker hidden.'
            self.status_bar.showMessage(msg, 2000)
        if not self.is_detection_running and self.last_tested_image is not None:
            self._reprocess_image()

    def _change_sample_target(self, idx):
        targets = {0: 'primary', 1: 'secondary', 2: 'tertiary'}
        self._current_sample_target = targets.get(idx, 'primary')
        self._update_hsv_sample_labels()

    def _toggle_hsv_target_lock(self, locked):
        self.hsv_target_locked = locked
        if hasattr(self, 'status_bar'):
            msg = 'Hue target locked; video sampling disabled.' if locked else 'Hue target unlocked; video sampling enabled.'
            self.status_bar.showMessage(msg, 2000)

    def _enable_hsv_controls(self, enabled: bool):
        for w in [self.h_low_slider, self.h_high_slider, self.s_min_slider, self.v_min_slider,
                  self.h_low_label, self.h_high_label, self.s_min_label, self.v_min_label,
                  self.h2_low_slider, self.h2_high_slider, self.s2_min_slider, self.v2_min_slider,
                  self.h2_low_label, self.h2_high_label, self.s2_min_label, self.v2_min_label,
                  self.h3_low_slider, self.h3_high_slider, self.s3_min_slider, self.v3_min_slider,
                  self.h3_low_label, self.h3_high_label, self.s3_min_label, self.v3_min_label,
                  self.hue_tolerance_slider, self.hue_tolerance_label]:
            w.setEnabled(enabled)
        if hasattr(self, 'hue1_enable_check'):
            self.hue1_enable_check.setEnabled(enabled)
        if hasattr(self, 'hue2_enable_check'):
            self.hue2_enable_check.setEnabled(enabled)
        if hasattr(self, 'hue3_enable_check'):
            self.hue3_enable_check.setEnabled(enabled)
        if hasattr(self, 'hsv_summary_label'):
            self.hsv_summary_label.setEnabled(True)
        if hasattr(self, 'hsv2_summary_label'):
            self.hsv2_summary_label.setEnabled(True)
        if hasattr(self, 'hsv3_summary_label'):
            self.hsv3_summary_label.setEnabled(True)

    def _mode_changed(self, idx):
        mode = ['reconstruction/model','color','hybrid','yolo'][idx]
        self.detector.set_mode({'reconstruction/model':'recon','color':'color','hybrid':'hybrid','yolo':'yolo'}[mode])
        self._enable_hsv_controls(idx in (1,2))
        self._update_hsv_summary()
        if idx in (1,2):
            self.start_btn.setDisabled(False); self.test_image_btn.setDisabled(False)
            if idx == 2 and not self.detector.has_reconstruction_model():
                self.status_bar.showMessage(
                    'Hybrid selected without a reconstruction model; detection will run in color-only mode.',
                    5000,
                )
        elif idx == 3:
            has_yolo = bool(self.yolo_model_path_edit.text())
            if has_yolo and hasattr(self, 'yolo_enable_check') and not self.yolo_enable_check.isChecked():
                self.yolo_enable_check.blockSignals(True)
                self.yolo_enable_check.setChecked(True)
                self.yolo_enable_check.blockSignals(False)
                self.detector.set_yolo_enabled(True)
            self.start_btn.setDisabled(not has_yolo); self.test_image_btn.setDisabled(not has_yolo)
        else:
            if not self.model_path_edit.text():
                self.start_btn.setDisabled(True); self.test_image_btn.setDisabled(True)
        self._reprocess_image()

    def _update_hsv(self, _):
        h_low = self.h_low_slider.value(); h_high = self.h_high_slider.value()
        if h_low > h_high:
            sender = self.sender()
            if sender is self.h_low_slider:
                self.h_high_slider.setValue(h_low); h_high = h_low
            else:
                self.h_low_slider.setValue(h_high); h_low = h_high
        s_min = self.s_min_slider.value(); v_min = self.v_min_slider.value()
        self.h_low_label.setText(str(h_low)); self.h_high_label.setText(str(h_high))
        self.s_min_label.setText(str(s_min)); self.v_min_label.setText(str(v_min))
        self.detector.set_hsv_thresholds(h_low=h_low, h_high=h_high, s_min=s_min, v_min=v_min)
        self._update_hsv_summary()
        self._reprocess_image()

    def _update_hsv_secondary(self, _):
        h_low = self.h2_low_slider.value(); h_high = self.h2_high_slider.value()
        if h_low > h_high:
            sender = self.sender()
            if sender is self.h2_low_slider:
                self.h2_high_slider.setValue(h_low); h_high = h_low
            else:
                self.h2_low_slider.setValue(h_high); h_low = h_high
        s_min = self.s2_min_slider.value(); v_min = self.v2_min_slider.value()
        self.h2_low_label.setText(str(h_low)); self.h2_high_label.setText(str(h_high))
        self.s2_min_label.setText(str(s_min)); self.v2_min_label.setText(str(v_min))
        self.detector.set_hsv_secondary(h_low=h_low, h_high=h_high, s_min=s_min, v_min=v_min)
        self._update_hsv2_summary()
        self._update_hsv3_summary()
        self._reprocess_image()

    def _update_hsv_tertiary(self, _):
        h_low = self.h3_low_slider.value(); h_high = self.h3_high_slider.value()
        if h_low > h_high:
            sender = self.sender()
            if sender is self.h3_low_slider:
                self.h3_high_slider.setValue(h_low); h_high = h_low
            else:
                self.h3_low_slider.setValue(h_high); h_low = h_high
        s_min = self.s3_min_slider.value(); v_min = self.v3_min_slider.value()
        self.h3_low_label.setText(str(h_low)); self.h3_high_label.setText(str(h_high))
        self.s3_min_label.setText(str(s_min)); self.v3_min_label.setText(str(v_min))
        self.detector.set_hsv_tertiary(h_low=h_low, h_high=h_high, s_min=s_min, v_min=v_min)
        self._update_hsv3_summary()
        self._reprocess_image()

    def _toggle_primary_hue_enabled(self, checked: bool):
        self.detector.set_primary_hue_enabled(checked)
        if hasattr(self, 'status_bar'):
            msg = 'Hue1 (Yellow) detection enabled.' if checked else 'Hue1 (Yellow) detection disabled.'
            self.status_bar.showMessage(msg, 2000)
        self._update_hsv_summary()
        self._reprocess_image()

    def _toggle_secondary_hue_enabled(self, checked: bool):
        self.detector.set_secondary_hue_enabled(checked)
        if hasattr(self, 'status_bar'):
            msg = 'Hue2 (Green) detection enabled.' if checked else 'Hue2 (Green) detection disabled.'
            self.status_bar.showMessage(msg, 2000)
        self._update_hsv2_summary()
        self._reprocess_image()

    def _toggle_tertiary_hue_enabled(self, checked: bool):
        self.detector.set_tertiary_hue_enabled(checked)
        if hasattr(self, 'status_bar'):
            msg = 'Hue3 (Blue) detection enabled.' if checked else 'Hue3 (Blue) detection disabled.'
            self.status_bar.showMessage(msg, 2000)
        self._update_hsv3_summary()
        self._reprocess_image()

    def _toggle_video_labels(self, checked: bool):
        self.show_video_labels = bool(checked)
        if hasattr(self, 'status_bar'):
            msg = 'Video labels shown.' if checked else 'Video labels hidden.'
            self.status_bar.showMessage(msg, 2000)
        if not self.is_detection_running and self.last_tested_image is not None:
            self._reprocess_image()

    def _update_hsv_summary(self):
        if not hasattr(self, 'hsv_summary_label'):
            return
        if not self.detector.primary_hue_enabled:
            self.hsv_summary_label.setText('Hue1 Disabled')
            self.hsv_summary_label.setStyleSheet(
                'padding: 6px 8px; border: 1px solid #555; border-radius: 5px; '
                'background-color: #333; color: #888; font-weight: bold; font-size: 10pt; min-height: 28px;'
            )
        else:
            h_low = self.h_low_slider.value(); h_high = self.h_high_slider.value()
            s_min = self.s_min_slider.value(); v_min = self.v_min_slider.value()
            tolerance = self.detector.hue_tolerance
            effective_low = max(0, h_low - tolerance)
            effective_high = min(179, h_high + tolerance)
            self.hsv_summary_label.setText(f'H {effective_low}-{effective_high} (Tol {tolerance}) | S >= {s_min} | V >= {v_min}')
            hue_mid = max(0, min(179, (h_low + h_high) // 2))
            sat_preview = max(s_min, min(255, s_min + (255 - s_min) // 2))
            val_preview = max(v_min, min(255, v_min + (255 - v_min) // 2))
            preview_color = QColor.fromHsv(hue_mid * 2, sat_preview, val_preview)
            text_color = '#000' if preview_color.value() > 160 else '#fff'
            self.hsv_summary_label.setStyleSheet(
                f'padding: 6px 8px; border: 1px solid #555; border-radius: 5px;'
                f'background-color: {preview_color.name()}; color: {text_color}; font-weight: bold; font-size: 10pt; min-height: 28px;'
            )
        self._update_hsv2_summary()
        self._update_hsv3_summary()

    def _update_hsv2_summary(self):
        if not hasattr(self, 'hsv2_summary_label'):
            return
        if not self.detector.secondary_hue_enabled:
            self.hsv2_summary_label.setText('Hue2 Disabled')
            self.hsv2_summary_label.setStyleSheet(
                'padding: 6px 8px; border: 1px solid #555; border-radius: 5px; '
                'background-color: #333; color: #888; font-weight: bold; font-size: 10pt; min-height: 28px;'
            )
            return
        h_low = self.h2_low_slider.value(); h_high = self.h2_high_slider.value()
        s_min = self.s2_min_slider.value(); v_min = self.v2_min_slider.value()
        tolerance = self.detector.hue_tolerance
        effective_low = max(0, h_low - tolerance)
        effective_high = min(179, h_high + tolerance)
        self.hsv2_summary_label.setText(f'H {effective_low}-{effective_high} (Tol {tolerance}) | S >= {s_min} | V >= {v_min}')
        hue_mid = max(0, min(179, (h_low + h_high) // 2))
        sat_preview = max(s_min, min(255, s_min + (255 - s_min) // 2))
        val_preview = max(v_min, min(255, v_min + (255 - v_min) // 2))
        preview_color = QColor.fromHsv(hue_mid * 2, sat_preview, val_preview)
        text_color = '#000' if preview_color.value() > 160 else '#fff'
        self.hsv2_summary_label.setStyleSheet(
            f'padding: 6px 8px; border: 1px solid #555; border-radius: 5px;'
            f'background-color: {preview_color.name()}; color: {text_color}; font-weight: bold; font-size: 10pt; min-height: 28px;'
        )

    def _update_hsv3_summary(self):
        if not hasattr(self, 'hsv3_summary_label'):
            return
        if not self.detector.tertiary_hue_enabled:
            self.hsv3_summary_label.setText('Hue3 Disabled')
            self.hsv3_summary_label.setStyleSheet(
                'padding: 6px 8px; border: 1px solid #555; border-radius: 5px; '
                'background-color: #333; color: #888; font-weight: bold; font-size: 10pt; min-height: 28px;'
            )
            return
        h_low = self.h3_low_slider.value(); h_high = self.h3_high_slider.value()
        s_min = self.s3_min_slider.value(); v_min = self.v3_min_slider.value()
        tolerance = self.detector.hue_tolerance
        effective_low = max(0, h_low - tolerance)
        effective_high = min(179, h_high + tolerance)
        self.hsv3_summary_label.setText(f'H {effective_low}-{effective_high} (Tol {tolerance}) | S >= {s_min} | V >= {v_min}')
        hue_mid = max(0, min(179, (h_low + h_high) // 2))
        sat_preview = max(s_min, min(255, s_min + (255 - s_min) // 2))
        val_preview = max(v_min, min(255, v_min + (255 - v_min) // 2))
        preview_color = QColor.fromHsv(hue_mid * 2, sat_preview, val_preview)
        text_color = '#000' if preview_color.value() > 160 else '#fff'
        self.hsv3_summary_label.setStyleSheet(
            f'padding: 6px 8px; border: 1px solid #555; border-radius: 5px;'
            f'background-color: {preview_color.name()}; color: {text_color}; font-weight: bold; font-size: 10pt; min-height: 28px;'
        )

    def _set_sample_label(self, label, title, sample):
        base_style = 'padding: 4px 8px; border: 1px solid #555; border-radius: 4px; background-color: #222; color: #f0f0f0;'
        if sample is None:
            label.setText(f'{title}: -')
            label.setStyleSheet(base_style)
            return
        h, s, v = (int(sample[0]), int(sample[1]), int(sample[2]))
        hue_qt = max(0, min(359, h * 2))
        qcolor = QColor.fromHsv(hue_qt, max(0, min(255, s)), max(0, min(255, v)))
        text_color = '#000' if qcolor.value() > 160 else '#fff'
        label.setText(f'{title}: H{h} S{s} V{v}')
        label.setStyleSheet(
            f'padding: 4px 8px; border: 1px solid #555; border-radius: 4px; '
            f'background-color: {qcolor.name()}; color: {text_color};'
        )

    def _update_hsv_sample_labels(self):
        if not hasattr(self, 'hsv_sample1_label'):
            return
        target = self._current_sample_target
        state = self._sample_state[target]
        target_name_map = {
            'primary': 'Hue1',
            'secondary': 'Hue2',
            'tertiary': 'Hue3'
        }
        target_name = target_name_map.get(target, 'Hue1')
        self._set_sample_label(self.hsv_sample1_label, f'Sample 1 ({target_name})', state['first'])
        self._set_sample_label(self.hsv_sample2_label, f'Sample 2 ({target_name})', state['second'])
        base_style = 'padding: 4px 8px; border: 1px solid #555; border-radius: 4px; background-color: #222; color: #f0f0f0;'
        if state['combined'] is None:
            self.hsv_sample_avg_label.setText(f'Combined ({target_name}): -')
            self.hsv_sample_avg_label.setStyleSheet(base_style)
        else:
            h_low, h_high, s_thr, v_thr = state['combined']
            hue_mid = max(0, min(179, (h_low + h_high) // 2))
            sat_preview = max(s_thr, min(255, s_thr + (255 - s_thr) // 2))
            val_preview = max(v_thr, min(255, v_thr + (255 - v_thr) // 2))
            preview_color = QColor.fromHsv(hue_mid * 2, sat_preview, val_preview)
            text_color = '#000' if preview_color.value() > 160 else '#fff'
            self.hsv_sample_avg_label.setText(f'Combined ({target_name}): H{h_low}-{h_high} | S>={s_thr} | V>={v_thr}')
            self.hsv_sample_avg_label.setStyleSheet(
                f'padding: 4px 8px; border: 1px solid #555; border-radius: 4px; '
                f'background-color: {preview_color.name()}; color: {text_color};'
            )

    def _apply_sampled_hsv(self, h_cv, s, v, target='primary'):
        h_cv = int(max(0, min(179, h_cv)))
        s = int(max(0, min(255, s)))
        v = int(max(0, min(255, v)))
        if target == 'primary':
            low_slider, high_slider = self.h_low_slider, self.h_high_slider
            s_slider, v_slider = self.s_min_slider, self.v_min_slider
            updater = self._update_hsv
        elif target == 'secondary':
            low_slider, high_slider = self.h2_low_slider, self.h2_high_slider
            s_slider, v_slider = self.s2_min_slider, self.v2_min_slider
            updater = self._update_hsv_secondary
        else:
            low_slider, high_slider = self.h3_low_slider, self.h3_high_slider
            s_slider, v_slider = self.s3_min_slider, self.v3_min_slider
            updater = self._update_hsv_tertiary

        current_span = max(2, high_slider.value() - low_slider.value())
        half_span = current_span // 2
        new_low = max(0, min(179, h_cv - half_span))
        new_high = max(0, min(179, h_cv + half_span))
        updates = (
            (low_slider, new_low),
            (high_slider, new_high),
            (s_slider, s),
            (v_slider, v),
        )
        for slider, value in updates:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)
        updater(None)

    def _apply_dual_samples(self, sample_a, sample_b, target='primary'):
        h_vals = [int(sample_a[0]), int(sample_b[0])]
        s_vals = [int(sample_a[1]), int(sample_b[1])]
        v_vals = [int(sample_a[2]), int(sample_b[2])]

        h1, h2 = h_vals
        diff = abs(h1 - h2)
        if diff > 90 and ((min(h_vals) < 20 and max(h_vals) > 159) or diff >= 120):
            h_low = 0
            h_high = 179
        else:
            h_low = min(h_vals)
            h_high = max(h_vals)
        margin = 5
        h_low = max(0, h_low - margin)
        h_high = min(179, h_high + margin)
        if h_high < h_low:
            h_low, h_high = h_high, h_low
        if h_high - h_low < 2:
            h_high = min(179, h_low + 2)

        s_thr = max(0, min(s_vals) - 20)
        v_thr = max(0, min(v_vals) - 20)
        s_thr = min(255, s_thr)
        v_thr = min(255, v_thr)

        if target == 'primary':
            updates = (
                (self.h_low_slider, h_low),
                (self.h_high_slider, h_high),
                (self.s_min_slider, s_thr),
                (self.v_min_slider, v_thr),
            )
            updater = self._update_hsv
        elif target == 'secondary':
            updates = (
                (self.h2_low_slider, h_low),
                (self.h2_high_slider, h_high),
                (self.s2_min_slider, s_thr),
                (self.v2_min_slider, v_thr),
            )
            updater = self._update_hsv_secondary
        else:
            updates = (
                (self.h3_low_slider, h_low),
                (self.h3_high_slider, h_high),
                (self.s3_min_slider, s_thr),
                (self.v3_min_slider, v_thr),
            )
            updater = self._update_hsv_tertiary
        for slider, value in updates:
            slider.blockSignals(True)
            slider.setValue(int(value))
            slider.blockSignals(False)
        updater(None)
        return (int(h_low), int(h_high), int(s_thr), int(v_thr))

    def _handle_video_click(self, x, y):
        if self.hsv_target_locked:
            if hasattr(self, 'status_bar'):
                self.status_bar.showMessage('Hue target lock is enabled; click ignored.', 2000)
            return
        if self.mode_combo.currentIndex() not in (1,2):
            return
        frame = None
        if self.is_detection_running and self.current_frame is not None:
            frame = self.current_frame
        elif not self.is_detection_running and self.last_tested_image is not None:
            frame = self.last_tested_image
        if frame is None:
            return
        pixmap = self.video_window.video_label.pixmap()
        if pixmap is None or pixmap.isNull():
            return
        pix_w, pix_h = pixmap.width(), pixmap.height()
        label_w, label_h = self.video_window.video_label.width(), self.video_window.video_label.height()
        offset_x = max(0.0, (label_w - pix_w) / 2.0)
        offset_y = max(0.0, (label_h - pix_h) / 2.0)
        img_x = x - offset_x
        img_y = y - offset_y
        if img_x < 0 or img_y < 0 or img_x >= pix_w or img_y >= pix_h:
            return
        frame_h, frame_w = frame.shape[:2]
        sample_x = int(np.clip((img_x / pix_w) * frame_w, 0, frame_w - 1))
        sample_y = int(np.clip((img_y / pix_h) * frame_h, 0, frame_h - 1))
        patch = frame[sample_y:sample_y+1, sample_x:sample_x+1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[0, 0]
        sample = (int(hsv[0]), int(hsv[1]), int(hsv[2]))
        now = time.time()
        target_index = self.hsv_target_combo.currentIndex()
        target_map = {0: 'primary', 1: 'secondary', 2: 'tertiary'}
        target = target_map.get(target_index, 'primary')
        state = self._sample_state[target]
        target_name_lookup = {
            'primary': 'Hue1 (Yellow)',
            'secondary': 'Hue2 (Green)',
            'tertiary': 'Hue3 (Blue)',
        }
        target_name = target_name_lookup.get(target, 'Hue1 (Yellow)')
        self._current_sample_target = target
        if state['pending'] is not None and (now - state['timestamp']) > 6.0:
            state['pending'] = None
            state['timestamp'] = 0.0
            state['first'] = None
            state['second'] = None
            state['combined'] = None
        if state['pending'] is None:
            state['pending'] = sample
            state['timestamp'] = now
            state['first'] = sample
            state['second'] = None
            state['combined'] = None
            self._apply_sampled_hsv(*sample, target=target)
            self._update_hsv_sample_labels()
            self.status_bar.showMessage(
                f'[{target_name}] HSV sample at ({sample_x},{sample_y}) -> H:{sample[0]} S:{sample[1]} V:{sample[2]} (click another point within 6s to average)',
                5000,
            )
        else:
            first_sample = state['pending']
            state['second'] = sample
            combined = self._apply_dual_samples(first_sample, sample, target=target)
            state['pending'] = None
            state['timestamp'] = 0.0
            state['combined'] = combined
            self._update_hsv_sample_labels()
            self.status_bar.showMessage(
                f'[{target_name}] Combined HSV from two samples -> H:{combined[0]}-{combined[1]} | S>={combined[2]} | V>={combined[3]}',
                5000,
            )

    def _start_detection(self):
        start_time_total = time.time()
        print(f"\n[LOG {start_time_total:.2f}] 'Start Detection' button clicked.")
        self._cancel_danger_clear_sequence(stop_fan=True)

        if self.cam_combo.currentText() == 'No Camera Found':
            self.status_bar.showMessage('Error: No camera selected or found.'); return
        backend_choice = self.backend_combo.currentText() if hasattr(self, 'backend_combo') else 'Auto'
        detection_uses_normal_camera = backend_choice != 'HuaTeng SDK'
        if (
            detection_uses_normal_camera
            and self.is_monitor_running
            and hasattr(self, 'monitor_cam_combo')
            and self.cam_combo.currentIndex() == self.monitor_cam_combo.currentIndex()
        ):
            self.status_bar.showMessage('Detection camera must be different from the running monitor camera.', 5000); return
        runtime_device_message = self.detector.get_detection_runtime_message()
        self.last_tested_image = None
        self.status_bar.showMessage(f'Starting detection... Running on {runtime_device_message}')
        print(f"[LOG {time.time():.2f}] Detection runtime device: {runtime_device_message}")
        self.detection_elapsed_total = 0.0
        self.detection_timer_start = time.time()
        self.frame_count = 0; self.start_time = time.time(); self.detection_worker.reset_counter(force_clear=True)
        res_text = self.res_combo.currentText()
        resolution = tuple(map(int, res_text.lower().split('x'))) if res_text != 'Source/Native' else None
        fps_text = self.fps_combo.currentText(); fps_limit = int(fps_text) if fps_text != 'Uncapped' else None
        fourcc_choice = self.fourcc_combo.currentText() if hasattr(self, 'fourcc_combo') else 'Auto'
        preferred_fourcc = None if not fourcc_choice or fourcc_choice == 'Auto' else fourcc_choice
        exposure_value = self.exposure_slider.value() if hasattr(self, 'exposure_slider') else None

        print(f"[LOG {time.time():.2f}] Creating VideoThread with backend {backend_choice}...")
        print(f"[LOG {time.time():.2f}] Preferred FOURCC selection: {fourcc_choice}")
        if hasattr(self, 'fourcc_status_label'):
            self.fourcc_status_label.setText('Active FourCC: Connecting...')
        self.video_thread = VideoThread(
            camera_index=self.cam_combo.currentIndex(),
            resolution=resolution,
            fps_limit=fps_limit,
            prefer_backend=backend_choice,
            preferred_fourcc=preferred_fourcc,
            exposure_value=exposure_value
        )
        self.video_thread.change_pixmap_signal.connect(self._handle_detection_camera_frame)
        self.video_thread.fourcc_signal.connect(self._update_fourcc_label)
        
        print(f"[LOG {time.time():.2f}] Starting VideoThread...")
        self.video_thread.start()
        
        self.is_detection_running = True
        self.is_paused = False
        self.start_time = time.time()
        self.frame_count = 0
        self._toggle_controls(False)
        print(f"[LOG {time.time():.2f}] _start_detection function finished. Total time: {time.time() - start_time_total:.4f} seconds.")

    def _pause_detection(self):
        if not self.is_detection_running or self.is_paused:
            return
        self.is_paused = True
        self._last_paused_live_display_time = 0.0
        if self.detection_timer_start:
            self.detection_elapsed_total += time.time() - self.detection_timer_start
            self.detection_timer_start = None
        self.frame_count = 0
        self.start_time = time.time()
        self.status_bar.showMessage('Detection paused.')
        self._toggle_controls(False)

    def _resume_detection(self, *args, reset_danger_alarm=True):
        if not self.is_detection_running or not self.is_paused:
            return
        if hasattr(self, 'detection_worker'):
            self.detection_worker.reset_service_breaker()
            if reset_danger_alarm:
                self.detection_worker.reset_danger_alarm()
        if hasattr(self, 'video_thread') and self.video_thread.isRunning():
            self.video_thread.resume()
        self.is_paused = False
        self._last_paused_live_display_time = 0.0
        self.detection_timer_start = time.time()
        self.frame_count = 0
        self.start_time = time.time()
        self.status_bar.showMessage('Detection resumed.')
        self._toggle_controls(False)

    def _stop_detection(self, *args, show_summary=True):
        self._cancel_danger_clear_sequence(stop_fan=True)
        was_running = self.is_detection_running
        if was_running and not self.is_paused and self.detection_timer_start:
            self.detection_elapsed_total += time.time() - self.detection_timer_start
            self.detection_timer_start = None
        if hasattr(self,'video_thread') and self.video_thread.isRunning(): self.video_thread.stop()
        self.is_detection_running = False
        self.is_paused = False
        if self.last_tested_image is None and (self.video_window.video_label.pixmap() is None or self.video_window.video_label.pixmap().isNull()):
            self.video_window.video_label.setText("Press 'Start Detection' or 'Test Image' to begin")
        if hasattr(self, 'fourcc_status_label'):
            self.fourcc_status_label.setText('Active FourCC: -')
        self.status_bar.showMessage('Detection stopped.'); self._toggle_controls(True)
        if show_summary and was_running:
            self._show_detection_summary()

    def _toggle_controls(self, enable):
        running = not enable
        paused = self.is_paused if running else False

        self.start_btn.setDisabled(running)
        self.pause_btn.setDisabled((not running) or paused)
        self.resume_btn.setDisabled((not running) or (not paused))
        self.stop_btn.setDisabled(not running)

        allow_config = enable
        self.browse_btn.setDisabled(not allow_config); self.cam_combo.setDisabled(not allow_config)
        self.res_combo.setDisabled(not allow_config); self.list_cam_btn.setDisabled(not allow_config); self.test_image_btn.setDisabled(not allow_config)
        if hasattr(self, 'backend_combo'):
            self.backend_combo.setDisabled(not allow_config)
        if hasattr(self, 'fourcc_combo'):
            self.fourcc_combo.setDisabled(not allow_config)
            self._update_fourcc_combo_enabled()
        self.capture_btn.setDisabled((not running) or paused)
        self.fps_combo.setDisabled(not allow_config)
        hue_controls_allowed = allow_config and (self.mode_combo.currentIndex() in (1,2) if hasattr(self, 'mode_combo') else False)
        if hasattr(self, 'hue1_enable_check'):
            self.hue1_enable_check.setDisabled(not hue_controls_allowed)
        if hasattr(self, 'hue2_enable_check'):
            self.hue2_enable_check.setDisabled(not hue_controls_allowed)
        if hasattr(self, 'hue3_enable_check'):
            self.hue3_enable_check.setDisabled(not hue_controls_allowed)

    @pyqtSlot(str)
    def _update_fourcc_label(self, mode_text):
        if hasattr(self, 'fourcc_status_label'):
            self.fourcc_status_label.setText(f'Active FourCC: {mode_text}')

    @pyqtSlot(str)
    def _update_monitor_fourcc_label(self, mode_text):
        if mode_text and mode_text != '-':
            self.monitor_active_fourcc_text = mode_text
        else:
            self.monitor_active_fourcc_text = self.monitor_preferred_fourcc
        if hasattr(self, 'monitor_fourcc_status_label'):
            self.monitor_fourcc_status_label.setText(self._monitor_status_text())

    def _monitor_status_text(self):
        exposure_value = getattr(self, 'monitor_exposure_value', 0)
        fourcc_text = getattr(self, 'monitor_active_fourcc_text', self.monitor_preferred_fourcc)
        return f'Monitor: 1280x720 @ 30fps | Exp {exposure_value} | {fourcc_text}'

    def _toggle_monitor_controls(self):
        running = bool(getattr(self, 'is_monitor_running', False))
        has_camera = (
            hasattr(self, 'monitor_cam_combo')
            and self.monitor_cam_combo.count() > 0
            and self.monitor_cam_combo.currentText() != 'No Camera Found'
        )
        if hasattr(self, 'start_monitor_btn'):
            self.start_monitor_btn.setDisabled(running or not has_camera)
        if hasattr(self, 'stop_monitor_btn'):
            self.stop_monitor_btn.setDisabled(not running)
        if hasattr(self, 'monitor_cam_combo'):
            self.monitor_cam_combo.setDisabled(running)

    def _start_monitor(self):
        if self.is_monitor_running:
            return
        if not hasattr(self, 'monitor_cam_combo') or self.monitor_cam_combo.currentText() == 'No Camera Found':
            self.status_bar.showMessage('Error: No monitor camera selected or found.', 3000)
            return
        monitor_index = self.monitor_cam_combo.currentIndex()
        detection_backend = self.backend_combo.currentText() if hasattr(self, 'backend_combo') else 'Auto'
        detection_uses_normal_camera = detection_backend != 'HuaTeng SDK'
        if self.is_detection_running and detection_uses_normal_camera and monitor_index == self.cam_combo.currentIndex():
            self.status_bar.showMessage('Monitor camera must be different from the detection camera while detection is running.', 5000)
            return
        resolution = self.monitor_resolution
        fps_limit = self.monitor_fps_limit
        backend_choice = 'DSHOW'
        preferred_fourcc = self.monitor_preferred_fourcc
        exposure_value = self.monitor_exposure_value

        self.monitor_window.show()
        self.monitor_window.raise_()
        self.monitor_window.activateWindow()
        self.monitor_window.video_label.setText(
            f'Connecting monitor camera: 1280x720 @ 30fps, exposure {exposure_value}, NV12...'
        )
        self._update_monitor_fourcc_label('Connecting NV12')
        print(
            f"[LOG {time.time():.2f}] Starting monitor camera {monitor_index} "
            f"with fixed 1280x720 @ 30fps, exposure {exposure_value}, NV12 FourCC."
        )

        self.monitor_video_thread = VideoThread(
            camera_index=monitor_index,
            resolution=resolution,
            fps_limit=fps_limit,
            prefer_backend=backend_choice,
            preferred_fourcc=preferred_fourcc,
            exposure_value=exposure_value
        )
        self.monitor_video_thread.change_pixmap_signal.connect(self.display_monitor_frame)
        self.monitor_video_thread.fourcc_signal.connect(self._update_monitor_fourcc_label)
        self.monitor_video_thread.finished.connect(self._handle_monitor_thread_finished)
        self.is_monitor_running = True
        self._toggle_monitor_controls()
        self.monitor_video_thread.start()
        self.status_bar.showMessage('Monitor live view started.', 3000)

    def _stop_monitor(self, *args, notify=True):
        was_running = bool(getattr(self, 'is_monitor_running', False))
        thread = getattr(self, 'monitor_video_thread', None)
        if thread is not None and thread.isRunning():
            thread.stop()
        self.monitor_video_thread = None
        self.is_monitor_running = False
        if hasattr(self, 'monitor_window'):
            self.monitor_window.video_label.setText("Press 'Start Monitor' to begin")
        self._update_monitor_fourcc_label('-')
        self._toggle_monitor_controls()
        if notify and was_running and hasattr(self, 'status_bar'):
            self.status_bar.showMessage('Monitor live view stopped.', 3000)

    @pyqtSlot()
    def _handle_monitor_thread_finished(self):
        if self.is_monitor_running:
            self.monitor_video_thread = None
            self.is_monitor_running = False
            if hasattr(self, 'monitor_window'):
                self.monitor_window.video_label.setText("Press 'Start Monitor' to begin")
            self._update_monitor_fourcc_label('Unavailable')
            self._toggle_monitor_controls()

    @pyqtSlot(np.ndarray)
    def display_monitor_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        target_size = self.monitor_window.video_label.size()
        if target_size.width() <= 1 or target_size.height() <= 1:
            target_size = self.monitor_window.size()
        pixmap = pixmap.scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.monitor_window.video_label.setPixmap(pixmap)

    def _capture_image(self):
        if not self.is_detection_running or self.is_paused or self.current_frame is None:
            self.status_bar.showMessage('Capture only available during live detection.', 3000); return
        original_frame = self.current_frame.copy()
        processed_frame, _, _, _ = self.detector.process_frame(original_frame.copy())
        anomaly_count = self.detection_worker.anomaly_count
        h,w,_ = processed_frame.shape; margin = 10
        fps_text = f'FPS: {self.fps:.2f}'; cv2.putText(processed_frame, fps_text, (margin, h-margin), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 2)
        res_text = f'{w}x{h}'; (res_w,_),_ = cv2.getTextSize(res_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 2); cv2.putText(processed_frame, res_text, (w-res_w-margin, h-margin), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 2)
        det_text = f'Detections: {anomaly_count}'; (det_w,_),_ = cv2.getTextSize(det_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3); cv2.putText(processed_frame, det_text, (w-det_w-margin, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
        ts = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]; fname = f'capture_{ts}.png'
        det_dir = os.path.join('output','captures_detected'); ori_dir = os.path.join('output','captures_original')
        os.makedirs(det_dir, exist_ok=True); os.makedirs(ori_dir, exist_ok=True)
        cv2.imwrite(os.path.join(det_dir,fname), processed_frame); cv2.imwrite(os.path.join(ori_dir,fname), original_frame)
        self.status_bar.showMessage(f'Image captured and saved as {fname}', 4000)

    def _clear_output_folder(self):
        was_running = self.is_detection_running
        if was_running:
            self._stop_detection(show_summary=False)
        reply = QMessageBox.question(
            self,
            'Confirm Delete',
            'Delete the entire output folder and ALL its contents?',
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No
        )
        if reply != QMessageBox.StandardButton.Yes:
            if was_running:
                self._start_detection()
            return
        try:
            out_dir = 'output'
            if os.path.exists(out_dir):
                shutil.rmtree(out_dir)
            os.makedirs(os.path.join(out_dir, 'detections'), exist_ok=True)
            os.makedirs(os.path.join(out_dir, 'original'), exist_ok=True)
            os.makedirs(os.path.join(out_dir, 'captures_detected'), exist_ok=True)
            os.makedirs(os.path.join(out_dir, 'captures_original'), exist_ok=True)
            os.makedirs(os.path.join(out_dir, 'danger_delayed'), exist_ok=True)
            self.status_bar.showMessage('Cleared ENTIRE output folder.', 3000)
        except Exception as e:
            self.status_bar.showMessage(f'Failed to clear output: {e}', 5000)
        finally:
            if was_running:
                self._start_detection()

    def _compute_focus_measure(self, frame, roi_fraction: float = 0.25):
        """Return focus value and ROI rectangle (x1,y1,x2,y2) using variance of Laplacian."""
        if frame is None or frame.size == 0:
            return 0.0, None
        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return 0.0, None
        roi_fraction = max(0.05, min(0.5, roi_fraction))
        roi_w = max(16, int(w * roi_fraction))
        roi_h = max(16, int(h * roi_fraction))
        x1 = max(0, (w - roi_w) // 2)
        y1 = max(0, (h - roi_h) // 2)
        x2 = min(w, x1 + roi_w)
        y2 = min(h, y1 + roi_h)
        if x2 <= x1 or y2 <= y1:
            return 0.0, None
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0, None
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        focus_value = cv2.Laplacian(gray, cv2.CV_64F).var()
        return float(focus_value), (x1, y1, x2, y2)

    def _draw_focus_overlay(self, frame, focus_value: float, roi_rect):
        if frame is None or frame.size == 0:
            return
        if not getattr(self, 'show_video_labels', True):
            return
        h, w = frame.shape[:2]
        margin = 12
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        text = f'Focus (center): {focus_value:6.1f}'
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x = margin
        y = margin + text_h
        cv2.rectangle(
            frame,
            (x - 6, y - text_h - 6),
            (x + text_w + 6, y + baseline + 6),
            (0, 0, 0),
            -1
        )
        cv2.putText(frame, text, (x, y), font, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)
        if roi_rect:
            cv2.rectangle(frame, (roi_rect[0], roi_rect[1]), (roi_rect[2], roi_rect[3]), (0, 255, 255), 2)

    def _test_image(self):
        if self.is_detection_running: self._stop_detection(show_summary=False)
        file_name, _ = QFileDialog.getOpenFileName(self, 'Open Image', '', 'Image Files (*.png *.jpg *.jpeg *.bmp)')
        if not file_name: return
        cv_img = cv2.imread(file_name)
        if cv_img is None:
            self.status_bar.showMessage('Error: Could not read image file', 4000); self.last_tested_image = None; return
        self.status_bar.showMessage(f'Loaded image: {os.path.basename(file_name)}'); self.last_tested_image = cv_img; self._reprocess_image()

    def _apply_visual_guides(self, frame):
        if frame is None or frame.size == 0:
            return
        if not self.center_marker_enabled:
            return
        h, w = frame.shape[:2]
        if h == 0 or w == 0:
            return
        thickness = max(1, min(w, h) // 200)
        guide_color = (0, 165, 255)
        marker_color = (0, 255, 255)

        if self.center_marker_enabled:
            cx, cy = w // 2, h // 2
            arm = max(thickness * 8, int(min(w, h) * 0.06))
            cv2.line(frame, (cx - arm, cy), (cx + arm, cy), marker_color, thickness)
            cv2.line(frame, (cx, cy - arm), (cx, cy + arm), marker_color, thickness)
            cv2.circle(frame, (cx, cy), max(2, thickness * 2), marker_color, -1)

    def _reprocess_image(self):
        if self.last_tested_image is None or self.is_detection_running: return
        if hasattr(self, 'mode_combo'):
            mode_idx = self.mode_combo.currentIndex()
            mode_key = {0: 'recon', 1: 'color', 2: 'hybrid', 3: 'yolo'}.get(mode_idx, 'recon')
            self.detector.set_mode(mode_key)
            if mode_key == 'yolo':
                has_yolo = bool(getattr(self, 'yolo_model_path_edit', None) and self.yolo_model_path_edit.text())
                if has_yolo and hasattr(self, 'yolo_enable_check') and not self.yolo_enable_check.isChecked():
                    self.yolo_enable_check.blockSignals(True)
                    self.yolo_enable_check.setChecked(True)
                    self.yolo_enable_check.blockSignals(False)
                    self.detector.set_yolo_enabled(True)
        self.current_frame = self.last_tested_image.copy()
        if hasattr(self, 'detection_worker'):
            processed_frame, _, mse, is_anomaly, detection_count = self.detection_worker.preview_detection(
                self.last_tested_image.copy()
            )
        else:
            processed_frame, mse, is_anomaly, contours = self.detector.process_frame(self.last_tested_image.copy())
            detection_count = len(contours) if contours else 0
        runtime_status = self.detector.consume_runtime_status_message()
        if runtime_status:
            self.status_bar.showMessage(runtime_status, 5000)
        show_labels = getattr(self, 'show_video_labels', True)
        if detection_count > 0 and show_labels:
            h,w,_ = processed_frame.shape; text=f'Detections: {detection_count}'; (tw,_),_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
            cv2.putText(processed_frame, text, (w-tw-10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
        mode_map = {'recon':'Recon','color':'HSV','hybrid':'Hybrid','yolo':'YOLO'}; mode = mode_map[self.detector.mode]
        self.status_bar.showMessage(
            f"Last Image Test | Mode: {mode} | MSE: {mse:.4f} | Detections: {detection_count} | Anomaly: {'Yes' if is_anomaly else 'No'}"
        )
        focus_value, roi_rect = self._compute_focus_measure(self.current_frame)
        self.focus_measure = focus_value
        self._apply_visual_guides(processed_frame)
        if show_labels:
            self._draw_focus_overlay(processed_frame, focus_value, None)
        pixmap = self.convert_cv_qt(processed_frame)
        self.video_window.video_label.setPixmap(pixmap)
        self._last_pixmap_size = (pixmap.width(), pixmap.height())

    def _handle_zoom(self, delta):
        if delta > 0:
            self.zoom_level *= 1.1
        else:
            self.zoom_level /= 1.1
        self.zoom_level = max(1.0, min(self.zoom_level, 10.0)) # Clamp zoom level
        if self.zoom_level == 1.0:
            self.pan_offset = QPoint(0,0) # Reset pan on zoom out
        if not self.is_detection_running:
            self._reprocess_image()

    def _handle_pan(self, dx, dy):
        # Introduce a sensitivity factor for smoother panning
        sensitivity = 0.5
        self.pan_offset.setX(self.pan_offset.x() + int(dx * sensitivity))
        self.pan_offset.setY(self.pan_offset.y() + int(dy * sensitivity))
        if not self.is_detection_running:
            self._reprocess_image()


    @pyqtSlot(np.ndarray)
    def _handle_detection_camera_frame(self, frame):
        if not self.is_detection_running:
            return
        if self.is_paused:
            self.display_paused_live_frame(frame)
            return
        self.detection_frame_ready.emit(frame)

    def display_paused_live_frame(self, frame):
        now = time.time()
        if now - self._last_paused_live_display_time < (1.0 / 30.0):
            return
        self._last_paused_live_display_time = now
        live_frame = frame.copy()
        self.current_frame = live_frame.copy()
        focus_value, roi_rect = self._compute_focus_measure(live_frame)
        self.focus_measure = focus_value
        self._apply_visual_guides(live_frame)
        if getattr(self, 'show_video_labels', True):
            h, w = live_frame.shape[:2]
            self._draw_focus_overlay(live_frame, focus_value, None)
            paused_text = 'LIVE VIEW ONLY - DETECTION PAUSED'
            paused_font = cv2.FONT_HERSHEY_SIMPLEX
            paused_scale = 1.0
            paused_thickness = 2
            (paused_w, paused_h), _ = cv2.getTextSize(paused_text, paused_font, paused_scale, paused_thickness)
            paused_x = max(10, w - paused_w - 20)
            paused_y = max(42, paused_h + 12)
            cv2.putText(
                live_frame,
                paused_text,
                (paused_x, paused_y),
                paused_font,
                paused_scale,
                (0, 255, 0),
                paused_thickness,
                cv2.LINE_AA,
            )
            cv2.putText(
                live_frame,
                f'{w}x{h}',
                (10, h - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
        pixmap = self.convert_cv_qt(live_frame)
        self.video_window.video_label.setPixmap(pixmap)
        self._last_pixmap_size = (pixmap.width(), pixmap.height())

    @pyqtSlot(np.ndarray, np.ndarray, float, bool, int)
    def display_processed_frame(self, processed_frame, original_frame, mse, is_anomaly, anomaly_count):
        if self.is_paused:
            return
        self.current_frame = original_frame
        self.frame_count += 1; elapsed = time.time() - self.start_time
        if elapsed > 1.0:
            self.fps = self.frame_count/elapsed; self.frame_count = 0; self.start_time = time.time()
        show_labels = getattr(self, 'show_video_labels', True)
        if show_labels:
            h,w,_ = processed_frame.shape; margin = 10
            cv2.putText(processed_frame, f'FPS: {self.fps:.2f}', (margin, h-margin), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
            res_text = f'{w}x{h}'; (rw,_),_ = cv2.getTextSize(res_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
            cv2.putText(processed_frame, res_text, (w-rw-margin, h-margin), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)
            det_text = f'Detections: {anomaly_count}'; (dw,_),_ = cv2.getTextSize(det_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)
            cv2.putText(processed_frame, det_text, (w-dw-margin, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0,0,255), 3)
        focus_value, roi_rect = self._compute_focus_measure(original_frame)
        self.focus_measure = focus_value
        self._apply_visual_guides(processed_frame)
        if show_labels:
            self._draw_focus_overlay(processed_frame, focus_value, None)
        pixmap = self.convert_cv_qt(processed_frame)
        self.video_window.video_label.setPixmap(pixmap)
        self._last_pixmap_size = (pixmap.width(), pixmap.height())

    def convert_cv_qt(self, cv_img):
        rgb = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape; bytes_per_line = ch*w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
        target_size = self.video_window.video_label.size()
        if target_size.width() <= 1 or target_size.height() <= 1:
            target_size = self.video_window.size()
        pixmap = QPixmap.fromImage(qimg)
        if self.zoom_level > 1.0:
            w, h = pixmap.width(), pixmap.height()
            zoom_w, zoom_h = int(w / self.zoom_level), int(h / self.zoom_level)

            # Apply panning
            center_x = w // 2 - self.pan_offset.x()
            center_y = h // 2 - self.pan_offset.y()

            # Calculate crop coordinates
            crop_x = center_x - zoom_w // 2
            crop_y = center_y - zoom_h // 2

            # Clamp crop coordinates to be within image bounds
            crop_x = max(0, min(crop_x, w - zoom_w))
            crop_y = max(0, min(crop_y, h - zoom_h))

            # Update pan offset to reflect clamping
            self.pan_offset.setX(w // 2 - (crop_x + zoom_w // 2))
            self.pan_offset.setY(h // 2 - (crop_y + zoom_h // 2))


            pixmap = pixmap.copy(crop_x, crop_y, zoom_w, zoom_h)
        return pixmap.scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)

    def _save_settings_clicked(self):
        try:
            self._save_settings()
        except Exception as err:
            self.status_bar.showMessage(f'Failed to save settings: {err}', 5000)
            return
        self.status_bar.showMessage('Settings saved to config.ini.', 3000)

    def _save_settings(self):
        s = QSettings('config.ini', QSettings.Format.IniFormat)
        s.setValue('model_path', self.model_path_edit.text())
        s.setValue('mse_threshold', self.thresh_slider.value())
        s.setValue('cv_threshold', self.cv_thresh_slider.value())
        s.setValue('yolo_confidence', self.yolo_conf_slider.value())
        if hasattr(self, 'yolo_relay_conf_slider'):
            s.setValue('yolo_relay_confidence', self.yolo_relay_conf_slider.value())
        if hasattr(self, 'capture_interval_spin'):
            s.setValue('capture_interval', self.capture_interval_spin.value())
        s.setValue('contour_area', self.contour_slider.value())
        if hasattr(self, 'backend_combo'):
            s.setValue('backend_index', self.backend_combo.currentIndex())
        if hasattr(self, 'fourcc_combo'):
            s.setValue('fourcc_text', self.fourcc_combo.currentText())
        if hasattr(self, 'hue1_enable_check'):
            s.setValue('hue1_enabled', self.hue1_enable_check.isChecked())
        if hasattr(self, 'hue2_enable_check'):
            s.setValue('hue2_enabled', self.hue2_enable_check.isChecked())
        if hasattr(self, 'hue3_enable_check'):
            s.setValue('hue3_enabled', self.hue3_enable_check.isChecked())
        s.setValue('camera_index', self.cam_combo.currentIndex())
        if hasattr(self, 'monitor_cam_combo'):
            s.setValue('monitor_camera_index', self.monitor_cam_combo.currentIndex())
        if hasattr(self, 'monitor_exposure_slider'):
            s.setValue('monitor_camera_exposure', self.monitor_exposure_slider.value())
        s.setValue('resolution_text', self.res_combo.currentText())
        s.setValue('fps_limit_text', self.fps_combo.currentText())
        if hasattr(self, 'exposure_slider'):
            s.setValue('camera_exposure', self.exposure_slider.value())
        s.setValue('auto_save', self.auto_save_check.isChecked())
        if hasattr(self, 'service_breaker_check'):
            s.setValue('service_breaker_enabled', self.service_breaker_check.isChecked())
        if hasattr(self, 'danger_auto_fan_clear_check'):
            s.setValue('danger_auto_fan_clear', self.danger_auto_fan_clear_check.isChecked())
        if hasattr(self, 'video_labels_check'):
            s.setValue('video_labels_enabled', self.video_labels_check.isChecked())
        if hasattr(self, 'yolo_model_path_edit'):
            s.setValue('yolo_model_path', self.yolo_model_path_edit.text())
            s.setValue('yolo_enabled', self.yolo_enable_check.isChecked())
        if hasattr(self, 'yolo_class_filter_edit'):
            s.setValue('yolo_class_filter', self.yolo_class_filter_edit.text())
        if hasattr(self, 'yolo_danger_class_edit'):
            s.setValue('yolo_dangerous_classes', self.yolo_danger_class_edit.text())
        if hasattr(self, 'yolo_capture_class_edit'):
            s.setValue('yolo_capture_classes', self.yolo_capture_class_edit.text())
        if hasattr(self, 'yolo_relay_class_edit'):
            s.setValue('yolo_relay_classes', self.yolo_relay_class_edit.text())
        s.setValue('mode_index', self.mode_combo.currentIndex())
        s.setValue('h_low', self.h_low_slider.value())
        s.setValue('h_high', self.h_high_slider.value())
        s.setValue('s_min', self.s_min_slider.value())
        s.setValue('v_min', self.v_min_slider.value())
        s.setValue('h2_low', self.h2_low_slider.value())
        s.setValue('h2_high', self.h2_high_slider.value())
        s.setValue('s2_min', self.s2_min_slider.value())
        s.setValue('v2_min', self.v2_min_slider.value())
        s.setValue('h3_low', self.h3_low_slider.value())
        s.setValue('h3_high', self.h3_high_slider.value())
        s.setValue('s3_min', self.s3_min_slider.value())
        s.setValue('v3_min', self.v3_min_slider.value())
        s.setValue('hue_tolerance', self.hue_tolerance_slider.value())
        s.setValue('beep_enabled', self.beep_check.isChecked())
        s.setValue('random_save', self.random_save_check.isChecked())
        s.setValue('hsv_target_lock', self.hsv_lock_check.isChecked())
        s.setValue('center_marker', self.center_marker_check.isChecked())
        if hasattr(self, 'arduino_enable_check'):
            s.setValue('arduino_enabled', self.arduino_enable_check.isChecked())
            s.setValue('arduino_auto_clear', self.arduino_auto_clear_check.isChecked())
            s.setValue('arduino_clear_delay', self.arduino_clear_delay_spin.value())
            s.setValue('arduino_trigger_delay', self.arduino_trigger_delay_spin.value())
            s.setValue('arduino_trigger_cmd', self.arduino_trigger_edit.text())
            s.setValue('arduino_clear_cmd', self.arduino_clear_edit.text())
            port_data = self.arduino_port_combo.currentData()
            port_value = port_data if port_data else self.arduino_port_combo.currentText()
            s.setValue('arduino_port', port_value)
            s.setValue('arduino_baud', self.arduino_baud_combo.currentText())
            if hasattr(self, 'stop_feed_on_detect_check'):
                s.setValue('stop_feed_on_detect', self.stop_feed_on_detect_check.isChecked())
        if hasattr(self, 'relay_enable_check'):
            s.setValue('relay_enabled', self.relay_enable_check.isChecked())
            s.setValue('relay_auto_clear', self.relay_auto_clear_check.isChecked())
            s.setValue('relay_clear_delay', self.relay_clear_delay_spin.value())
            s.setValue('relay_trigger_delay', self.relay_trigger_delay_spin.value())
            s.setValue('relay_trigger_cmd', self.relay_trigger_edit.text())
            s.setValue('relay_clear_cmd', self.relay_clear_edit.text())

    def _load_settings(self):
        s = QSettings('config.ini', QSettings.Format.IniFormat)
        model_path = s.value('model_path','')
        if model_path and os.path.exists(model_path): self._load_model_action(model_path)
        if hasattr(self, 'yolo_model_path_edit'):
            yolo_path = s.value('yolo_model_path', '')
            if yolo_path and os.path.exists(yolo_path):
                loaded = self._load_yolo_model_action(yolo_path, notify=False)
                if loaded:
                    self.yolo_enable_check.setEnabled(True)
            else:
                self.yolo_model_path_edit.setText('')
                self.yolo_enable_check.setEnabled(False)
            saved_yolo_enabled = s.value('yolo_enabled', False, type=bool)
            self.yolo_enable_check.blockSignals(True)
            self.yolo_enable_check.setChecked(saved_yolo_enabled and self.yolo_enable_check.isEnabled())
            self.yolo_enable_check.blockSignals(False)
            if self.yolo_enable_check.isEnabled():
                self._toggle_yolo_detection(self.yolo_enable_check.isChecked(), notify=False)
        self.thresh_slider.setValue(s.value('mse_threshold',10,type=int))
        self.cv_thresh_slider.setValue(s.value('cv_threshold',40,type=int))
        default_yolo_conf = int(max(1, min(99, round(self.detector.yolo_confidence * 100))))
        self.yolo_conf_slider.setValue(s.value('yolo_confidence',default_yolo_conf,type=int))
        if hasattr(self, 'yolo_relay_conf_slider'):
            default_yolo_relay_conf = int(max(1, min(99, round(self.detector.yolo_relay_confidence * 100))))
            saved_relay_conf = s.value('yolo_relay_confidence', default_yolo_relay_conf, type=int)
            self.yolo_relay_conf_slider.blockSignals(True)
            self.yolo_relay_conf_slider.setValue(saved_relay_conf)
            self.yolo_relay_conf_slider.blockSignals(False)
            self._update_yolo_relay_confidence(self.yolo_relay_conf_slider.value())
        if hasattr(self, 'capture_interval_spin'):
            saved_capture_interval = s.value('capture_interval', 0.04)
            try:
                saved_capture_interval = float(saved_capture_interval)
            except (TypeError, ValueError):
                saved_capture_interval = 0.04
            self.capture_interval_spin.blockSignals(True)
            self.capture_interval_spin.setValue(saved_capture_interval)
            self.capture_interval_spin.blockSignals(False)
            self._update_capture_interval(self.capture_interval_spin.value())
        if hasattr(self, 'yolo_class_filter_edit'):
            saved_filter = s.value('yolo_class_filter', '', type=str)
            self.yolo_class_filter_edit.blockSignals(True)
            self.yolo_class_filter_edit.setText(saved_filter)
            self.yolo_class_filter_edit.blockSignals(False)
            self._update_yolo_class_filter(saved_filter)
        if hasattr(self, 'yolo_danger_class_edit'):
            saved_danger = s.value('yolo_dangerous_classes', '', type=str)
            self.yolo_danger_class_edit.blockSignals(True)
            self.yolo_danger_class_edit.setText(saved_danger)
            self.yolo_danger_class_edit.blockSignals(False)
            self._update_yolo_dangerous_classes(saved_danger)
        if hasattr(self, 'yolo_capture_class_edit'):
            saved_capture = s.value('yolo_capture_classes', '', type=str)
            self.yolo_capture_class_edit.blockSignals(True)
            self.yolo_capture_class_edit.setText(saved_capture)
            self.yolo_capture_class_edit.blockSignals(False)
            self._update_yolo_capture_classes(saved_capture)
        if hasattr(self, 'yolo_relay_class_edit'):
            saved_relay = s.value('yolo_relay_classes', '', type=str)
            self.yolo_relay_class_edit.blockSignals(True)
            self.yolo_relay_class_edit.setText(saved_relay)
            self.yolo_relay_class_edit.blockSignals(False)
            self._update_yolo_relay_classes(saved_relay)
        self.contour_slider.setValue(s.value('contour_area',10,type=int))
        if hasattr(self, 'backend_combo'):
            backend_idx = s.value('backend_index', 0, type=int)
            if 0 <= backend_idx < self.backend_combo.count():
                self.backend_combo.setCurrentIndex(backend_idx)
            else:
                self.backend_combo.setCurrentIndex(0)
        if hasattr(self, 'fourcc_combo'):
            fourcc_text = s.value('fourcc_text', 'Auto')
            if fourcc_text in self.fourcc_options:
                self.fourcc_combo.setCurrentText(fourcc_text)
        if self.cam_combo.count()>0:
            idx = s.value('camera_index',0,type=int)
            if idx < self.cam_combo.count(): self.cam_combo.setCurrentIndex(idx)
        if hasattr(self, 'monitor_cam_combo') and self.monitor_cam_combo.count()>0:
            monitor_idx = s.value('monitor_camera_index',1,type=int)
            if 0 <= monitor_idx < self.monitor_cam_combo.count():
                self.monitor_cam_combo.setCurrentIndex(monitor_idx)
        if hasattr(self, 'monitor_exposure_slider'):
            monitor_exposure = s.value('monitor_camera_exposure', self.monitor_exposure_value, type=int)
            monitor_exposure = max(self.monitor_exposure_slider.minimum(), min(self.monitor_exposure_slider.maximum(), monitor_exposure))
            self.monitor_exposure_slider.blockSignals(True)
            self.monitor_exposure_slider.setValue(monitor_exposure)
            self.monitor_exposure_slider.blockSignals(False)
            self.monitor_exposure_value = monitor_exposure
            self.monitor_exposure_label.setText(self._format_exposure_label(monitor_exposure))
            self.monitor_fourcc_status_label.setText(self._monitor_status_text())
        res_text = s.value('resolution_text','1280x720');
        if res_text in self.resolution_options: self.res_combo.setCurrentText(res_text)
        fps_text = s.value('fps_limit_text','Uncapped');
        if fps_text in self.fps_options: self.fps_combo.setCurrentText(fps_text)
        if hasattr(self, 'exposure_slider'):
            exposure_value = s.value('camera_exposure', -6, type=int)
            exposure_value = max(self.exposure_slider.minimum(), min(self.exposure_slider.maximum(), exposure_value))
            self.exposure_slider.blockSignals(True)
            self.exposure_slider.setValue(exposure_value)
            self.exposure_slider.blockSignals(False)
            self.exposure_label.setText(self._format_exposure_label(self.exposure_slider.value()))
        auto_save = s.value('auto_save',False,type=bool); self.auto_save_check.setChecked(auto_save); self.detection_worker.set_auto_save(auto_save)
        if hasattr(self, 'service_breaker_check'):
            breaker_enabled = s.value('service_breaker_enabled', False, type=bool)
            self.service_breaker_check.blockSignals(True)
            self.service_breaker_check.setChecked(breaker_enabled)
            self.service_breaker_check.blockSignals(False)
            self.detection_worker.set_service_breaker_enabled(breaker_enabled)
        if hasattr(self, 'danger_auto_fan_clear_check'):
            danger_auto_fan_clear = s.value('danger_auto_fan_clear', False, type=bool)
            self.danger_auto_fan_clear_check.blockSignals(True)
            self.danger_auto_fan_clear_check.setChecked(danger_auto_fan_clear)
            self.danger_auto_fan_clear_check.blockSignals(False)
        if hasattr(self, 'arduino_port_combo'):
            self._refresh_arduino_ports(initial=True)
            saved_port = s.value('arduino_port', '')
            if saved_port:
                idx = self.arduino_port_combo.findData(saved_port)
                if idx != -1:
                    self.arduino_port_combo.setCurrentIndex(idx)
                else:
                    self.arduino_port_combo.setEditText(saved_port)
            saved_baud = str(s.value('arduino_baud', '9600'))
            idx = self.arduino_baud_combo.findText(saved_baud)
            if idx != -1:
                self.arduino_baud_combo.setCurrentIndex(idx)
            else:
                self.arduino_baud_combo.setCurrentText(saved_baud)
            trigger_cmd = s.value('arduino_trigger_cmd', '1')
            clear_cmd = s.value('arduino_clear_cmd', '0')
            self.arduino_trigger_edit.setText(trigger_cmd)
            self.arduino_clear_edit.setText(clear_cmd)
            self.arduino_enable_check.blockSignals(True)
            self.arduino_enable_check.setChecked(s.value('arduino_enabled', False, type=bool))
            self.arduino_enable_check.blockSignals(False)
            self.arduino_auto_clear_check.blockSignals(True)
            self.arduino_auto_clear_check.setChecked(s.value('arduino_auto_clear', True, type=bool))
            self.arduino_auto_clear_check.blockSignals(False)
            trigger_delay_value = s.value('arduino_trigger_delay', 0.0)
            try:
                trigger_delay_value = float(trigger_delay_value)
            except (TypeError, ValueError):
                trigger_delay_value = 0.0
            self.arduino_trigger_delay_spin.blockSignals(True)
            self.arduino_trigger_delay_spin.setValue(max(0.0, trigger_delay_value))
            self.arduino_trigger_delay_spin.blockSignals(False)
            delay_value = s.value('arduino_clear_delay', 1.0)
            try:
                delay_value = float(delay_value)
            except (TypeError, ValueError):
                delay_value = 1.0
            self.arduino_clear_delay_spin.blockSignals(True)
            self.arduino_clear_delay_spin.setValue(delay_value)
            self.arduino_clear_delay_spin.blockSignals(False)
            if hasattr(self, 'stop_feed_on_detect_check'):
                stop_feed = s.value('stop_feed_on_detect', False, type=bool)
                self.stop_feed_on_detect_check.blockSignals(True)
                self.stop_feed_on_detect_check.setChecked(stop_feed)
                self.stop_feed_on_detect_check.blockSignals(False)
                self.detection_worker.set_stop_feeder_on_detect(stop_feed)
            self._update_arduino_ui_state()
            self._update_arduino_delay_spin_states()
        if hasattr(self, 'relay_enable_check'):
            relay_trigger_cmd = s.value('relay_trigger_cmd', 'R1')
            relay_clear_cmd = s.value('relay_clear_cmd', 'R0')
            self.relay_trigger_edit.setText(relay_trigger_cmd)
            self.relay_clear_edit.setText(relay_clear_cmd)
            self.relay_enable_check.blockSignals(True)
            self.relay_enable_check.setChecked(s.value('relay_enabled', False, type=bool))
            self.relay_enable_check.blockSignals(False)
            self.relay_auto_clear_check.blockSignals(True)
            self.relay_auto_clear_check.setChecked(s.value('relay_auto_clear', True, type=bool))
            self.relay_auto_clear_check.blockSignals(False)
            relay_trigger_delay_value = s.value('relay_trigger_delay', 0.0)
            try:
                relay_trigger_delay_value = float(relay_trigger_delay_value)
            except (TypeError, ValueError):
                relay_trigger_delay_value = 0.0
            self.relay_trigger_delay_spin.blockSignals(True)
            self.relay_trigger_delay_spin.setValue(max(0.0, relay_trigger_delay_value))
            self.relay_trigger_delay_spin.blockSignals(False)
            relay_clear_delay_value = s.value('relay_clear_delay', 1.0)
            try:
                relay_clear_delay_value = float(relay_clear_delay_value)
            except (TypeError, ValueError):
                relay_clear_delay_value = 1.0
            self.relay_clear_delay_spin.blockSignals(True)
            self.relay_clear_delay_spin.setValue(relay_clear_delay_value)
            self.relay_clear_delay_spin.blockSignals(False)
            self._update_arduino_delay_spin_states()
        mode_idx = s.value('mode_index',0,type=int); self.mode_combo.setCurrentIndex(mode_idx)
        self.h_low_slider.setValue(s.value('h_low',15,type=int)); self.h_high_slider.setValue(s.value('h_high',35,type=int))
        self.s_min_slider.setValue(s.value('s_min',60,type=int)); self.v_min_slider.setValue(s.value('v_min',120,type=int))
        self.h2_low_slider.setValue(s.value('h2_low',75,type=int)); self.h2_high_slider.setValue(s.value('h2_high',95,type=int))
        self.s2_min_slider.setValue(s.value('s2_min',60,type=int)); self.v2_min_slider.setValue(s.value('v2_min',120,type=int))
        self.h3_low_slider.setValue(s.value('h3_low',105,type=int)); self.h3_high_slider.setValue(s.value('h3_high',125,type=int))
        self.s3_min_slider.setValue(s.value('s3_min',60,type=int)); self.v3_min_slider.setValue(s.value('v3_min',120,type=int))
        hue_tolerance = max(0, min(20, s.value('hue_tolerance', 5, type=int)))
        self.hue_tolerance_slider.blockSignals(True)
        self.hue_tolerance_slider.setValue(hue_tolerance)
        self.hue_tolerance_slider.blockSignals(False)
        self.hue_tolerance_label.setText(str(hue_tolerance))
        self.detector.set_hue_tolerance(hue_tolerance)
        self.h_low_label.setText(str(self.h_low_slider.value())); self.h_high_label.setText(str(self.h_high_slider.value()))
        self.s_min_label.setText(str(self.s_min_slider.value())); self.v_min_label.setText(str(self.v_min_slider.value()))
        self.h2_low_label.setText(str(self.h2_low_slider.value())); self.h2_high_label.setText(str(self.h2_high_slider.value()))
        self.s2_min_label.setText(str(self.s2_min_slider.value())); self.v2_min_label.setText(str(self.v2_min_slider.value()))
        self.h3_low_label.setText(str(self.h3_low_slider.value())); self.h3_high_label.setText(str(self.h3_high_slider.value()))
        self.s3_min_label.setText(str(self.s3_min_slider.value())); self.v3_min_label.setText(str(self.v3_min_slider.value()))
        self.detector.set_hsv_thresholds(self.h_low_slider.value(), self.h_high_slider.value(), self.s_min_slider.value(), self.v_min_slider.value())
        self.detector.set_hsv_secondary(self.h2_low_slider.value(), self.h2_high_slider.value(), self.s2_min_slider.value(), self.v2_min_slider.value())
        self.detector.set_hsv_tertiary(self.h3_low_slider.value(), self.h3_high_slider.value(), self.s3_min_slider.value(), self.v3_min_slider.value())
        self._enable_hsv_controls(self.mode_combo.currentIndex() in (1,2))
        self._update_hsv_summary()
        self.beep_check.setChecked(s.value('beep_enabled', False, type=bool))
        self.center_marker_check.setChecked(s.value('center_marker', True, type=bool))
        self.detection_worker.set_beep_enabled(self.beep_check.isChecked())
        random_save = s.value('random_save', False, type=bool)
        self.random_save_check.setChecked(random_save)
        self.detection_worker.set_random_save_enabled(random_save)
        if hasattr(self, 'video_labels_check'):
            labels_enabled = s.value('video_labels_enabled', True, type=bool)
            self.video_labels_check.blockSignals(True)
            self.video_labels_check.setChecked(labels_enabled)
            self.video_labels_check.blockSignals(False)
            self.show_video_labels = labels_enabled
        if hasattr(self, 'hue1_enable_check'):
            hue1_enabled = s.value('hue1_enabled', True, type=bool)
            self.hue1_enable_check.blockSignals(True)
            self.hue1_enable_check.setChecked(hue1_enabled)
            self.hue1_enable_check.blockSignals(False)
            self.detector.set_primary_hue_enabled(hue1_enabled)
        if hasattr(self, 'hue2_enable_check'):
            hue2_enabled = s.value('hue2_enabled', True, type=bool)
            self.hue2_enable_check.blockSignals(True)
            self.hue2_enable_check.setChecked(hue2_enabled)
            self.hue2_enable_check.blockSignals(False)
            self.detector.set_secondary_hue_enabled(hue2_enabled)
        if hasattr(self, 'hue3_enable_check'):
            hue3_enabled = s.value('hue3_enabled', True, type=bool)
            self.hue3_enable_check.blockSignals(True)
            self.hue3_enable_check.setChecked(hue3_enabled)
            self.hue3_enable_check.blockSignals(False)
            self.detector.set_tertiary_hue_enabled(hue3_enabled)
        self._update_hsv_summary()
        lock_hsv = s.value('hsv_target_lock', False, type=bool)
        self.hsv_lock_check.setChecked(lock_hsv)
        self.hsv_target_locked = lock_hsv

        self._push_arduino_config()
        self._push_relay_config()

        if mode_idx in (1,2) and not model_path:
            self.start_btn.setDisabled(False); self.test_image_btn.setDisabled(False)

    def closeEvent(self, event):
        self._stop_monitor(notify=False)
        self._stop_detection(show_summary=False)
        self.monitor_window.close()
        self.video_window.close()
        if hasattr(self, 'detection_worker') and self.detection_worker is not None:
            self.detection_worker.stop_save_worker()
        self.detection_thread.quit()
        self.detection_thread.wait()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
