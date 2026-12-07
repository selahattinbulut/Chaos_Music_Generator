import os
import sys
import math
import time
import threading
import configparser
import numpy as np
from scipy.io import wavfile
import sounddevice as sd
import pyqtgraph as pg

try:
    import numba
    HAS_NUMBA = True
except Exception:
    numba = None
    HAS_NUMBA = False

# PyQt6 varsa onu, DLL/kurulum sorunu varsa otomatik PyQt5'i kullan
try:
    from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
    from PyQt6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QGroupBox, QLabel, QLineEdit, QPushButton,
        QComboBox, QSpinBox, QDoubleSpinBox, QSlider, QCheckBox,
        QSplitter, QFileDialog, QMessageBox, QScrollArea, QStatusBar,
        QInputDialog
    )
    QT_HORIZONTAL = Qt.Orientation.Horizontal
    QT_VERTICAL = Qt.Orientation.Vertical
except Exception:
    from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QGridLayout, QGroupBox, QLabel, QLineEdit, QPushButton,
        QComboBox, QSpinBox, QDoubleSpinBox, QSlider, QCheckBox,
        QSplitter, QFileDialog, QMessageBox, QScrollArea, QStatusBar,
        QInputDialog
    )
    QT_HORIZONTAL = Qt.Horizontal
    QT_VERTICAL = Qt.Vertical


AUDIO_SR = 44100
MAX_AUDIO_SECONDS = 120.0
MAX_PHASE_PLOT_POINTS = 8000
NUMBA_STEP_THRESHOLD = 25000

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
PRESETS_FILE = os.path.join(BASE_DIR, "sistemler.txt")

SYSTEM_TYPES = ("3d_ode", "2d_ode", "1d_map", "2d_map", "1d_func")

DEFAULT_PRESETS_TXT = """# =============================================================================
# KAOTIK & DINAMIK SISTEMLER TANIM DOSYASI
# =============================================================================
# Yeni bir sistem eklemek icin [Sistem Adi] basligi acip ilgili alanlari
# doldurmaniz yeterlidir. Kaydettikten sonra "Listeyi Yenile" butonuna basin.
#
# Desteklenen 'tip' degerleri:
#   3d_ode  : 3 boyutlu surekli sistem (RK4) -> dx, dy, dz, x0, y0, z0, dt, steps
#   2d_ode  : 2 boyutlu surekli sistem (RK4) -> dx, dy, x0, y0, dt, steps
#   1d_map  : 1 boyutlu ayrik harita x[n+1]  -> fx, x0, steps
#   2d_map  : 2 boyutlu ayrik harita         -> fx, fy, x0, y0, steps
#   1d_func : 1 boyutlu zaman fonksiyonu x(t)-> fx, dt, steps
# =============================================================================

[Lorenz (3D Kaotik)]
tip = 3d_ode
dx = a * (y - x)
dy = x * (b - z) - y
dz = x * y - c * z
params = a=10, b=28, c=8/3
x0 = 0.1
y0 = 0.0
z0 = 0.0
dt = 0.005
steps = 15000

[Rossler (3D Kaotik)]
tip = 3d_ode
dx = -y - z
dy = x + a * y
dz = b + z * (x - c)
params = a=0.2, b=0.2, c=5.7
x0 = 0.1
y0 = 0.1
z0 = 0.1
dt = 0.01
steps = 15000

[Chen (3D Kaotik)]
tip = 3d_ode
dx = a * (y - x)
dy = (c - a) * x - x * z + c * y
dz = x * y - b * z
params = a=35, b=3, c=28
x0 = -0.1
y0 = 0.5
z0 = -0.6
dt = 0.002
steps = 20000

[Thomas (3D Kaotik)]
tip = 3d_ode
dx = sin(y) - b * x
dy = sin(z) - b * y
dz = sin(x) - b * z
params = b=0.19
x0 = 0.1
y0 = 0.0
z0 = -0.1
dt = 0.05
steps = 15000

[Van der Pol (2D Osilator)]
tip = 2d_ode
dx = y
dy = mu * (1 - x * x) * y - x
params = mu=1.5
x0 = 0.1
y0 = 0.0
dt = 0.01
steps = 15000

[Lojistik Harita (1D Ayrik)]
tip = 1d_map
fx = r * x * (1 - x)
params = r=3.99
x0 = 0.2
steps = 10000

[Sinus Haritasi (1D Ayrik)]
tip = 1d_map
fx = r * sin(pi * x)
params = r=0.98
x0 = 0.2
steps = 10000

[Henon Haritasi (2D Ayrik)]
tip = 2d_map
fx = 1 - a * x * x + y
fy = b * x
params = a=1.4, b=0.3
x0 = 0.1
y0 = 0.1
steps = 10000

[Saf Sinus Dalgasi (1D Fonksiyon)]
tip = 1d_func
fx = sin(2 * pi * f * t)
params = f=440
dt = 0.0002
steps = 15000

[Harmonikli Sinus (1D Fonksiyon)]
tip = 1d_func
fx = 0.7 * sin(2 * pi * f * t) + 0.3 * sin(2 * pi * 2 * f * t) + 0.15 * sin(2 * pi * 3 * f * t)
params = f=220
dt = 0.0002
steps = 15000
"""


# =============================================================================
# ÇOK DİLLİ ARAYÜZ SÖZLÜĞÜ (TR / EN)
# =============================================================================
TRANSLATIONS = {
    "tr": {
        "window_title": "Kaotik & Dinamik Sistem Seslendirme Stüdyosu",
        "lang_label": "Dil / Language:",
        "grp_eq": "1. Denklem ve Sistem Tanımı",
        "preset_label": "Hazır Sistem:",
        "btn_reload": "Yenile",
        "btn_save_preset": "Kaydet",
        "type_label": "Sistem Tipi:",
        "sys_types": {
            "3d_ode": "3D Sürekli Sistem (ODE - RK4)",
            "2d_ode": "2D Sürekli Sistem (ODE - RK4)",
            "1d_map": "1D Ayrık Sistem (Harita: x[n+1])",
            "2d_map": "2D Ayrık Sistem (Harita: x[n+1], y[n+1])",
            "1d_func": "1D Zaman Fonksiyonu (x(t))",
        },
        "params_label": "Parametreler:",
        "init_label": "Başlangıç:",
        "grp_solver": "2. Sayısal Çözücü",
        "dt_label": "Adım (dt):",
        "steps_label": "Toplam Adım:",
        "btn_solve": "Sistemi Hesapla",
        "btn_solving": "Hesaplanıyor...",
        "grp_range": "3. Çalınacak Adım Aralığı",
        "start_label": "Başlangıç:",
        "end_label": "Bitiş:",
        "grp_sound": "4. Ses Sentezi ve Modülasyon",
        "mode_label": "Ses Modu:",
        "modes": [
            "Doğrudan Dalga Formu (Direct PCM)",
            "FM Sentez (Frekans Modülasyonu)",
        ],
        "rate_label": "Veri Hızı:",
        "dur_fmt": "Süre: {dur:.2f} sn",
        "fm_min": "FM Min:",
        "fm_max": "FM Max:",
        "dc_check": "DC Offset Temizle",
        "norm_check": "Otomatik Normalizasyon",
        "grp_mixer": "5. Çıkış Seçimi & Stereo Mikser",
        "ch_header": "Kanal",
        "gain_header": "Ses Seviyesi",
        "pan_header": "Pan (Sol ← → Sağ)",
        "grp_transport": "6. Oynatma & Kayıt",
        "btn_play": "▶ Çal",
        "btn_stop": "■ Durdur",
        "loop_check": "Döngü (Loop)",
        "btn_export": "💾 WAV Olarak Kaydet",
        "ts_title": "Zaman Serisi (Bölgeyi Sürükleyip Bırakın)",
        "ts_xlabel": "Adım (Step)",
        "ts_ylabel": "Genlik",
        "phase_plane_label": "Faz Düzlemi:",
        "phase_title": "2D Faz Portresi",
        "phase_return_title": "1D Gecikmeli Faz Portresi (x[n] vs x[n+1])",
        "fft_title": "Üretilen Sesin FFT Spektrumu (dB)",
        "fft_xlabel": "Frekans (Hz)",
        "fft_ylabel": "Büyüklük (dB)",
        "status_solving": "Sistem hesaplanıyor...",
        "status_done": "Tamamlandı ({backend}): {n} adım, {ms:.1f} ms",
        "status_diverged": "Uyarı: Sistem {at}. adımda ıraksadı ({backend}, {ms:.1f} ms). İlk {at} adım gösteriliyor.",
        "status_playing": "Ses çalınıyor...",
        "status_reloaded": "Sistem listesi yenilendi: {path} ({count} sistem)",
        "status_saved_preset": "Sistem dosyaya kaydedildi: '{name}'",
        "status_wav_saved": "WAV kaydedildi: {path}",
        "err_solver_title": "Denklem / Çözücü Hatası",
        "err_solver_body": "Hata oluştu:\n{err}",
        "err_audio_title": "Ses Çıkış Hatası",
        "err_audio_body": "Ses kartı başlatılamadı:\n{err}",
        "err_file_title": "Dosya Hatası",
        "err_file_body": "Dosya okunamadı/yazılamadı:\n{err}",
        "save_preset_title": "Sistemi Dosyaya Kaydet",
        "save_preset_prompt": "Yeni sistemin adını girin (sistemler.txt dosyasına eklenir):",
        "save_wav_title": "WAV Dosyası Kaydet",
        "err_param_fmt": "Geçersiz parametre formatı: '{part}' (Örn: a=10)",
        "phase_1d_item": "x[n] - x[n+1] (Gecikme)",
    },
    "en": {
        "window_title": "Chaotic & Dynamical Systems Sonification Studio",
        "lang_label": "Dil / Language:",
        "grp_eq": "1. Equations & System Definition",
        "preset_label": "Preset System:",
        "btn_reload": "Reload",
        "btn_save_preset": "Save",
        "type_label": "System Type:",
        "sys_types": {
            "3d_ode": "3D Continuous System (ODE - RK4)",
            "2d_ode": "2D Continuous System (ODE - RK4)",
            "1d_map": "1D Discrete Map (x[n+1])",
            "2d_map": "2D Discrete Map (x[n+1], y[n+1])",
            "1d_func": "1D Time Function (x(t))",
        },
        "params_label": "Parameters:",
        "init_label": "Initial:",
        "grp_solver": "2. Numerical Solver",
        "dt_label": "Step (dt):",
        "steps_label": "Total Steps:",
        "btn_solve": "Solve System",
        "btn_solving": "Solving...",
        "grp_range": "3. Playback Step Range",
        "start_label": "Start:",
        "end_label": "End:",
        "grp_sound": "4. Audio Synthesis & Modulation",
        "mode_label": "Audio Mode:",
        "modes": [
            "Direct Waveform (Direct PCM)",
            "FM Synthesis (Frequency Modulation)",
        ],
        "rate_label": "Data Rate:",
        "dur_fmt": "Duration: {dur:.2f} s",
        "fm_min": "FM Min:",
        "fm_max": "FM Max:",
        "dc_check": "Remove DC Offset",
        "norm_check": "Auto Normalize",
        "grp_mixer": "5. Output Channels & Stereo Mixer",
        "ch_header": "Channel",
        "gain_header": "Volume",
        "pan_header": "Pan (Left ← → Right)",
        "grp_transport": "6. Playback & Export",
        "btn_play": "▶ Play",
        "btn_stop": "■ Stop",
        "loop_check": "Loop",
        "btn_export": "💾 Export WAV",
        "ts_title": "Time Series (Drag Region to Select)",
        "ts_xlabel": "Step",
        "ts_ylabel": "Amplitude",
        "phase_plane_label": "Phase Plane:",
        "phase_title": "2D Phase Portrait",
        "phase_return_title": "1D Delay Phase Portrait (x[n] vs x[n+1])",
        "fft_title": "Audio FFT Spectrum (dB)",
        "fft_xlabel": "Frequency (Hz)",
        "fft_ylabel": "Magnitude (dB)",
        "status_solving": "Solving system...",
        "status_done": "Done ({backend}): {n} steps, {ms:.1f} ms",
        "status_diverged": "Warning: System diverged at step {at} ({backend}, {ms:.1f} ms). Showing first {at} steps.",
        "status_playing": "Playing audio...",
        "status_reloaded": "Presets reloaded: {path} ({count} systems)",
        "status_saved_preset": "System saved to file: '{name}'",
        "status_wav_saved": "WAV exported: {path}",
        "err_solver_title": "Equation / Solver Error",
        "err_solver_body": "An error occurred:\n{err}",
        "err_audio_title": "Audio Output Error",
        "err_audio_body": "Failed to start audio device:\n{err}",
        "err_file_title": "File Error",
        "err_file_body": "Could not read/write file:\n{err}",
        "save_preset_title": "Save System to File",
        "save_preset_prompt": "Enter a name for this system (saved to sistemler.txt):",
        "save_wav_title": "Export WAV File",
        "err_param_fmt": "Invalid parameter format: '{part}' (e.g. a=10)",
        "phase_1d_item": "x[n] - x[n+1] (Delay)",
    },
}


# =============================================================================
# METİN DOSYASINDAN SİSTEM OKUMA / KAYDETME (sistemler.txt)
# =============================================================================
def ensure_presets_file(path: str = PRESETS_FILE):
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(DEFAULT_PRESETS_TXT.strip() + "\n")


def load_presets_from_file(path: str = PRESETS_FILE) -> dict:
    ensure_presets_file(path)
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")

    presets = {}
    for name in parser.sections():
        sec = parser[name]
        sys_type = sec.get("tip", sec.get("type", "3d_ode")).strip().lower()
        if sys_type not in SYSTEM_TYPES:
            sys_type = "3d_ode"

        eq1 = sec.get("dx", sec.get("fx", "0")).strip()
        eq2 = sec.get("dy", sec.get("fy", "0")).strip()
        eq3 = sec.get("dz", sec.get("fz", "0")).strip()
        params = sec.get("params", sec.get("parametreler", "")).strip()

        def _f(key, default):
            try:
                return float(sec.get(key, str(default)).strip())
            except Exception:
                return float(default)

        def _i(key, default):
            try:
                return int(float(sec.get(key, str(default)).strip()))
            except Exception:
                return int(default)

        presets[name] = {
            "type": sys_type,
            "eq1": eq1,
            "eq2": eq2,
            "eq3": eq3,
            "params": params,
            "x0": _f("x0", 0.1),
            "y0": _f("y0", 0.0),
            "z0": _f("z0", 0.0),
            "dt": _f("dt", 0.005),
            "steps": _i("steps", 15000),
        }
    return presets


def save_preset_to_file(name: str, preset: dict, path: str = PRESETS_FILE):
    ensure_presets_file(path)
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(path, encoding="utf-8")

    sys_type = preset["type"]
    sec_data = {"tip": sys_type}
    if sys_type == "3d_ode":
        sec_data["dx"] = preset["eq1"]
        sec_data["dy"] = preset["eq2"]
        sec_data["dz"] = preset["eq3"]
    elif sys_type == "2d_ode":
        sec_data["dx"] = preset["eq1"]
        sec_data["dy"] = preset["eq2"]
    elif sys_type == "1d_map":
        sec_data["fx"] = preset["eq1"]
    elif sys_type == "2d_map":
        sec_data["fx"] = preset["eq1"]
        sec_data["fy"] = preset["eq2"]
    elif sys_type == "1d_func":
        sec_data["fx"] = preset["eq1"]

    if preset.get("params", "").strip():
        sec_data["params"] = preset["params"].strip()

    if sys_type in ("3d_ode", "2d_ode", "1d_map", "2d_map"):
        sec_data["x0"] = str(preset["x0"])
    if sys_type in ("3d_ode", "2d_ode", "2d_map"):
        sec_data["y0"] = str(preset["y0"])
    if sys_type == "3d_ode":
        sec_data["z0"] = str(preset["z0"])
    if sys_type in ("3d_ode", "2d_ode", "1d_func"):
        sec_data["dt"] = str(preset["dt"])
    sec_data["steps"] = str(preset["steps"])

    parser[name] = sec_data
    with open(path, "w", encoding="utf-8") as fh:
        parser.write(fh)


# =============================================================================
# HIZLI SAYISAL ÇÖZÜCÜ (NUMBA JIT + CACHE + VECTORIZED NUMPY + PYTHON FALLBACK)
# =============================================================================
if HAS_NUMBA:
    @numba.njit(nogil=True)
    def _numba_sign(v):
        if v > 0.0:
            return 1.0
        elif v < 0.0:
            return -1.0
        return 0.0
else:
    _numba_sign = None

_NUMBA_CACHE = {}


def parse_params(param_text: str, err_fmt: str = "Invalid parameter format: '{part}'") -> dict:
    base_env = {
        "__builtins__": {},
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
        "exp": math.exp, "log": math.log, "log10": math.log10,
        "sqrt": math.sqrt, "abs": abs, "pow": pow,
        "pi": math.pi, "e": math.e,
        "sign": lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0),
    }
    params = {}
    if param_text.strip():
        parts = [p.strip() for p in param_text.replace(";", ",").split(",") if p.strip()]
        for part in parts:
            if "=" not in part:
                raise ValueError(err_fmt.format(part=part))
            k, v = part.split("=", 1)
            key = k.strip()
            if not key.isidentifier():
                raise ValueError(err_fmt.format(part=part))
            val = float(eval(v.strip(), base_env, params))
            params[key] = val
    return params


def _build_scalar_env(params: dict) -> dict:
    env = {
        "__builtins__": {},
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
        "exp": math.exp, "log": math.log, "log10": math.log10,
        "sqrt": math.sqrt, "abs": abs, "pow": pow,
        "pi": math.pi, "e": math.e,
        "sign": lambda v: 1.0 if v > 0 else (-1.0 if v < 0 else 0.0),
    }
    env.update(params)
    return env


def _build_numpy_env(params: dict) -> dict:
    env = {
        "__builtins__": {},
        "sin": np.sin, "cos": np.cos, "tan": np.tan,
        "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
        "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
        "exp": np.exp, "log": np.log, "log10": np.log10,
        "sqrt": np.sqrt, "abs": np.abs, "pow": np.power,
        "pi": math.pi, "e": math.e,
        "sign": np.sign,
    }
    env.update(params)
    return env


def _get_numba_solver(sys_type: str, exprs: tuple, param_names: tuple):
    cache_key = (sys_type, exprs, param_names)
    if cache_key in _NUMBA_CACHE:
        return _NUMBA_CACHE[cache_key]

    p_unpack = "\n    ".join(f"{name} = p_arr[{i}]" for i, name in enumerate(param_names))
    if not p_unpack:
        p_unpack = "pass"

    if sys_type == "3d_ode":
        dx, dy, dz = exprs
        src = f"""
def _solver(x, y, z, dt, steps, p_arr):
    {p_unpack}
    out = np.empty((3, steps), dtype=np.float64)
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    t = 0.0
    for i in range(steps):
        out[0, i] = x
        out[1, i] = y
        out[2, i] = z
        _x, _y, _z, _t = x, y, z, t
        k1x = ({dx})
        k1y = ({dy})
        k1z = ({dz})
        x = _x + half_dt * k1x; y = _y + half_dt * k1y; z = _z + half_dt * k1z; t = _t + half_dt
        k2x = ({dx})
        k2y = ({dy})
        k2z = ({dz})
        x = _x + half_dt * k2x; y = _y + half_dt * k2y; z = _z + half_dt * k2z; t = _t + half_dt
        k3x = ({dx})
        k3y = ({dy})
        k3z = ({dz})
        x = _x + dt * k3x; y = _y + dt * k3y; z = _z + dt * k3z; t = _t + dt
        k4x = ({dx})
        k4y = ({dy})
        k4z = ({dz})
        x = _x + sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y = _y + sixth_dt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        z = _z + sixth_dt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
        t = _t + dt
        if not (isfinite(x) and isfinite(y) and isfinite(z)) or abs(x) > 1e6 or abs(y) > 1e6 or abs(z) > 1e6:
            return out[:, :i + 1].copy(), i + 1
    return out, -1
"""
    elif sys_type == "2d_ode":
        dx, dy = exprs
        src = f"""
def _solver(x, y, z, dt, steps, p_arr):
    {p_unpack}
    out = np.empty((2, steps), dtype=np.float64)
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0
    t = 0.0
    for i in range(steps):
        out[0, i] = x
        out[1, i] = y
        _x, _y, _t = x, y, t
        k1x = ({dx})
        k1y = ({dy})
        x = _x + half_dt * k1x; y = _y + half_dt * k1y; t = _t + half_dt
        k2x = ({dx})
        k2y = ({dy})
        x = _x + half_dt * k2x; y = _y + half_dt * k2y; t = _t + half_dt
        k3x = ({dx})
        k3y = ({dy})
        x = _x + dt * k3x; y = _y + dt * k3y; t = _t + dt
        k4x = ({dx})
        k4y = ({dy})
        x = _x + sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y = _y + sixth_dt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        t = _t + dt
        if not (isfinite(x) and isfinite(y)) or abs(x) > 1e6 or abs(y) > 1e6:
            return out[:, :i + 1].copy(), i + 1
    return out, -1
"""
    elif sys_type == "1d_map":
        (fx,) = exprs
        src = f"""
def _solver(x, y, z, dt, steps, p_arr):
    {p_unpack}
    out = np.empty((1, steps), dtype=np.float64)
    for n in range(steps):
        out[0, n] = x
        x = ({fx})
        if not isfinite(x) or abs(x) > 1e6:
            return out[:, :n + 1].copy(), n + 1
    return out, -1
"""
    elif sys_type == "2d_map":
        fx, fy = exprs
        src = f"""
def _solver(x, y, z, dt, steps, p_arr):
    {p_unpack}
    out = np.empty((2, steps), dtype=np.float64)
    for n in range(steps):
        out[0, n] = x
        out[1, n] = y
        nx = ({fx})
        ny = ({fy})
        x, y = nx, ny
        if not (isfinite(x) and isfinite(y)) or abs(x) > 1e6 or abs(y) > 1e6:
            return out[:, :n + 1].copy(), n + 1
    return out, -1
"""
    else:
        return None

    ns = {
        "np": np,
        "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "sinh": math.sinh, "cosh": math.cosh, "tanh": math.tanh,
        "exp": math.exp, "log": math.log, "log10": math.log10,
        "sqrt": math.sqrt, "isfinite": math.isfinite,
        "pi": math.pi, "e": math.e,
        "sign": _numba_sign,
    }
    exec(src, ns)
    jitted = numba.njit(nogil=True)(ns["_solver"])
    _NUMBA_CACHE[cache_key] = jitted
    return jitted


def _solve_python(sys_type: str, exprs: tuple, params: dict,
                  x0: float, y0: float, z0: float, dt: float, steps: int):
    env = _build_scalar_env(params)
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    if sys_type == "3d_ode":
        dx, dy, dz = exprs
        f = eval(f"lambda x, y, z, t: ({dx}, {dy}, {dz})", env)
        _ = f(x0, y0, z0, 0.0)
        xs = np.empty(steps, dtype=np.float64)
        ys = np.empty(steps, dtype=np.float64)
        zs = np.empty(steps, dtype=np.float64)
        x, y, z, t = float(x0), float(y0), float(z0), 0.0
        for i in range(steps):
            xs[i], ys[i], zs[i] = x, y, z
            k1x, k1y, k1z = f(x, y, z, t)
            k2x, k2y, k2z = f(x + half_dt * k1x, y + half_dt * k1y, z + half_dt * k1z, t + half_dt)
            k3x, k3y, k3z = f(x + half_dt * k2x, y + half_dt * k2y, z + half_dt * k2z, t + half_dt)
            k4x, k4y, k4z = f(x + dt * k3x, y + dt * k3y, z + dt * k3z, t + dt)
            x += sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            y += sixth_dt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
            z += sixth_dt * (k1z + 2.0 * k2z + 2.0 * k3z + k4z)
            t += dt
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)) or \
               abs(x) > 1e6 or abs(y) > 1e6 or abs(z) > 1e6:
                return np.ascontiguousarray(np.vstack((xs[:i + 1], ys[:i + 1], zs[:i + 1]))), i + 1
        return np.ascontiguousarray(np.vstack((xs, ys, zs))), None

    elif sys_type == "2d_ode":
        dx, dy = exprs
        f = eval(f"lambda x, y, t: ({dx}, {dy})", env)
        _ = f(x0, y0, 0.0)
        xs = np.empty(steps, dtype=np.float64)
        ys = np.empty(steps, dtype=np.float64)
        x, y, t = float(x0), float(y0), 0.0
        for i in range(steps):
            xs[i], ys[i] = x, y
            k1x, k1y = f(x, y, t)
            k2x, k2y = f(x + half_dt * k1x, y + half_dt * k1y, t + half_dt)
            k3x, k3y = f(x + half_dt * k2x, y + half_dt * k2y, t + half_dt)
            k4x, k4y = f(x + dt * k3x, y + dt * k3y, t + dt)
            x += sixth_dt * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
            y += sixth_dt * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
            t += dt
            if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > 1e6 or abs(y) > 1e6:
                return np.ascontiguousarray(np.vstack((xs[:i + 1], ys[:i + 1]))), i + 1
        return np.ascontiguousarray(np.vstack((xs, ys))), None

    elif sys_type == "1d_map":
        (fx,) = exprs
        f = eval(f"lambda x, n: ({fx})", env)
        _ = f(x0, 0)
        xs = np.empty(steps, dtype=np.float64)
        x = float(x0)
        for n in range(steps):
            xs[n] = x
            x = float(f(x, n))
            if not math.isfinite(x) or abs(x) > 1e6:
                return np.ascontiguousarray(xs[:n + 1].reshape(1, -1)), n + 1
        return np.ascontiguousarray(xs.reshape(1, -1)), None

    elif sys_type == "2d_map":
        fx, fy = exprs
        f = eval(f"lambda x, y, n: ({fx}, {fy})", env)
        _ = f(x0, y0, 0)
        xs = np.empty(steps, dtype=np.float64)
        ys = np.empty(steps, dtype=np.float64)
        x, y = float(x0), float(y0)
        for n in range(steps):
            xs[n], ys[n] = x, y
            nx, ny = f(x, y, n)
            x, y = float(nx), float(ny)
            if not (math.isfinite(x) and math.isfinite(y)) or abs(x) > 1e6 or abs(y) > 1e6:
                return np.ascontiguousarray(np.vstack((xs[:n + 1], ys[:n + 1]))), n + 1
        return np.ascontiguousarray(np.vstack((xs, ys))), None

    raise ValueError(f"Unsupported system type: {sys_type}")


def solve_system(sys_type: str, eq1: str, eq2: str, eq3: str, param_text: str,
                 x0: float, y0: float, z0: float, dt: float, steps: int,
                 param_err_fmt: str = "Invalid parameter format: '{part}'"):
    """
    Returns (channels_2d, diverged_at, backend_name, elapsed_ms)
    where channels_2d has shape (dims, n) and is C-contiguous float64.
    """
    t0 = time.perf_counter()
    params = parse_params(param_text, param_err_fmt)

    # 1D Zaman Fonksiyonu -> doğrudan vektörel NumPy (çok hızlı, derleme beklemez)
    if sys_type == "1d_func":
        env = _build_numpy_env(params)
        n_arr = np.arange(steps, dtype=np.float64)
        t_arr = n_arr * float(dt)
        env["n"] = n_arr
        env["t"] = t_arr
        val = eval(eq1, env)
        arr = np.broadcast_to(np.asarray(val, dtype=np.float64), (steps,)).copy()
        bad = np.where((~np.isfinite(arr)) | (np.abs(arr) > 1e6))[0]
        if len(bad) > 0:
            cut = max(1, int(bad[0]))
            arr = arr[:cut]
            diverged_at = cut
        else:
            diverged_at = None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return np.ascontiguousarray(arr.reshape(1, -1)), diverged_at, "NumPy", elapsed_ms

    if sys_type == "3d_ode":
        exprs = (eq1.strip(), eq2.strip(), eq3.strip())
    elif sys_type in ("2d_ode", "2d_map"):
        exprs = (eq1.strip(), eq2.strip())
    elif sys_type == "1d_map":
        exprs = (eq1.strip(),)
    else:
        raise ValueError(f"Unsupported system type: {sys_type}")

    param_names = tuple(sorted(params.keys()))
    cache_key = (sys_type, exprs, param_names)

    # Numba: önceden derlendiyse veya büyük adım sayısıysa kullan; hata olursa saf Python'a düş
    use_numba = HAS_NUMBA and (cache_key in _NUMBA_CACHE or steps >= NUMBA_STEP_THRESHOLD)
    if use_numba:
        try:
            solver_fn = _get_numba_solver(sys_type, exprs, param_names)
            if solver_fn is not None:
                p_arr = np.array([params[k] for k in param_names], dtype=np.float64)
                out, div_idx = solver_fn(float(x0), float(y0), float(z0), float(dt), int(steps), p_arr)
                diverged_at = None if div_idx < 0 else int(div_idx)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return np.ascontiguousarray(out), diverged_at, "Numba JIT", elapsed_ms
        except Exception:
            pass

    out, diverged_at = _solve_python(sys_type, exprs, params, x0, y0, z0, dt, steps)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return out, diverged_at, "Python", elapsed_ms


def synthesize_audio_buffer(data: np.ndarray, s: int, e: int, data_rate: int,
                            is_fm: bool, dc_remove: bool, auto_norm: bool,
                            fm_min: float, fm_max: float,
                            ch_enabled: list, ch_gains: list, ch_pans: list):
    """
    Arka plan thread'inde çalışan ses sentezleyici + FFT hesaplayıcı.
    data: shape (dims, total_n)
    """
    dims = data.shape[0]
    k = e - s
    duration = min(MAX_AUDIO_SECONDS, k / float(data_rate))
    m = max(64, int(round(duration * AUDIO_SR)))

    t_orig = np.linspace(0.0, 1.0, k, dtype=np.float64)
    t_audio = np.linspace(0.0, 1.0, m, dtype=np.float64)

    left = np.zeros(m, dtype=np.float32)
    right = np.zeros(m, dtype=np.float32)
    active_count = 0

    for ch_idx in range(dims):
        if not ch_enabled[ch_idx]:
            continue
        active_count += 1
        ch = data[ch_idx, s:e]

        if is_fm:
            c_min = float(np.min(ch))
            c_max = float(np.max(ch))
            span = c_max - c_min
            if span > 1e-12:
                norm = (ch - c_min) / span
            else:
                norm = np.zeros(k, dtype=np.float64)
            norm_interp = np.interp(t_audio, t_orig, norm)
            inst_freq = fm_min + norm_interp * (fm_max - fm_min)
            # Faz birikiminde hassasiyet için float64
            phase = (2.0 * np.pi / AUDIO_SR) * np.cumsum(inst_freq)
            sig = np.sin(phase).astype(np.float32)
        else:
            work = ch.astype(np.float64, copy=True)
            if dc_remove:
                work -= np.mean(work)
            peak = float(np.max(np.abs(work)))
            if peak > 1e-12:
                work /= peak
            sig = np.interp(t_audio, t_orig, work).astype(np.float32)

        gain = float(ch_gains[ch_idx])
        pan = float(ch_pans[ch_idx])
        angle = (pan + 1.0) * 0.25 * math.pi
        left += sig * np.float32(gain * math.cos(angle))
        right += sig * np.float32(gain * math.sin(angle))

    if active_count > 0:
        max_abs = float(max(np.max(np.abs(left)), np.max(np.abs(right))))
        if max_abs > 1e-12 and (auto_norm or max_abs > 1.0):
            scale = np.float32(0.92 / max_abs)
            left *= scale
            right *= scale

    fade_len = min(int(0.01 * AUDIO_SR), m // 4)
    if fade_len > 1:
        fade = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        left[:fade_len] *= fade
        right[:fade_len] *= fade
        left[-fade_len:] *= fade[::-1]
        right[-fade_len:] *= fade[::-1]

    stereo = np.empty((m, 2), dtype=np.float32)
    stereo[:, 0] = left
    stereo[:, 1] = right

    # FFT (arka planda hesapla)
    n_fft = min(m, 32768)
    freqs_out, spec_db_out = None, None
    if n_fft >= 32:
        mono = 0.5 * (left[:n_fft] + right[:n_fft])
        spec = np.abs(np.fft.rfft(mono * np.hanning(n_fft)))
        spec_db = 20.0 * np.log10(spec / (np.max(spec) + 1e-12) + 1e-6)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / AUDIO_SR)
        mask = freqs <= 8000.0
        freqs_out = freqs[mask]
        spec_db_out = spec_db[mask]

    return stereo, duration, freqs_out, spec_db_out


# =============================================================================
# ARKA PLAN İŞ PARÇACIKLARI (QThread)
# =============================================================================
class SolverWorker(QThread):
    finished_signal = pyqtSignal(object, object, str, float)
    error_signal = pyqtSignal(str)

    def __init__(self, args):
        super().__init__()
        self.args = args

    def run(self):
        try:
            data, diverged_at, backend, elapsed_ms = solve_system(*self.args)
            self.finished_signal.emit(data, diverged_at, backend, elapsed_ms)
        except Exception as exc:
            self.error_signal.emit(str(exc))


class SynthWorker(QThread):
    finished_signal = pyqtSignal(int, object, float, object, object)

    def __init__(self, gen_id: int, args: tuple):
        super().__init__()
        self.gen_id = gen_id
        self.args = args

    def run(self):
        stereo, duration, freqs, spec_db = synthesize_audio_buffer(*self.args)
        self.finished_signal.emit(self.gen_id, stereo, duration, freqs, spec_db)


# =============================================================================
# ANA ARAYÜZ
# =============================================================================
class ChaosSonifierGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.lang = "tr"
        self.presets = load_presets_from_file(PRESETS_FILE)

        self.resize(1420, 860)

        self.data = None  # shape: (dims, n) C-contiguous float64
        self.data_dims = 3
        self.audio_buffer = np.zeros((1, 2), dtype=np.float32)
        self.audio_lock = threading.Lock()
        self.stream = None
        self.solver_worker = None
        self.synth_worker = None
        self._synth_gen = 0
        self._synth_pending = False

        self.is_playing = False
        self.loop_enabled = True
        self.play_pos = 0
        self._syncing_region = False
        self._loading_preset = False

        pg.setConfigOptions(antialias=False, background="#121418", foreground="#d0d4dc")
        self._apply_dark_theme()
        self._build_ui()
        self._apply_language()

        # Debounce zamanlayıcı (ses sentezi için)
        self.synth_timer = QTimer(self)
        self.synth_timer.setSingleShot(True)
        self.synth_timer.setInterval(120)
        self.synth_timer.timeout.connect(self._start_audio_synthesis)

        # Canlı oynatma imleci (20 FPS)
        self.ui_timer = QTimer(self)
        self.ui_timer.setInterval(50)
        self.ui_timer.timeout.connect(self._update_playhead)

        self._populate_preset_combo()
        if self.preset_combo.count() > 0:
            self._load_preset(self.preset_combo.currentText())
        self.run_solver()

    def _tr(self, key: str) -> str:
        return TRANSLATIONS[self.lang][key]

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #181b20; color: #e0e4ec; font-size: 12px; }
            QGroupBox {
                border: 1px solid #2e3440; border-radius: 6px; margin-top: 8px;
                padding-top: 10px; font-weight: bold; color: #88c0d0;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #222730; border: 1px solid #3b4252;
                border-radius: 4px; padding: 4px; color: #eceff4;
            }
            QPushButton {
                background-color: #2e3440; border: 1px solid #4c566a;
                border-radius: 5px; padding: 6px 10px; font-weight: bold;
            }
            QPushButton:hover { background-color: #3b4252; }
            QPushButton#solveBtn { background-color: #2b5b84; border-color: #3a7ca5; }
            QPushButton#solveBtn:hover { background-color: #3670a0; }
            QPushButton#playBtn { background-color: #2e7d32; border-color: #43a047; }
            QPushButton#playBtn:hover { background-color: #388e3c; }
            QPushButton#stopBtn { background-color: #b71c1c; border-color: #e53935; }
            QPushButton#stopBtn:hover { background-color: #c62828; }
        """)

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)

        splitter = QSplitter(QT_HORIZONTAL)
        main_layout.addWidget(splitter)

        # --- SOL PANEL ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(420)
        scroll.setMaximumWidth(500)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setSpacing(8)
        scroll.setWidget(left_container)
        splitter.addWidget(scroll)

        # Dil Seçici (TR / EN)
        lang_bar = QHBoxLayout()
        self.lang_label = QLabel()
        self.lang_combo = QComboBox()
        self.lang_combo.addItem("Türkçe", "tr")
        self.lang_combo.addItem("English", "en")
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)
        lang_bar.addWidget(self.lang_label)
        lang_bar.addWidget(self.lang_combo)
        lang_bar.addStretch()
        left_layout.addLayout(lang_bar)

        # 1. Denklem ve Sistem Tanımı
        self.eq_group = QGroupBox()
        eq_grid = QGridLayout(self.eq_group)

        self.preset_label = QLabel()
        self.preset_combo = QComboBox()
        self.preset_combo.currentTextChanged.connect(self._on_preset_selected)

        self.reload_btn = QPushButton()
        self.reload_btn.clicked.connect(self._reload_presets_file)
        self.save_preset_btn = QPushButton()
        self.save_preset_btn.clicked.connect(self._save_current_preset)

        preset_row = QHBoxLayout()
        preset_row.addWidget(self.preset_combo, 1)
        preset_row.addWidget(self.reload_btn)
        preset_row.addWidget(self.save_preset_btn)

        eq_grid.addWidget(self.preset_label, 0, 0)
        eq_grid.addLayout(preset_row, 0, 1, 1, 3)

        self.type_label = QLabel()
        self.type_combo = QComboBox()
        for key in SYSTEM_TYPES:
            self.type_combo.addItem(key, key)
        self.type_combo.currentIndexChanged.connect(self._on_system_type_changed)
        eq_grid.addWidget(self.type_label, 1, 0)
        eq_grid.addWidget(self.type_combo, 1, 1, 1, 3)

        self.eq1_label = QLabel("dx/dt =")
        self.eq2_label = QLabel("dy/dt =")
        self.eq3_label = QLabel("dz/dt =")
        self.eq1_edit = QLineEdit()
        self.eq2_edit = QLineEdit()
        self.eq3_edit = QLineEdit()
        self.params_label = QLabel()
        self.param_edit = QLineEdit()

        eq_grid.addWidget(self.eq1_label, 2, 0)
        eq_grid.addWidget(self.eq1_edit, 2, 1, 1, 3)
        eq_grid.addWidget(self.eq2_label, 3, 0)
        eq_grid.addWidget(self.eq2_edit, 3, 1, 1, 3)
        eq_grid.addWidget(self.eq3_label, 4, 0)
        eq_grid.addWidget(self.eq3_edit, 4, 1, 1, 3)
        eq_grid.addWidget(self.params_label, 5, 0)
        eq_grid.addWidget(self.param_edit, 5, 1, 1, 3)

        self.init_label = QLabel()
        self.x0_spin = QDoubleSpinBox()
        self.y0_spin = QDoubleSpinBox()
        self.z0_spin = QDoubleSpinBox()
        for sp in (self.x0_spin, self.y0_spin, self.z0_spin):
            sp.setRange(-10000.0, 10000.0)
            sp.setDecimals(4)
            sp.setSingleStep(0.1)
            sp.setKeyboardTracking(False)

        eq_grid.addWidget(self.init_label, 6, 0)
        eq_grid.addWidget(self.x0_spin, 6, 1)
        eq_grid.addWidget(self.y0_spin, 6, 2)
        eq_grid.addWidget(self.z0_spin, 6, 3)
        left_layout.addWidget(self.eq_group)

        # 2. Sayısal Çözücü
        self.rk_group = QGroupBox()
        rk_grid = QGridLayout(self.rk_group)

        self.dt_label = QLabel()
        self.dt_spin = QDoubleSpinBox()
        self.dt_spin.setRange(0.000001, 10.0)
        self.dt_spin.setDecimals(6)
        self.dt_spin.setSingleStep(0.001)
        self.dt_spin.setValue(0.005)
        self.dt_spin.setKeyboardTracking(False)

        self.steps_label = QLabel()
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(100, 1000000)
        self.steps_spin.setSingleStep(1000)
        self.steps_spin.setValue(15000)
        self.steps_spin.setKeyboardTracking(False)

        self.solve_btn = QPushButton()
        self.solve_btn.setObjectName("solveBtn")
        self.solve_btn.clicked.connect(self.run_solver)

        rk_grid.addWidget(self.dt_label, 0, 0)
        rk_grid.addWidget(self.dt_spin, 0, 1)
        rk_grid.addWidget(self.steps_label, 0, 2)
        rk_grid.addWidget(self.steps_spin, 0, 3)
        rk_grid.addWidget(self.solve_btn, 1, 0, 1, 4)
        left_layout.addWidget(self.rk_group)

        # 3. Oynatma Aralığı
        self.rng_group = QGroupBox()
        rng_grid = QGridLayout(self.rng_group)

        self.start_label = QLabel()
        self.end_label = QLabel()
        self.start_spin = QSpinBox()
        self.end_spin = QSpinBox()
        for sp in (self.start_spin, self.end_spin):
            sp.setRange(0, 1000000)
            sp.setKeyboardTracking(False)
        self.start_spin.setValue(1000)
        self.end_spin.setValue(8000)

        self.start_spin.valueChanged.connect(self._on_range_spin_changed)
        self.end_spin.valueChanged.connect(self._on_range_spin_changed)

        rng_grid.addWidget(self.start_label, 0, 0)
        rng_grid.addWidget(self.start_spin, 0, 1)
        rng_grid.addWidget(self.end_label, 0, 2)
        rng_grid.addWidget(self.end_spin, 0, 3)
        left_layout.addWidget(self.rng_group)

        # 4. Ses Sentezi ve Modülasyon
        self.snd_group = QGroupBox()
        snd_grid = QGridLayout(self.snd_group)

        self.mode_label = QLabel()
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["PCM", "FM"])
        self.mode_combo.currentIndexChanged.connect(self._schedule_audio_update)

        self.rate_label = QLabel()
        self.rate_spin = QSpinBox()
        self.rate_spin.setRange(50, 48000)
        self.rate_spin.setSingleStep(500)
        self.rate_spin.setValue(2500)
        self.rate_spin.setSuffix(" Hz")
        self.rate_spin.setKeyboardTracking(False)
        self.rate_spin.valueChanged.connect(self._schedule_audio_update)

        self.duration_label = QLabel("")
        self.duration_label.setStyleSheet("color: #a3be8c; font-weight: bold;")

        self.fm_min_label = QLabel()
        self.fm_min_spin = QSpinBox()
        self.fm_min_spin.setRange(20, 10000)
        self.fm_min_spin.setSingleStep(50)
        self.fm_min_spin.setValue(180)
        self.fm_min_spin.setSuffix(" Hz")
        self.fm_min_spin.setKeyboardTracking(False)
        self.fm_min_spin.valueChanged.connect(self._on_fm_edited)

        self.fm_max_label = QLabel()
        self.fm_max_spin = QSpinBox()
        self.fm_max_spin.setRange(40, 18000)
        self.fm_max_spin.setSingleStep(50)
        self.fm_max_spin.setValue(1200)
        self.fm_max_spin.setSuffix(" Hz")
        self.fm_max_spin.setKeyboardTracking(False)
        self.fm_max_spin.valueChanged.connect(self._on_fm_edited)

        self.dc_check = QCheckBox()
        self.dc_check.setChecked(True)
        self.dc_check.stateChanged.connect(self._schedule_audio_update)

        self.norm_check = QCheckBox()
        self.norm_check.setChecked(True)
        self.norm_check.stateChanged.connect(self._schedule_audio_update)

        snd_grid.addWidget(self.mode_label, 0, 0)
        snd_grid.addWidget(self.mode_combo, 0, 1, 1, 3)
        snd_grid.addWidget(self.rate_label, 1, 0)
        snd_grid.addWidget(self.rate_spin, 1, 1, 1, 2)
        snd_grid.addWidget(self.duration_label, 1, 3)
        snd_grid.addWidget(self.fm_min_label, 2, 0)
        snd_grid.addWidget(self.fm_min_spin, 2, 1)
        snd_grid.addWidget(self.fm_max_label, 2, 2)
        snd_grid.addWidget(self.fm_max_spin, 2, 3)
        snd_grid.addWidget(self.dc_check, 3, 0, 1, 2)
        snd_grid.addWidget(self.norm_check, 3, 2, 1, 2)
        left_layout.addWidget(self.snd_group)

        # 5. Stereo Mikser
        self.mix_group = QGroupBox()
        mix_grid = QGridLayout(self.mix_group)
        self.ch_header_lbl = QLabel()
        self.gain_header_lbl = QLabel()
        self.pan_header_lbl = QLabel()
        mix_grid.addWidget(self.ch_header_lbl, 0, 0)
        mix_grid.addWidget(self.gain_header_lbl, 0, 1)
        mix_grid.addWidget(self.pan_header_lbl, 0, 2)

        self.ch_checks, self.ch_gains, self.ch_pans = [], [], []
        defaults = [
            ("X", "#00d8ff", True, 80, -70),
            ("Y", "#ff6b6b", True, 80, 70),
            ("Z", "#a3be8c", True, 80, 0),
        ]
        for idx, (name, color, checked, gain_val, pan_val) in enumerate(defaults):
            cb = QCheckBox(name)
            cb.setChecked(checked)
            cb.setStyleSheet(f"color: {color}; font-weight: bold;")
            cb.stateChanged.connect(self._on_channel_toggled)

            g_slider = QSlider(QT_HORIZONTAL)
            g_slider.setRange(0, 100)
            g_slider.setValue(gain_val)
            g_slider.valueChanged.connect(self._schedule_audio_update)

            p_slider = QSlider(QT_HORIZONTAL)
            p_slider.setRange(-100, 100)
            p_slider.setValue(pan_val)
            p_slider.valueChanged.connect(self._schedule_audio_update)

            mix_grid.addWidget(cb, idx + 1, 0)
            mix_grid.addWidget(g_slider, idx + 1, 1)
            mix_grid.addWidget(p_slider, idx + 1, 2)

            self.ch_checks.append(cb)
            self.ch_gains.append(g_slider)
            self.ch_pans.append(p_slider)

        left_layout.addWidget(self.mix_group)

        # 6. Oynatma & Kayıt
        self.trans_group = QGroupBox()
        trans_layout = QGridLayout(self.trans_group)

        self.play_btn = QPushButton()
        self.play_btn.setObjectName("playBtn")
        self.play_btn.clicked.connect(self.start_playback)

        self.stop_btn = QPushButton()
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.clicked.connect(self.stop_playback)

        self.loop_check = QCheckBox()
        self.loop_check.setChecked(True)
        self.loop_check.stateChanged.connect(self._on_loop_changed)

        self.export_btn = QPushButton()
        self.export_btn.clicked.connect(self.export_wav)

        trans_layout.addWidget(self.play_btn, 0, 0)
        trans_layout.addWidget(self.stop_btn, 0, 1)
        trans_layout.addWidget(self.loop_check, 1, 0)
        trans_layout.addWidget(self.export_btn, 1, 1)
        left_layout.addWidget(self.trans_group)

        left_layout.addStretch()

        # --- SAĞ PANEL (GRAFİKLER) ---
        right_splitter = QSplitter(QT_VERTICAL)
        splitter.addWidget(right_splitter)

        self.ts_plot = pg.PlotWidget()
        self.ts_plot.showGrid(x=True, y=True, alpha=0.25)
        self.ts_plot.setClipToView(True)
        self.ts_plot.setDownsampling(auto=True, mode="peak")
        self.ts_plot.addLegend(offset=(10, 10))

        self.curve_x = self.ts_plot.plot(pen=pg.mkPen("#00d8ff", width=1), name="x")
        self.curve_y = self.ts_plot.plot(pen=pg.mkPen("#ff6b6b", width=1), name="y")
        self.curve_z = self.ts_plot.plot(pen=pg.mkPen("#a3be8c", width=1), name="z")
        self.ts_curves = [self.curve_x, self.curve_y, self.curve_z]

        self.region = pg.LinearRegionItem(
            values=(1000, 8000),
            brush=pg.mkBrush(136, 192, 208, 40),
            pen=pg.mkPen("#88c0d0", width=1.5),
        )
        self.region.sigRegionChanged.connect(self._on_region_dragging)
        self.region.sigRegionChangeFinished.connect(self._on_region_finished)
        self.ts_plot.addItem(self.region)

        self.playhead = pg.InfiniteLine(
            pos=1000, angle=90, movable=False, pen=pg.mkPen("#ebcb8b", width=2)
        )
        self.ts_plot.addItem(self.playhead)
        right_splitter.addWidget(self.ts_plot)

        bottom_widget = QWidget()
        bottom_layout = QHBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 0, 0, 0)

        phase_container = QWidget()
        phase_vbox = QVBoxLayout(phase_container)
        phase_vbox.setContentsMargins(0, 0, 0, 0)

        phase_bar = QHBoxLayout()
        self.phase_plane_label = QLabel()
        phase_bar.addWidget(self.phase_plane_label)
        self.plane_combo = QComboBox()
        self.plane_combo.addItems(["X - Y", "X - Z", "Y - Z"])
        self.plane_combo.currentIndexChanged.connect(self._update_phase_plot)
        phase_bar.addWidget(self.plane_combo)
        phase_bar.addStretch()
        phase_vbox.addLayout(phase_bar)

        self.phase_plot = pg.PlotWidget()
        self.phase_plot.showGrid(x=True, y=True, alpha=0.25)
        self.phase_full_curve = self.phase_plot.plot(pen=pg.mkPen((120, 130, 150, 70), width=1))
        self.phase_sel_curve = self.phase_plot.plot(pen=pg.mkPen("#88c0d0", width=1.2))
        self.phase_dot = self.phase_plot.plot(
            pen=None, symbol="o", symbolSize=8,
            symbolBrush=pg.mkBrush("#ebcb8b"), symbolPen=pg.mkPen("#121418"),
        )
        phase_vbox.addWidget(self.phase_plot)
        bottom_layout.addWidget(phase_container)

        self.fft_plot = pg.PlotWidget()
        self.fft_plot.showGrid(x=True, y=True, alpha=0.25)
        self.fft_curve = self.fft_plot.plot(pen=pg.mkPen("#b48ead", width=1.2))
        bottom_layout.addWidget(self.fft_plot)

        right_splitter.addWidget(bottom_widget)
        right_splitter.setSizes([430, 370])
        splitter.setSizes([440, 980])

        self.status = QStatusBar()
        self.setStatusBar(self.status)

    # ---------------- DİL YÖNETİMİ ----------------
    def _on_language_changed(self):
        self.lang = self.lang_combo.currentData() or "tr"
        self._apply_language()

    def _apply_language(self):
        t = TRANSLATIONS[self.lang]
        self.setWindowTitle(t["window_title"])
        self.lang_label.setText(t["lang_label"])

        self.eq_group.setTitle(t["grp_eq"])
        self.preset_label.setText(t["preset_label"])
        self.reload_btn.setText(t["btn_reload"])
        self.save_preset_btn.setText(t["btn_save_preset"])
        self.type_label.setText(t["type_label"])

        self.type_combo.blockSignals(True)
        for i, key in enumerate(SYSTEM_TYPES):
            self.type_combo.setItemText(i, t["sys_types"][key])
        self.type_combo.blockSignals(False)

        self.params_label.setText(t["params_label"])
        self.init_label.setText(t["init_label"])

        self.rk_group.setTitle(t["grp_solver"])
        self.dt_label.setText(t["dt_label"])
        self.steps_label.setText(t["steps_label"])
        if self.solver_worker is not None and self.solver_worker.isRunning():
            self.solve_btn.setText(t["btn_solving"])
        else:
            self.solve_btn.setText(t["btn_solve"])

        self.rng_group.setTitle(t["grp_range"])
        self.start_label.setText(t["start_label"])
        self.end_label.setText(t["end_label"])

        self.snd_group.setTitle(t["grp_sound"])
        self.mode_label.setText(t["mode_label"])
        self.mode_combo.blockSignals(True)
        for i, label in enumerate(t["modes"]):
            self.mode_combo.setItemText(i, label)
        self.mode_combo.blockSignals(False)

        self.rate_label.setText(t["rate_label"])
        self.fm_min_label.setText(t["fm_min"])
        self.fm_max_label.setText(t["fm_max"])
        self.dc_check.setText(t["dc_check"])
        self.norm_check.setText(t["norm_check"])

        self.mix_group.setTitle(t["grp_mixer"])
        self.ch_header_lbl.setText(t["ch_header"])
        self.gain_header_lbl.setText(t["gain_header"])
        self.pan_header_lbl.setText(t["pan_header"])

        self.trans_group.setTitle(t["grp_transport"])
        self.play_btn.setText(t["btn_play"])
        self.stop_btn.setText(t["btn_stop"])
        self.loop_check.setText(t["loop_check"])
        self.export_btn.setText(t["btn_export"])

        self.ts_plot.setTitle(t["ts_title"])
        self.ts_plot.setLabel("bottom", t["ts_xlabel"])
        self.ts_plot.setLabel("left", t["ts_ylabel"])
        self.phase_plane_label.setText(t["phase_plane_label"])
        self.fft_plot.setTitle(t["fft_title"])
        self.fft_plot.setLabel("bottom", t["fft_xlabel"])
        self.fft_plot.setLabel("left", t["fft_ylabel"])

        self._update_phase_controls_for_dims(self.data_dims)
        if self.data is not None:
            self._update_phase_plot()

    # ---------------- SİSTEM TİPİ VE PRESET YÖNETİMİ ----------------
    def _current_sys_type(self) -> str:
        return self.type_combo.currentData() or "3d_ode"

    def _dims_for_type(self, sys_type: str) -> int:
        if sys_type == "3d_ode":
            return 3
        if sys_type in ("2d_ode", "2d_map"):
            return 2
        return 1

    def _on_system_type_changed(self):
        sys_type = self._current_sys_type()
        dims = self._dims_for_type(sys_type)

        # Denklem etiketleri
        if sys_type == "3d_ode":
            self.eq1_label.setText("dx/dt =")
            self.eq2_label.setText("dy/dt =")
            self.eq3_label.setText("dz/dt =")
        elif sys_type == "2d_ode":
            self.eq1_label.setText("dx/dt =")
            self.eq2_label.setText("dy/dt =")
        elif sys_type == "1d_map":
            self.eq1_label.setText("x[n+1] =")
        elif sys_type == "2d_map":
            self.eq1_label.setText("x[n+1] =")
            self.eq2_label.setText("y[n+1] =")
        elif sys_type == "1d_func":
            self.eq1_label.setText("x(t) =")

        # Görünürlükler
        self.eq2_label.setVisible(dims >= 2)
        self.eq2_edit.setVisible(dims >= 2)
        self.eq3_label.setVisible(dims >= 3)
        self.eq3_edit.setVisible(dims >= 3)

        needs_init = sys_type != "1d_func"
        self.init_label.setVisible(needs_init)
        self.x0_spin.setVisible(needs_init)
        self.y0_spin.setVisible(needs_init and dims >= 2)
        self.z0_spin.setVisible(needs_init and dims >= 3)

        needs_dt = sys_type in ("3d_ode", "2d_ode", "1d_func")
        self.dt_label.setVisible(needs_dt)
        self.dt_spin.setVisible(needs_dt)

        # Mikser kanalları
        for idx in range(3):
            vis = idx < dims
            self.ch_checks[idx].setVisible(vis)
            self.ch_gains[idx].setVisible(vis)
            self.ch_pans[idx].setVisible(vis)

    def _populate_preset_combo(self, select_name: str = None):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for name in self.presets.keys():
            self.preset_combo.addItem(name)
        if select_name and select_name in self.presets:
            self.preset_combo.setCurrentText(select_name)
        self.preset_combo.blockSignals(False)

    def _on_preset_selected(self, name: str):
        if name and name in self.presets:
            self._load_preset(name)

    def _load_preset(self, name: str):
        p = self.presets[name]
        self._loading_preset = True
        idx = self.type_combo.findData(p["type"])
        if idx >= 0:
            self.type_combo.setCurrentIndex(idx)
        self._on_system_type_changed()

        self.eq1_edit.setText(p["eq1"])
        self.eq2_edit.setText(p["eq2"])
        self.eq3_edit.setText(p["eq3"])
        self.param_edit.setText(p["params"])
        self.x0_spin.setValue(p["x0"])
        self.y0_spin.setValue(p["y0"])
        self.z0_spin.setValue(p["z0"])
        self.dt_spin.setValue(p["dt"])
        self.steps_spin.setValue(p["steps"])

        # Boyuta göre dengeli stereo pan ayarı
        dims = self._dims_for_type(p["type"])
        default_pans = {1: (0, 0, 0), 2: (-60, 60, 0), 3: (-70, 70, 0)}[dims]
        for i in range(3):
            self.ch_pans[i].blockSignals(True)
            self.ch_pans[i].setValue(default_pans[i])
            self.ch_pans[i].blockSignals(False)
            self.ch_checks[i].blockSignals(True)
            self.ch_checks[i].setChecked(i < dims)
            self.ch_checks[i].blockSignals(False)

        self._loading_preset = False

    def _reload_presets_file(self):
        current = self.preset_combo.currentText()
        try:
            self.presets = load_presets_from_file(PRESETS_FILE)
            self._populate_preset_combo(select_name=current)
            self.status.showMessage(
                self._tr("status_reloaded").format(path=os.path.basename(PRESETS_FILE), count=len(self.presets)),
                4000,
            )
        except Exception as exc:
            QMessageBox.critical(self, self._tr("err_file_title"), self._tr("err_file_body").format(err=exc))

    def _save_current_preset(self):
        name, ok = QInputDialog.getText(
            self, self._tr("save_preset_title"), self._tr("save_preset_prompt")
        )
        if not ok or not name.strip():
            return
        name = name.strip()
        preset = {
            "type": self._current_sys_type(),
            "eq1": self.eq1_edit.text().strip(),
            "eq2": self.eq2_edit.text().strip(),
            "eq3": self.eq3_edit.text().strip(),
            "params": self.param_edit.text().strip(),
            "x0": self.x0_spin.value(),
            "y0": self.y0_spin.value(),
            "z0": self.z0_spin.value(),
            "dt": self.dt_spin.value(),
            "steps": self.steps_spin.value(),
        }
        try:
            save_preset_to_file(name, preset, PRESETS_FILE)
            self.presets = load_presets_from_file(PRESETS_FILE)
            self._populate_preset_combo(select_name=name)
            self.status.showMessage(self._tr("status_saved_preset").format(name=name), 4000)
        except Exception as exc:
            QMessageBox.critical(self, self._tr("err_file_title"), self._tr("err_file_body").format(err=exc))

    # ---------------- ARKA PLAN ÇÖZÜCÜ ----------------
    def run_solver(self):
        if self.solver_worker is not None and self.solver_worker.isRunning():
            return
        self.stop_playback()
        self.solve_btn.setEnabled(False)
        self.solve_btn.setText(self._tr("btn_solving"))
        self.status.showMessage(self._tr("status_solving"), 0)

        args = (
            self._current_sys_type(),
            self.eq1_edit.text(), self.eq2_edit.text(), self.eq3_edit.text(),
            self.param_edit.text(),
            self.x0_spin.value(), self.y0_spin.value(), self.z0_spin.value(),
            self.dt_spin.value(), self.steps_spin.value(),
            self._tr("err_param_fmt"),
        )
        self.solver_worker = SolverWorker(args)
        self.solver_worker.finished_signal.connect(self._on_solve_finished)
        self.solver_worker.error_signal.connect(self._on_solve_error)
        self.solver_worker.start()

    def _on_solve_error(self, err_msg: str):
        self.solve_btn.setEnabled(True)
        self.solve_btn.setText(self._tr("btn_solve"))
        self.status.clearMessage()
        QMessageBox.critical(
            self, self._tr("err_solver_title"), self._tr("err_solver_body").format(err=err_msg)
        )

    def _update_phase_controls_for_dims(self, dims: int):
        prev_idx = self.plane_combo.currentIndex()
        self.plane_combo.blockSignals(True)
        self.plane_combo.clear()
        if dims == 3:
            self.plane_combo.addItems(["X - Y", "X - Z", "Y - Z"])
            self.plane_combo.setCurrentIndex(min(max(0, prev_idx), 2))
            self.plane_combo.setEnabled(True)
            self.phase_plot.setTitle(self._tr("phase_title"))
        elif dims == 2:
            self.plane_combo.addItems(["X - Y"])
            self.plane_combo.setCurrentIndex(0)
            self.plane_combo.setEnabled(False)
            self.phase_plot.setTitle(self._tr("phase_title"))
        else:
            self.plane_combo.addItems([self._tr("phase_1d_item")])
            self.plane_combo.setCurrentIndex(0)
            self.plane_combo.setEnabled(False)
            self.phase_plot.setTitle(self._tr("phase_return_title"))
        self.plane_combo.blockSignals(False)

    def _on_solve_finished(self, data, diverged_at, backend: str, elapsed_ms: float):
        self.solve_btn.setEnabled(True)
        self.solve_btn.setText(self._tr("btn_solve"))
        self.data = data  # shape (dims, n), C-contiguous
        dims, n = data.shape
        self.data_dims = dims

        # Zaman serisi eğrileri (her kanal bellekte bitişik)
        self.curve_x.setData(data[0])
        self.curve_y.setData(data[1] if dims >= 2 else [])
        self.curve_z.setData(data[2] if dims >= 3 else [])
        self._sync_curve_visibility()

        self._syncing_region = True
        self.start_spin.setRange(0, max(0, n - 2))
        self.end_spin.setRange(2, n)
        if self.end_spin.value() > n or self.start_spin.value() >= self.end_spin.value():
            self.start_spin.setValue(min(1000, n // 10))
            self.end_spin.setValue(min(8000, n))
        self.region.setBounds([0, n])
        self.region.setRegion([self.start_spin.value(), self.end_spin.value()])
        self._syncing_region = False

        self._update_phase_controls_for_dims(dims)
        self._update_phase_plot()
        self._start_audio_synthesis()

        if diverged_at is not None:
            self.status.showMessage(
                self._tr("status_diverged").format(at=diverged_at, backend=backend, ms=elapsed_ms),
                8000,
            )
        else:
            self.status.showMessage(
                self._tr("status_done").format(backend=backend, n=n, ms=elapsed_ms),
                5000,
            )

    # ---------------- ARALIK VE DEBOUNCE GÜNCELLEMELERİ ----------------
    def _sync_curve_visibility(self):
        for idx, curve in enumerate(self.ts_curves):
            curve.setVisible(idx < self.data_dims and self.ch_checks[idx].isChecked())

    def _on_channel_toggled(self):
        self._sync_curve_visibility()
        self._schedule_audio_update()

    def _schedule_audio_update(self):
        if self.data is not None and not self._loading_preset:
            self.synth_timer.start()

    def _on_fm_edited(self):
        if self.mode_combo.currentIndex() != 1:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(1)
            self.mode_combo.blockSignals(False)
        self._schedule_audio_update()

    def _on_region_dragging(self):
        if self._syncing_region or self.data is None:
            return
        n = self.data.shape[1]
        r_min, r_max = self.region.getRegion()
        s = max(0, int(round(r_min)))
        e = min(n, int(round(r_max)))
        if e <= s + 1:
            e = min(n, s + 2)

        self._syncing_region = True
        self.start_spin.setValue(s)
        self.end_spin.setValue(e)
        self._syncing_region = False

    def _on_region_finished(self):
        if self.data is not None:
            self._update_phase_plot()
            self._schedule_audio_update()

    def _on_range_spin_changed(self):
        if self._syncing_region or self.data is None:
            return
        s, e = self.start_spin.value(), self.end_spin.value()
        if e <= s + 1:
            return
        self._syncing_region = True
        self.region.setRegion([s, e])
        self._syncing_region = False
        self._update_phase_plot()
        self._schedule_audio_update()

    def _update_phase_plot(self):
        if self.data is None:
            return
        dims, n = self.data.shape
        s = self.start_spin.value()
        e = min(n, self.end_spin.value())

        if dims == 1:
            if n < 2:
                return
            self.phase_plot.setLabel("bottom", "x[n]")
            self.phase_plot.setLabel("left", "x[n+1]")
            step_full = max(1, (n - 1) // MAX_PHASE_PLOT_POINTS)
            self.phase_full_curve.setData(self.data[0, :-1:step_full], self.data[0, 1::step_full])
            if e > s + 2:
                step_sel = max(1, (e - s - 1) // MAX_PHASE_PLOT_POINTS)
                self.phase_sel_curve.setData(
                    self.data[0, s:e - 1:step_sel], self.data[0, s + 1:e:step_sel]
                )
                self.phase_dot.setData([self.data[0, s]], [self.data[0, min(n - 1, s + 1)]])
            return

        plane_map = {0: (0, 1, "x", "y"), 1: (0, 2, "x", "z"), 2: (1, 2, "y", "z")}
        idx = self.plane_combo.currentIndex() if dims == 3 else 0
        i1, i2, l1, l2 = plane_map.get(idx, (0, 1, "x", "y"))

        self.phase_plot.setLabel("bottom", l1)
        self.phase_plot.setLabel("left", l2)

        step_full = max(1, n // MAX_PHASE_PLOT_POINTS)
        self.phase_full_curve.setData(self.data[i1, ::step_full], self.data[i2, ::step_full])

        if e > s + 1:
            step_sel = max(1, (e - s) // MAX_PHASE_PLOT_POINTS)
            self.phase_sel_curve.setData(self.data[i1, s:e:step_sel], self.data[i2, s:e:step_sel])
            self.phase_dot.setData([self.data[i1, s]], [self.data[i2, s]])

    # ---------------- ARKA PLANDA SES SENTEZ MOTORU ----------------
    def _start_audio_synthesis(self):
        if self.data is None:
            return
        n = self.data.shape[1]
        s = self.start_spin.value()
        e = min(n, self.end_spin.value())
        if e <= s + 1:
            return

        if self.synth_worker is not None and self.synth_worker.isRunning():
            self._synth_pending = True
            return

        self._synth_pending = False
        self._synth_gen += 1
        gen_id = self._synth_gen

        fm_min = float(self.fm_min_spin.value())
        fm_max = float(max(fm_min + 10.0, self.fm_max_spin.value()))

        args = (
            self.data,
            s,
            e,
            self.rate_spin.value(),
            self.mode_combo.currentIndex() == 1,
            self.dc_check.isChecked(),
            self.norm_check.isChecked(),
            fm_min,
            fm_max,
            [cb.isChecked() for cb in self.ch_checks],
            [sl.value() / 100.0 for sl in self.ch_gains],
            [sl.value() / 100.0 for sl in self.ch_pans],
        )
        self.synth_worker = SynthWorker(gen_id, args)
        self.synth_worker.finished_signal.connect(self._on_synth_finished)
        self.synth_worker.start()

    def _on_synth_finished(self, gen_id: int, stereo, duration: float, freqs, spec_db):
        if gen_id == self._synth_gen:
            self.duration_label.setText(self._tr("dur_fmt").format(dur=duration))
            with self.audio_lock:
                self.audio_buffer = stereo
                if self.play_pos >= len(stereo):
                    self.play_pos = 0
            if freqs is not None and spec_db is not None:
                self.fft_curve.setData(freqs, spec_db)

        if self._synth_pending:
            self._synth_pending = False
            self._start_audio_synthesis()

    # ---------------- GERÇEK ZAMANLI OYNATMA (THREAD-SAFE) ----------------
    def _on_loop_changed(self):
        self.loop_enabled = self.loop_check.isChecked()

    def _audio_callback(self, outdata, frames, time_info, status):
        with self.audio_lock:
            buf = self.audio_buffer
            buf_len = len(buf)
            if buf_len == 0 or not self.is_playing:
                outdata.fill(0)
                return

            loop = self.loop_enabled
            out_idx = 0
            while out_idx < frames:
                rem = frames - out_idx
                avail = buf_len - self.play_pos
                if avail <= 0:
                    if loop:
                        self.play_pos = 0
                        avail = buf_len
                    else:
                        outdata[out_idx:].fill(0)
                        self.is_playing = False
                        break
                chunk = min(rem, avail)
                outdata[out_idx:out_idx + chunk] = buf[self.play_pos:self.play_pos + chunk]
                self.play_pos += chunk
                out_idx += chunk

    def start_playback(self):
        if self.data is None or len(self.audio_buffer) < 2:
            return
        self.stop_playback()
        self.play_pos = 0
        self.is_playing = True
        try:
            self.stream = sd.OutputStream(
                samplerate=AUDIO_SR, channels=2, dtype="float32",
                callback=self._audio_callback,
            )
            self.stream.start()
            self.ui_timer.start()
            self.status.showMessage(self._tr("status_playing"), 2000)
        except Exception as exc:
            self.is_playing = False
            QMessageBox.critical(
                self, self._tr("err_audio_title"), self._tr("err_audio_body").format(err=exc)
            )

    def stop_playback(self):
        self.is_playing = False
        self.ui_timer.stop()
        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def _update_playhead(self):
        if not self.is_playing:
            self.stop_playback()
            return
        if self.data is None:
            return
        with self.audio_lock:
            buf_len = max(1, len(self.audio_buffer))
            frac = min(1.0, self.play_pos / float(buf_len))

        dims, n = self.data.shape
        s = self.start_spin.value()
        e = min(n, self.end_spin.value())
        curr_step = s + frac * (e - s)
        self.playhead.setValue(curr_step)

        idx = min(n - 1, max(0, int(curr_step)))
        if dims == 1:
            self.phase_dot.setData([self.data[0, idx]], [self.data[0, min(n - 1, idx + 1)]])
        else:
            plane_map = {0: (0, 1), 1: (0, 2), 2: (1, 2)}
            p_idx = self.plane_combo.currentIndex() if dims == 3 else 0
            i1, i2 = plane_map.get(p_idx, (0, 1))
            self.phase_dot.setData([self.data[i1, idx]], [self.data[i2, idx]])

    def export_wav(self):
        if self.audio_buffer is None or len(self.audio_buffer) < 2:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, self._tr("save_wav_title"), "kaotik_ses.wav", "WAV Audio (*.wav)"
        )
        if not path:
            return
        try:
            with self.audio_lock:
                pcm16 = np.int16(np.clip(self.audio_buffer, -1.0, 1.0) * 32767)
            wavfile.write(path, AUDIO_SR, pcm16)
            self.status.showMessage(self._tr("status_wav_saved").format(path=path), 5000)
        except Exception as exc:
            QMessageBox.critical(
                self, self._tr("err_file_title"), self._tr("err_file_body").format(err=exc)
            )

    def closeEvent(self, event):
        self.stop_playback()
        for worker in (self.solver_worker, self.synth_worker):
            if worker is not None and worker.isRunning():
                worker.wait(3000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = ChaosSonifierGUI()
    window.show()
    sys.exit(app.exec() if hasattr(app, "exec") else app.exec_())
