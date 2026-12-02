"""Runs every registered module on every exhibit. A module is a function: BGR image -> dict.
A module may return "detections": [{"type", "label", "box": [x, y, w, h], "conf"}]."""
import cv2, numpy as np
from .case import add_exhibit, log, new_case
from modules.enhancement import histogram_equalization, adjust_contrast_brightness, sharpen_image
from modules.noise_reduction import median_filter

MODULES = {}
ENHANCE = {"equalize": histogram_equalization, "contrast": adjust_contrast_brightness,
           "sharpen": sharpen_image, "denoise": median_filter}


def module(name):
    def register(fn):
        MODULES[name] = fn
        return fn
    return register


def analyze(case, name, data, enhance=()):
    """enhance = [("contrast", {"alpha": 1.3, "beta": 10}), ...]. Models always run on the original."""
    ex = add_exhibit(case, name, data)
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    for key, fn in MODULES.items():
        try:
            out = fn(bgr)
            ex["detections"] += [dict(d, source=key) for d in out.pop("detections", [])]
            ex["modules"][key] = out
            log(ex, f"module {key}", ok=True)
        except Exception as e:  # one failing module must not stop the whole report
            ex["modules"][key] = {"error": str(e)}
            log(ex, f"module {key}", ok=False, error=str(e))
    if enhance:
        view = bgr.copy()
        for step, params in enhance:
            view = ENHANCE[step](view, **params)
            log(ex, f"enhance {step}", **params)
        ex["_enhanced"] = view  # labelled as an enhanced copy in the report
    ex["_bgr"] = bgr
    return ex


def analyze_case(files, examiner="Examiner", notes="", enhance=()):
    """files = [(name, bytes), ...]. One image or a whole folder uses the same code."""
    case = new_case(examiner, notes)
    for name, data in files:
        analyze(case, name, data, enhance)
    return case