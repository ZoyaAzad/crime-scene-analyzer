"""Runs every registered module on every exhibit. A module is a function: BGR image -> dict.
A module may return "detections": [{"type", "label", "box": [x, y, w, h], "conf"}]."""
import time
import cv2, numpy as np
from .case import add_exhibit, log, new_case
from modules.enhancement import histogram_equalization, adjust_contrast_brightness, sharpen_image
from modules.noise_reduction import gaussian_blur, median_filter

MODULES = {}
CHECKS = []   # run after all modules on the exhibit record, e.g. cross-checks between two modules
ENHANCE = {"equalize": histogram_equalization, "contrast": adjust_contrast_brightness,
           "sharpen": sharpen_image, "denoise": lambda img, ksize=3: median_filter(img, ksize),
           "gaussian": lambda img, ksize=5: gaussian_blur(img, ksize)}


def check(fn):
    CHECKS.append(fn)
    return fn


def module(name):
    def register(fn):
        MODULES[name] = fn
        return fn
    return register


def decode(data):
    """Image bytes -> BGR array. OpenCV first; PIL for formats OpenCV cannot read (e.g. AVIF)."""
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        import io
        from PIL import Image
        bgr = cv2.cvtColor(np.asarray(Image.open(io.BytesIO(data)).convert("RGB")), cv2.COLOR_RGB2BGR)
    return bgr


def is_image(data):
    import io
    from PIL import Image
    try:
        Image.open(io.BytesIO(data)).verify()
        return True
    except Exception:
        return False


def register():
    """The module files register themselves when imported. When this file is re-imported (Streamlit does that after
    a code change while the app runs) the registry starts empty again, so the module files are imported again too."""
    import importlib, sys
    if MODULES:
        return
    for name in ("tracelens.legacy", "tracelens.models"):
        if name in sys.modules:
            importlib.reload(sys.modules[name])
        else:
            importlib.import_module(name)


def analyze(case, name, data, enhance=(), only=None, cache=None):
    """enhance = [("contrast", {"alpha": 1.3, "beta": 10}), ...]. Models always run on the original.
    only: module names to run (default all). cache: dict kept by the caller, so a model runs once per image."""
    register()
    ex = add_exhibit(case, name, data)
    bgr = decode(data)
    for key, fn in MODULES.items():
        if only is not None and key not in only:
            continue
        t0, hit = time.perf_counter(), cache is not None and (ex["sha256"], key) in cache
        try:
            if hit:
                out, dets, secs = cache[(ex["sha256"], key)]
            else:
                out = fn(bgr)
                dets, secs = out.pop("detections", []), round(time.perf_counter() - t0, 2)
                if cache is not None:
                    cache[(ex["sha256"], key)] = (out, dets, secs)
            ex["detections"] += [dict(d, source=key) for d in dets]
            ex["modules"][key] = dict(out)   # a copy: checks may edit it, the cached result must stay as computed
            log(ex, f"module {key}", ok=True, seconds=secs, **({"reused": True} if hit else {}))
        except Exception as e:  # one failing module must not stop the whole report
            ex["modules"][key] = {"error": str(e)}
            log(ex, f"module {key}", ok=False, error=str(e), seconds=round(time.perf_counter() - t0, 2))
    ex["_bgr"] = bgr
    for fn in CHECKS:
        try:
            fn(ex)
        except Exception as e:
            log(ex, f"check {fn.__name__}", ok=False, error=str(e))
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