"""Old rule-based modules wrapped as baselines. Trained models replace these one by one."""
import cv2, numpy as np
from .pipeline import module
from modules.color_segment import segment_color
from modules.face_detect import detect_faces


@module("stains_hsv")
def stains_hsv(bgr):
    """Baseline for M2. Counts only; its regions are not added to the evidence log."""
    off = np.array([255, 255, 255])  # empty slider range: only the built-in ranges, as evaluated in the M2 notebook
    _, mask, count, coverage = segment_color(bgr, off, off, True)
    return {"model": "HSV colour rules (baseline)", "count": count, "coverage_pct": round(coverage, 2)}


@module("persons")
def persons(bgr):
    _, n, details = detect_faces(bgr)
    return {"model": "YuNet / DNN / Haar", "count": n,
            "detections": [{"type": d["type"].lower(), "label": d["type"].lower(),
                            "box": list(map(int, d["bbox"])), "conf": d["confidence"]} for d in details]}