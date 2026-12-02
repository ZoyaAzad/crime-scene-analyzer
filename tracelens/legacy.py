"""Old rule-based modules wrapped as baselines. Trained models replace these one by one."""
import cv2, numpy as np
from .pipeline import module
from modules.color_segment import segment_color
from modules.face_detect import detect_faces


@module("stains")
def stains(bgr):
    _, mask, count, coverage = segment_color(bgr, np.array([0, 100, 50]), np.array([10, 255, 255]))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [list(map(int, cv2.boundingRect(c))) for c in cnts]
    return {"model": "HSV colour rules", "count": count, "coverage_pct": round(coverage, 2),
            "detections": [{"type": "stain", "label": "stain-like region", "box": b, "conf": None} for b in boxes]}


@module("persons")
def persons(bgr):
    _, n, details = detect_faces(bgr)
    return {"model": "YuNet / DNN / Haar", "count": n,
            "detections": [{"type": d["type"].lower(), "label": d["type"].lower(),
                            "box": list(map(int, d["bbox"])), "conf": d["confidence"]} for d in details]}