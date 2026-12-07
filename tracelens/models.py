"""Trained and pretrained deep learning modules (M2 to M5). Importing this file registers them.
Each model is loaded once, on first use, and kept in memory. Settings match the training notebooks."""
import os
from functools import lru_cache
from pathlib import Path
import cv2, numpy as np
from .pipeline import check, module
from .case import log

WEIGHTS = Path(__file__).resolve().parent.parent / "models"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")   # Windows without developer mode; caching still works


def _box(x1, y1, x2, y2):
    return [int(x1), int(y1), int(x2 - x1), int(y2 - y1)]


# ---------- M2: blood and stain segmentation (YOLO26s-seg, notebooks/M2_blood_segmentation.ipynb) ----------
M2_CONF, M2_IMGSZ, M2_MIN_AREA = 0.25, 640, 30   # confidence threshold was chosen on the validation split


@lru_cache(None)
def _blood():
    from ultralytics import YOLO
    return YOLO(str(WEIGHTS / "blood_seg_best.pt"))


def stain_stats(mask, min_area=M2_MIN_AREA):
    n, _, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    a = st[1:, cv2.CC_STAT_AREA]
    a = a[a >= min_area]
    return {"count": int(len(a)), "total_area_px": int(a.sum()),
            "coverage_pct": round(float(100 * a.sum() / mask.size), 2), "largest_px": int(a.max()) if len(a) else 0,
            "size_distribution": {"small (<100 px)": int((a < 100).sum()),
                                  "medium (100-999 px)": int(((a >= 100) & (a < 1000)).sum()),
                                  "large (1000+ px)": int((a >= 1000).sum())}}


M2_MIN_SAT = 30   # fixed from the colour of the regions on our 19 staged test photos; not tuned on the M2 test set


@module("stains")
def stains(bgr):
    h, w = bgr.shape[:2]
    r = _blood().predict(bgr, imgsz=M2_IMGSZ, conf=M2_CONF, retina_masks=True, verbose=False)[0]
    mask = np.zeros((h, w), np.uint8)
    dets, rejected = [], []
    if r.masks is not None:
        # Colour check: the model also judges shape and texture, so it can mark colourless things (cracked glass,
        # shadows) as stains. A region whose pixels are almost colourless (grey, black or white) is rejected.
        sat = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 1]
        for m, b, c in zip(r.masks.data.cpu().numpy(), r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            m = (m if m.shape == (h, w) else cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)) > 0
            s_med = int(np.median(sat[m])) if m.any() else 0
            d = {"type": "stain", "label": "stain region (blood-like)", "box": _box(*b), "conf": round(float(c), 3)}
            if s_med < M2_MIN_SAT:
                rejected.append(dict(d, median_saturation=s_med))
            else:
                mask |= m.astype(np.uint8)
                dets.append(d)
    return {"model": "YOLO26s-seg, fine-tuned (M2)", "conf_threshold": M2_CONF, **stain_stats(mask),
            "model_regions": len(dets) + len(rejected), "rejected": rejected,
            "colour_check": f"regions with median saturation below {M2_MIN_SAT} of 255 (no colour) rejected",
            "detections": dets, "_mask": mask}


# ---------- M3: crime event classification (DINOv3 frozen + logistic head, notebooks/M3c_final_head_v2.ipynb) ----------
@lru_cache(None)
def _event():
    import joblib, timm, torch
    pack = joblib.load(WEIGHTS / "event_classifier_frozen.joblib")
    bb = timm.create_model(pack["backbone"], pretrained=True, num_classes=0).eval()   # backbone downloads on first use
    mean = torch.tensor(pack.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1)
    std = torch.tensor(pack.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1)
    return pack, bb, mean, std


@module("event")
def event(bgr):
    import torch
    pack, bb, mean, std = _event()
    size = pack.get("input_size", 224)
    rgb = cv2.cvtColor(cv2.resize(bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)  # frames were squashed to 224x224
    x = (torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255 - mean) / std
    with torch.no_grad():
        p = pack["head"].predict_proba(bb(x).numpy())[0]
    order = np.argsort(-p)
    classes = pack["classes"]
    return {"model": "DINOv3 ViT-S/16 frozen + logistic head (M3)", "label": classes[order[0]],
            "conf": round(float(p[order[0]]), 3), "probs": {classes[i]: round(float(p[i]), 3) for i in order},
            "note": "trained on single frames from UCF-Crime surveillance video; a category, never a verdict"}


# ---------- M4: tampering detection and localisation (ConvNeXt-T + FPN decoder, notebooks/M4_tampering_detection_v3.ipynb) ----------
M4_TILE = 1024   # large photos are scored in tiles at native resolution; resizing would destroy the traces
M4_MAX_MP = 13   # about 3 s per megapixel on a laptop CPU; a 12 MP phone photo still runs, larger ones are skipped


@lru_cache(None)
def _tamper():
    import torch, torch.nn as nn, torch.nn.functional as F, timm

    class SegNet(nn.Module):   # same layers as the notebook, so the saved weights load
        def __init__(s, arch="convnext_tiny", ch=96):
            super().__init__()
            s.enc = timm.create_model(arch, pretrained=False, features_only=True)
            s.lat = nn.ModuleList([nn.Conv2d(c, ch, 1) for c in s.enc.feature_info.channels()])
            s.head = nn.Sequential(nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(), nn.Conv2d(ch, 1, 1))

        def forward(s, x):
            fs = s.enc(x)
            y = s.lat[-1](fs[-1])
            for i in range(len(fs) - 2, -1, -1):
                y = F.interpolate(y, size=fs[i].shape[-2:], mode="bilinear", align_corners=False) + s.lat[i](fs[i])
            return F.interpolate(s.head(y), size=x.shape[-2:], mode="bilinear", align_corners=False)

    net = SegNet()
    net.load_state_dict(torch.load(WEIGHTS / "tamper_seg.pt", map_location="cpu"))
    return net.eval()


def tamper_heatmap(bgr):
    """Per-pixel probability that the pixel was pasted or copied, same size as the image."""
    import torch
    net = _tamper()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb = (rgb - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    h, w = rgb.shape[:2]
    heat = np.zeros((h, w), np.float32)
    ys = np.linspace(0, h, -(-h // M4_TILE) + 1).astype(int)   # equal tiles, so no thin leftover strip
    xs = np.linspace(0, w, -(-w // M4_TILE) + 1).astype(int)
    with torch.no_grad():
        for y0, y1 in zip(ys, ys[1:]):
            for x0, x1 in zip(xs, xs[1:]):
                t = torch.from_numpy(np.ascontiguousarray(rgb[y0:y1, x0:x1].transpose(2, 0, 1)))[None].float()
                heat[y0:y1, x0:x1] = torch.sigmoid(net(t))[0, 0].numpy()
    return heat


@lru_cache(None)
def m4_threshold():
    """Decision threshold chosen on the validation sample in the notebook (raw images, as the app scores them).
    None if the metrics file still has the old value rounded to 0.0."""
    import json
    try:
        m = json.loads((WEIGHTS.parent / "metrics" / "m4_metrics.json").read_text(encoding="utf-8"))
        return m["results"]["seg_raw"]["threshold"] or None
    except Exception:
        return None


@module("integrity")
def integrity(bgr):
    mp = bgr.shape[0] * bgr.shape[1] / 1e6
    if mp > M4_MAX_MP:
        return {"model": "ConvNeXt-T + FPN decoder (M4)", "score": None,
                "skipped": f"{mp:.1f} MP is above the {M4_MAX_MP} MP limit for CPU analysis at native resolution"}
    heat = tamper_heatmap(bgr)
    flat = heat.ravel()
    k = max(1, int(0.005 * flat.size))
    score = float(np.partition(flat, -k)[-k:].mean())   # mean of the 0.5% most suspicious pixels, as in the notebook
    t = m4_threshold()
    # scores are tiny for most images (often below 0.0001), so they are kept to 3 significant digits, not rounded away
    return {"model": "ConvNeXt-T + FPN decoder (M4)", "score": float(f"{score:.3g}"), "threshold": t,
            "above_threshold": None if t is None else bool(score >= t),
            "suspicious_area_pct": round(float(100 * (heat >= 0.5).mean()), 2), "_heatmap": heat}


# ---------- M5: posture from pretrained YOLO26-pose keypoints (modules/pose.py) ----------
@module("pose")
def pose(bgr):
    from modules.pose import estimate_posture, MODEL_NAME
    r = estimate_posture(bgr)
    out = {"model": f"{MODEL_NAME}, pretrained (M5)", "label": r["posture"],
           "conf": None if r["confidence"] is None else round(float(r["confidence"]), 3), "reason": r["reason"]}
    res = r["result"]
    if res is not None and res.keypoints is not None:   # every person, for the face cross-check below
        out["_keypoints"] = list(zip(res.keypoints.xy.cpu().numpy(), res.keypoints.conf.cpu().numpy()))
    out["count"], out["postures"] = 0, {}
    if res is not None and len(res.boxes):
        # every person M5 finds, with a posture each; out["label"] stays the posture of the largest person.
        # A person whose face is turned away or covered is still found here, from the body.
        from modules.pose import classify_pose
        b, kp = res.boxes, res.keypoints
        largest = int((b.xywh[:, 2] * b.xywh[:, 3]).argmax())
        dets = []
        for i in range(len(b)):
            lab = classify_pose(kp.xy[i].cpu().numpy(), kp.conf[i].cpu().numpy())[0] if kp is not None else "unknown"
            out["postures"][lab] = out["postures"].get(lab, 0) + 1
            dets.append({"type": "person", "label": f"person, posture {lab}" + (" (largest)" if i == largest else ""),
                         "box": _box(*b.xyxy[i].cpu().numpy()), "conf": round(float(b.conf[i]), 3)})
        out["count"], out["detections"] = len(dets), dets
    return out


# ---------- cross-check: a face box must contain a pose keypoint of the head ----------
FACE_KP, KP_MIN, FACE_SURE = (0, 1, 2, 3, 4), 0.3, 0.8   # nose, eyes, ears; face kept anyway at 80%+ confidence


@check
def confirm_faces(ex):
    """The face detector is sensitive on purpose (lying, side-on faces) and so fires on hands and clutter.
    A face is kept if a head keypoint from M5 lies inside its box, or if the detector itself is very confident."""
    pose, persons = ex["modules"].get("pose", {}), ex["modules"].get("persons", {})
    if "_keypoints" not in pose or "count" not in persons:
        return
    heads = [xy[i] for xy, c in pose["_keypoints"] for i in FACE_KP if c[i] >= KP_MIN]
    kept, rejected = [], []
    for d in ex["detections"]:
        if d["source"] != "persons":
            kept.append(d)
            continue
        x, y, w, h = d["box"]
        if any(x <= px <= x + w and y <= py <= y + h for px, py in heads):
            kept.append(dict(d, check="head keypoint inside box (M5)"))
        elif (d["conf"] or 0) >= FACE_SURE:
            kept.append(dict(d, check="not confirmed by M5; detector confidence 80% or more"))
        else:
            rejected.append({"box": d["box"], "conf": d["conf"]})
    ex["detections"] = kept
    persons["detector_count"], persons["count"] = persons["count"], persons["count"] - len(rejected)
    persons["rejected"] = rejected
    log(ex, "check faces against pose keypoints", rejected=len(rejected), kept=persons["count"])
