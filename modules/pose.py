"""M5: posture from pretrained YOLO26-pose keypoints (no training)."""
import numpy as np

MODEL_NAME = 'yolo26m-pose.pt'      # lighter and faster: yolo26s-pose.pt or yolo26n-pose.pt
KP = dict(l_sh=5, r_sh=6, l_hip=11, r_hip=12, l_knee=13, r_knee=14)    # COCO keypoint indices
CONF_MIN, LYING_DEG, SIT_RATIO = 0.3, 60, 0.5                          # fixed in advance, not tuned on test images
_model = None

def _load():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(MODEL_NAME)           # downloads on first use
    return _model

def classify_pose(kxy, kc):
    """kxy: (17,2) pixel coordinates, kc: (17,) confidences. Returns (label, confidence, reason)."""
    pt = lambda i: kxy[i] if kc[i] >= CONF_MIN else None
    def mid(a, b):
        pa, pb = pt(a), pt(b)
        if pa is not None and pb is not None: return (pa + pb) / 2
        return pa if pa is not None else pb
    sh, hip = mid(KP['l_sh'], KP['r_sh']), mid(KP['l_hip'], KP['r_hip'])
    if sh is None or hip is None: return 'unknown', 0.0, 'shoulders or hips not visible'
    v = sh - hip; torso = float(np.hypot(*v))
    if torso < 1e-3: return 'unknown', 0.0, 'torso too short'
    angle = float(np.degrees(np.arctan2(abs(v[0]), abs(v[1]))))        # 0 = vertical torso, 90 = horizontal
    conf = float(np.mean([kc[i] for i in (5, 6, 11, 12) if kc[i] >= CONF_MIN]))
    if angle >= LYING_DEG: return 'lying', conf, f'torso {angle:.0f} deg from vertical'
    knee = mid(KP['l_knee'], KP['r_knee'])
    if knee is None: return 'unknown', conf, 'upright torso, knees not visible (standing vs seated undecidable)'
    ratio = abs(float(knee[1] - hip[1])) / torso                         # vertical thigh extent relative to torso length
    if ratio >= SIT_RATIO: return 'standing', conf, f'torso {angle:.0f} deg, thigh ratio {ratio:.2f}'
    return 'seated', conf, f'torso {angle:.0f} deg, thigh ratio {ratio:.2f}'

def estimate_posture(img_bgr):
    """Posture of the largest person in the image. 'result' is the ultralytics result (for drawing)."""
    r = _load()(img_bgr, verbose=False)[0]
    if r.keypoints is None or len(r.boxes) == 0:
        return {'posture': 'no_person', 'confidence': None, 'reason': 'no person detected', 'result': None}
    areas = (r.boxes.xywh[:, 2] * r.boxes.xywh[:, 3]).cpu().numpy(); i = int(areas.argmax())
    kxy = r.keypoints.xy[i].cpu().numpy()
    kc = r.keypoints.conf[i].cpu().numpy() if r.keypoints.conf is not None else np.ones(17)
    lab, conf, why = classify_pose(kxy, kc)
    return {'posture': lab, 'confidence': conf, 'reason': why, 'result': r}

def pose_module(bgr):
    """For the pipeline (BGR image -> dict). The teammate registers it with @module("pose") in tracelens."""
    r = estimate_posture(bgr)
    return {'label': r['posture'], 'conf': r['confidence'], 'model': MODEL_NAME, 'reason': r['reason']}
