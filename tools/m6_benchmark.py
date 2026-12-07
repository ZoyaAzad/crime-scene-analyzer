# run from the repo root:  python -m tools.m6_benchmark [number_of_images]
import sys, json, time, random
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA = Path('data/m6'); IMG_DIR = DATA / 'WIDER_val' / 'images'
ANN = DATA / 'wider_face_split' / 'wider_face_val_bbx_gt.txt'
SIZES = (0, 20, 50)          # minimum face size in pixels (min of width and height) used for the scores
ATTR_MIN = 20                # attribute breakdown uses faces of at least this size
IOU_MIN = 0.5

# ---------- ground truth ----------
def load_gt(path):
    lines = [l.rstrip() for l in open(path, encoding='utf-8')]
    gt, i = {}, 0
    while i < len(lines):
        name = lines[i]; i += 1
        if not name.endswith('.jpg'): continue
        n = int(lines[i]); i += 1
        faces = []
        if n == 0: i += 1                                      # zero-face images still have one all-zero line
        else:
            for _ in range(n):
                x, y, w, h, blur, expr, illum, invalid, occ, pose = map(int, lines[i].split()); i += 1
                faces.append({'box': (x, y, x + w, y + h), 'size': min(w, h), 'blur': blur, 'occ': occ, 'pose': pose, 'ignore': bool(invalid)})
        gt[name] = faces
    return gt

# ---------- detectors (thresholds are the ones the app uses; fixed in advance) ----------
class Detectors:
    def __init__(self):
        self.haar = cv2.CascadeClassifier('assets/haarcascade_frontalface_default.xml')
        self.dnn = cv2.dnn.readNetFromTensorflow('assets/opencv_face_detector_uint8.pb', 'assets/opencv_face_detector.pbtxt')
        self.yunet = cv2.FaceDetectorYN.create('assets/face_detection_yunet_2023mar.onnx', '', (320, 320),
                                               score_threshold=0.45, nms_threshold=0.3, top_k=5000)   # top_k raised: WIDER has crowds
        assert not self.haar.empty()
    def run_haar(self, img):
        g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        b = self.haar.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(20, 20))
        return [(x, y, x + w, y + h, 1.0) for (x, y, w, h) in b]
    def run_dnn(self, img):
        h, w = img.shape[:2]
        self.dnn.setInput(cv2.dnn.blobFromImage(cv2.resize(img, (300, 300)), 1.0, (300, 300), [104, 117, 123], swapRB=False))
        d = self.dnn.forward(); out = []
        for i in range(d.shape[2]):
            c = float(d[0, 0, i, 2])
            if c < 0.40: continue
            out.append((int(d[0, 0, i, 3] * w), int(d[0, 0, i, 4] * h), int(d[0, 0, i, 5] * w), int(d[0, 0, i, 6] * h), c))
        return out
    def run_yunet(self, img):
        h, w = img.shape[:2]; self.yunet.setInputSize((w, h))
        _, f = self.yunet.detect(img)
        return [] if f is None else [(int(r[0]), int(r[1]), int(r[0] + r[2]), int(r[1] + r[3]), float(r[14])) for r in f]

# ---------- matching ----------
def iou_many(b, boxes):
    x1 = np.maximum(b[0], boxes[:, 0]); y1 = np.maximum(b[1], boxes[:, 1])
    x2 = np.minimum(b[2], boxes[:, 2]); y2 = np.minimum(b[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[2] - b[0]) * (b[3] - b[1]); ar = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + ar - inter, 1e-9)

def match(dets, gt_faces):
    """Returns (det_rows, gt_rows). det kind: tp / fp / ignored. A detection on an invalid face is ignored."""
    gboxes = np.array([f['box'] for f in gt_faces], dtype=float).reshape(-1, 4)
    used = np.zeros(len(gt_faces), bool); det_rows = []
    for d in sorted(dets, key=lambda t: -t[4]):
        if len(gboxes) == 0: det_rows.append(('fp', -1)); continue
        ious = iou_many(np.array(d[:4], dtype=float), gboxes); j = int(ious.argmax())
        if ious[j] < IOU_MIN: det_rows.append(('fp', -1))
        elif gt_faces[j]['ignore']: det_rows.append(('ignored', -1))
        elif used[j]: det_rows.append(('fp', -1))                  # second detection of the same face
        else: used[j] = True; det_rows.append(('tp', gt_faces[j]['size']))
    gt_rows = [{'size': f['size'], 'occ': f['occ'], 'pose': f['pose'], 'blur': f['blur'], 'found': bool(used[k])}
               for k, f in enumerate(gt_faces) if not f['ignore']]
    return det_rows, gt_rows

def scores(det_rows, gt_rows, min_size):
    tp = sum(1 for k, s in det_rows if k == 'tp' and s >= min_size)
    fp = sum(1 for k, s in det_rows if k == 'fp')
    gts = [g for g in gt_rows if g['size'] >= min_size]
    found = sum(g['found'] for g in gts)
    prec = tp / (tp + fp) if tp + fp else float('nan'); rec = found / len(gts) if gts else float('nan')
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else float('nan')
    return {'tp': tp, 'fp': fp, 'faces': len(gts), 'precision': round(prec, 4), 'recall': round(rec, 4), 'f1': round(f1, 4)}

def main(n_images=None):
    gt = load_gt(ANN); names = sorted(gt)
    if n_images: names = random.Random(42).sample(names, min(n_images, len(names)))
    print(len(names), 'images,', sum(len(gt[n]) for n in names), 'annotated faces'); D = Detectors()
    runners = {'Haar': D.run_haar, 'OpenCV DNN': D.run_dnn, 'YuNet': D.run_yunet}
    det_all = {k: [] for k in runners}; gt_all = {k: [] for k in runners}; secs = {k: 0.0 for k in runners}
    for i, n in enumerate(names, 1):
        img = cv2.imread(str(IMG_DIR / n))
        if img is None: print('cannot read', n); continue
        for k, fn in runners.items():
            t0 = time.time(); dets = fn(img); secs[k] += time.time() - t0
            dr, gr = match(dets, gt[n]); det_all[k] += dr; gt_all[k] += gr
        if i % 200 == 0: print(f'{i}/{len(names)} images done')
    results = {}
    for k in runners:
        results[k] = {f'min_size_{s}px': scores(det_all[k], gt_all[k], s) for s in SIZES}
        results[k]['ms_per_image_cpu'] = round(1000 * secs[k] / len(names), 1)
        g = [x for x in gt_all[k] if x['size'] >= ATTR_MIN]
        rec = lambda sel: round(sum(x['found'] for x in sel) / len(sel), 4) if sel else None
        results[k]['recall_by_occlusion'] = {name: rec([x for x in g if x['occ'] == v]) for v, name in enumerate(['none', 'partial', 'heavy'])}
        results[k]['recall_by_pose'] = {name: rec([x for x in g if x['pose'] == v]) for v, name in enumerate(['typical', 'atypical'])}
    for k, r in results.items():
        print(f"\n{k}  ({r['ms_per_image_cpu']} ms/image on CPU)")
        for s in SIZES: print(f"  faces >= {s:>2}px:", r[f'min_size_{s}px'])
        print('  recall by occlusion:', r['recall_by_occlusion'], '| by pose:', r['recall_by_pose'], f'(faces >= {ATTR_MIN}px)')
    Path('metrics').mkdir(exist_ok=True)
    json.dump({'module': 'M6', 'data': f'WIDER FACE validation, {len(names)} images', 'iou_threshold': IOU_MIN, 'results': results,
               'detector_settings': 'same thresholds as the app: YuNet 0.45/0.3, DNN 0.40 (300x300, no rotation), Haar frontal 1.1/5/min 20px',
               'limitations': ['Precision and recall at fixed thresholds, not AP curves; faces under the stated size are ignored in the scores.',
                               'WIDER FACE is mostly photos of crowds and events, not crime scenes; the staged scene photos in the plan were replaced by WIDER FACE occlusion and pose attributes.',
                               'DNN is run without the rotated pass the app uses; Haar is the frontal cascade only.',
                               'CPU timings depend on this machine.']},
              open('metrics/m6_metrics.json', 'w'), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4)); w = 0.25
    for j, k in enumerate(runners):
        ax[0].bar(np.arange(3) + j * w, [results[k][f'min_size_{s}px']['recall'] for s in SIZES], w, label=k)
        ax[1].bar(np.arange(3) + j * w, [results[k]['recall_by_occlusion'][o] or 0 for o in ('none', 'partial', 'heavy')], w, label=k)
    ax[0].set_xticks(np.arange(3) + w); ax[0].set_xticklabels([f'>= {s} px' for s in SIZES]); ax[0].set_title('Recall by minimum face size')
    ax[1].set_xticks(np.arange(3) + w); ax[1].set_xticklabels(['no occlusion', 'partial', 'heavy']); ax[1].set_title(f'Recall by occlusion (faces >= {ATTR_MIN} px)')
    for a in ax: a.set_ylim(0, 1); a.legend()
    plt.tight_layout(); plt.savefig('metrics/m6_recall.png', dpi=110); print('\nsaved metrics/m6_metrics.json and metrics/m6_recall.png')

if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
