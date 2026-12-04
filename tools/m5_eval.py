# run from the project root:  python -m tools.m5_eval
import json
from pathlib import Path
import cv2, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from modules.face_detect import detect_faces            # old method
from modules.body_pose import analyze_body_pose         # old method
from modules.pose import estimate_posture, MODEL_NAME, LYING_DEG, SIT_RATIO, CONF_MIN

POSE_DIR = Path('data/m5/pat2echo/train/pose'); Path('metrics').mkdir(exist_ok=True)
OLD_MAP = {'UPRIGHT / STANDING': 'standing', 'SEATED / SLUMPED': 'seated', 'SUPINE / PRONE (LYING DOWN)': 'lying'}
EXCLUDE = ('standing-up', 'sit-about-to-stand', 'sit-standing-up', 'lie-sit', 'lying-sit')   # transitions and mixed poses, decided by name before testing

def truth_from_name(stem):
    s = stem.lower()
    if s.startswith(EXCLUDE): return None
    if s.startswith('stand'): return 'standing'
    if s.startswith('sit'): return 'seated'
    if s.startswith(('lie', 'lay', 'lying')): return 'lying'
    return None                                          # bend, squat, climb, fall and other poses are not scored

def old_rule(img):
    _, n, faces = detect_faces(img)
    _, res = analyze_body_pose(img, faces)
    return 'no_face' if res is None else OLD_MAP.get(res['posture'], 'unknown')

rows, annotated, skipped = [], {}, []
for p in sorted(POSE_DIR.iterdir()):
    if p.suffix.lower() not in ('.jpg', '.jpeg', '.png'): continue
    truth = truth_from_name(p.stem)
    if truth is None: skipped.append(p.name); continue
    img = cv2.imread(str(p))
    new = estimate_posture(img)
    rows.append({'file': p.name, 'truth': truth, 'old': old_rule(img), 'new': new['posture'], 'new_reason': new['reason']})
    if new['result'] is not None: annotated[p.name] = new['result'].plot()
print(len(skipped), 'images not scored:', skipped)
df = pd.DataFrame(rows)
df['old_ok'], df['new_ok'], df['agree'] = df.old == df.truth, df.new == df.truth, df.old == df.new
df.to_csv('metrics/m5_results.csv', index=False)

print(f"\n{len(df)} images | old rule correct: {df.old_ok.mean():.2f} | keypoint method correct: {df.new_ok.mean():.2f} | the two agree: {df.agree.mean():.2f}")
print('old rule gave no answer (no face):', int((df.old == 'no_face').sum()),
      '| keypoints undecided or no person:', int(df.new.isin(['unknown', 'no_person']).sum()))
print(pd.crosstab(df.truth, df.old, rownames=['truth'], colnames=['old rule']))
print(pd.crosstab(df.truth, df.new, rownames=['truth'], colnames=['keypoints']))

bad = df[~df.new_ok]          # every image the keypoint method got wrong
if len(bad):
    cols = 4; rws = int(np.ceil(len(bad) / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(4 * cols, 4 * rws)); axs = np.atleast_1d(axs).ravel()
    for ax in axs: ax.axis('off')
    for ax, (_, b) in zip(axs, bad.iterrows()):
        if b.file in annotated: ax.imshow(cv2.cvtColor(annotated[b.file], cv2.COLOR_BGR2RGB))
        ax.set_title(f'{b.file}\ntruth {b.truth}\nold {b.old} | new {b.new}', fontsize=8)
    plt.tight_layout(); plt.savefig('metrics/m5_keypoint_errors.png', dpi=110)
print(bad[['file', 'truth', 'old', 'new', 'new_reason']].to_string(index=False))

json.dump({'module': 'M5', 'model': MODEL_NAME + ' (pretrained, no training)', 'data': 'pat2echo posture dataset, static images (CC BY 4.0), one subject',
           'images_scored': int(len(df)), 'images_not_scored': len(skipped),
           'old_rule_accuracy': round(float(df.old_ok.mean()), 4), 'keypoint_accuracy': round(float(df.new_ok.mean()), 4),
           'agreement': round(float(df.agree.mean()), 4), 'old_no_face': int((df.old == 'no_face').sum()),
           'keypoints_undecided': int(df.new.isin(['unknown', 'no_person']).sum()),
           'thresholds': {'lying_deg': LYING_DEG, 'sit_ratio': SIT_RATIO, 'conf_min': CONF_MIN, 'note': 'fixed before testing'},
           'exclusions': 'bend, squat, climb, fall, getting-up and other non stand/sit/lie poses not scored; 7 transitional or mixed poses excluded by name before testing',
           'limitations': ['One subject in every image, so results are indicative only.',
                           'COCO keypoint models are trained mostly on upright people; lying poses are a known weakness.',
                           'Standing vs seated needs visible knees; the method says unknown otherwise.']},
          open('metrics/m5_metrics.json', 'w'), indent=2)
print('saved metrics/m5_metrics.json, metrics/m5_keypoint_errors.png and metrics/m5_results.csv')
