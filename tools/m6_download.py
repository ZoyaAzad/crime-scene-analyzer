# run from the repo root:  python -m tools.m6_download
import zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

DATA = Path('data/m6'); DATA.mkdir(parents=True, exist_ok=True)
for fname in ['data/WIDER_val.zip', 'data/wider_face_split.zip']:
    p = hf_hub_download('CUHK-CSE/wider_face', fname, repo_type='dataset')
    print('downloaded', p)
    zipfile.ZipFile(p).extractall(DATA)
print('validation images found:', len(list((DATA / 'WIDER_val' / 'images').rglob('*.jpg'))), '(expected 3226)')
print('annotation file exists:', (DATA / 'wider_face_split' / 'wider_face_val_bbx_gt.txt').exists())
