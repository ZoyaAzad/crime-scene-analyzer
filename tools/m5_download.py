from pathlib import Path
from huggingface_hub import snapshot_download

d = snapshot_download('pat2echo/fall-detection-posture-classification', repo_type='dataset',
                      allow_patterns=['train/pose/*', 'LICENSE', 'column_descriptions.md', 'file_descriptions.md'],
                      local_dir='data/m5/pat2echo')
imgs = sorted(p for p in (Path(d) / 'train' / 'pose').iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png'))
print(len(imgs), 'images')
print([p.name for p in imgs])