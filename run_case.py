"""Command line: python run_case.py <image | folder | zip> [--examiner NAME] [--notes TEXT]"""
import argparse, os, zipfile
from tracelens import legacy  # noqa: F401  (importing registers the modules)
from tracelens.case import to_json
from tracelens.pipeline import analyze_case
from tracelens.report import build_report

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def read_files(path):
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        return [(n, z.read(n)) for n in sorted(z.namelist()) if n.lower().endswith(EXT)]
    paths = [os.path.join(path, f) for f in sorted(os.listdir(path))] if os.path.isdir(path) else [path]
    return [(os.path.basename(p), open(p, "rb").read()) for p in paths if p.lower().endswith(EXT)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--examiner", default="Examiner")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    case = analyze_case(read_files(a.path), a.examiner, a.notes)
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/{case['case_id']}.json", "w").write(to_json(case))
    open(f"{a.out}/{case['case_id']}.pdf", "wb").write(build_report(case))
    print(f"Done: {len(case['exhibits'])} exhibit(s) -> {a.out}/{case['case_id']}.pdf")