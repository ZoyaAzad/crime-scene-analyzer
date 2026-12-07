"""Command line: python run_case.py <image | folder | zip> [--examiner NAME] [--notes TEXT]"""
import argparse, os, zipfile
from tracelens import legacy, models  # noqa: F401  (importing registers the modules)
from tracelens.case import to_json
from tracelens.pipeline import analyze_case, is_image
from tracelens.narrative import add_narratives
from tracelens.report import build_report

def read_files(path):
    """Every file that is an image by content, whatever its extension (some downloads have none)."""
    if zipfile.is_zipfile(path):
        z = zipfile.ZipFile(path)
        items = [(n, z.read(n)) for n in sorted(z.namelist()) if not n.endswith("/")]
    else:
        paths = [os.path.join(path, f) for f in sorted(os.listdir(path))] if os.path.isdir(path) else [path]
        items = [(os.path.basename(p), open(p, "rb").read()) for p in paths if os.path.isfile(p)]
    skipped = [n for n, b in items if not is_image(b)]
    if skipped:
        print("Skipped (not an image):", ", ".join(skipped))
    return [(n, b) for n, b in items if n not in skipped]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--examiner", default="Examiner")
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", default="out")
    ap.add_argument("--nlp", action="store_true", help="write narrative sentences with M7 (slow on CPU)")
    a = ap.parse_args()
    case = analyze_case(read_files(a.path), a.examiner, a.notes)
    if a.nlp:
        add_narratives(case)
        print(f"M7 narrative: {case['narrative_seconds']} s")
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/{case['case_id']}.json", "w").write(to_json(case))
    open(f"{a.out}/{case['case_id']}.pdf", "wb").write(build_report(case))
    print(f"Done: {len(case['exhibits'])} exhibit(s) -> {a.out}/{case['case_id']}.pdf")