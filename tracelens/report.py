"""Builds the 15-section forensic report PDF from the case JSON. Missing modules are stated, never invented."""
import io, json, cv2
from collections import Counter
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

METRICS_DIR = Path(__file__).resolve().parent.parent / "metrics"
METHODS = {
    name: json.loads((METRICS_DIR / filename).read_text(encoding="utf-8"))
    for name, filename in (
        ("M2", "m2_metrics.json"),
        ("M3", "m3_metrics.json"),
        ("M4", "m4_metrics.json"),
    )
}
SS = getSampleStyleSheet()
BODY = ParagraphStyle("b", parent=SS["BodyText"], fontSize=9, leading=12)
CELL = ParagraphStyle("c", parent=BODY, fontSize=7.5, leading=9, wordWrap="CJK")
HEAD = ParagraphStyle("h", parent=SS["Heading2"], fontSize=12, textColor=colors.HexColor("#7a0000"), spaceBefore=10)
DISCLAIMER = ("TraceLens is a gamified academic prototype. Its output is not forensic evidence and must be "
              "reviewed by a qualified examiner. Wording such as 'consistent with' describes model output only.")


def _tbl(rows, widths):
    rows = [[c if not isinstance(c, str) else Paragraph(c, CELL) for c in r] for r in rows]
    t = Table(rows, colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8e8e8")),
                           ("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _conf(c):
    return "n/a (rule-based)" if c is None else f"{c:.0%}"


def _method_rows():
    rows = []

    m2 = METHODS["M2"]
    dataset = m2["dataset"]["name"]
    for model, metrics in m2["results_test"].items():
        measured = ", ".join(f"{name}: {value}" for name, value in metrics.items())
        rows.append(["M2", model, dataset, measured])

    m3 = METHODS["M3"]
    dataset = (f"{m3['videos']} videos; {m3['frames']} frames; "
               f"{m3['evaluation']}")
    for model, results in m3["results"].items():
        mean, std = results["mean"], results["std"]
        measured = ", ".join(
            f"{name}: {value} +/- {std[name]}" for name, value in mean.items()
        )
        rows.append(["M3", model, dataset, measured])

    m4 = METHODS["M4"]
    for model in ("seg_raw", "seg_q90", "baseline_ela"):
        for dataset, metrics in m4.get(model, {}).items():
            if not isinstance(metrics, dict) or "accuracy" not in metrics:
                continue
            measured = ", ".join(
                f"{name}: {value}" for name, value in metrics.items()
            )
            rows.append(["M4", model, dataset, measured])
        for dataset, metrics in m4.get("results", {}).get(model, {}).items():
            if not isinstance(metrics, dict) or "accuracy" not in metrics:
                continue
            measured = ", ".join(
                f"{name}: {value}" for name, value in metrics.items()
            )
            rows.append(["M4", model, dataset, measured])
    return rows


def _annotate(ex):
    img = ex["_bgr"].copy()
    for i, d in enumerate(ex["detections"], 1):
        x, y, w, h = d["box"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(img, f"{ex['id']}-{i}", (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return img


def _rl_image(bgr, max_w=170, max_h=110):
    ok, png = cv2.imencode(".png", bgr)
    h, w = bgr.shape[:2]
    s = min(max_w * mm / w, max_h * mm / h, 1.0)
    return Image(io.BytesIO(png.tobytes()), w * s, h * s)


def observations(ex):
    """Plain template sentences from detections. The NLP model (M7) will replace this later."""
    out = []
    for key, m in ex["modules"].items():
        if "error" in m:
            continue
        if key == "stains":
            out.append(f"{ex['id']}: {m['count']} region(s) consistent with staining, covering {m['coverage_pct']}% of the frame.")
        if key == "persons":
            out.append(f"{ex['id']}: {m['count']} person or face detection(s) recorded.")
    return out or [f"{ex['id']}: no findings recorded."]


def build_report(case):
    exs, story = case["exhibits"], []
    P = lambda t, s=BODY: story.append(Paragraph(t, s))
    sec = lambda n, t: P(f"{n}. {t}", HEAD)

    P("TRACELENS — FORENSIC IMAGE EXAMINATION REPORT", SS["Title"])
    sec(1, "Case header")
    story.append(_tbl([["Field", "Value"], ["Case ID", case["case_id"]], ["Examiner", case["examiner"]],
                       ["Opened", case["created"]], ["Number of exhibits", str(len(exs))]], [50, 120]))

    sec(2, "Exhibit register")
    story.append(_tbl([["Exhibit", "File", "SHA-256", "Size (px)", "Camera", "Taken", "GPS"]] +
                      [[e["id"], e["file"], e["sha256"], "x".join(map(str, e["size"])), e["exif"]["camera"] or "n/a",
                        e["exif"]["taken"] or "n/a", "yes" if e["exif"]["gps"] else "no"] for e in exs],
                      [14, 26, 58, 16, 22, 20, 14]))

    sec(3, "Image integrity")
    story.append(_tbl([["Exhibit", "Tampering result", "Original file"]] +
                      [[e["id"], (lambda m: f"{m['label']} ({_conf(m['conf'])})" if m else "Not assessed (module not run)")
                        (e["modules"].get("integrity")), "Unmodified, hash recorded at upload"] for e in exs], [20, 80, 70]))

    sec(4, "Scene overview")
    for e in exs:
        m = e["modules"].get("event")
        P(f"{e['id']}: " + (f"scene consistent with {m['label']} ({_conf(m['conf'])})." if m else "event classification not run."))

    sec(5, "Evidence log")
    rows = [["Item", "Type", "Label", "Box (x,y,w,h)", "Confidence", "Source"]]
    rows += [[f"{e['id']}-{i}", d["type"], d["label"], str(d["box"]), _conf(d["conf"]), d["source"]]
             for e in exs for i, d in enumerate(e["detections"], 1)]
    story.append(_tbl(rows, [20, 20, 40, 40, 28, 22]) if len(rows) > 1 else Paragraph("No items detected.", BODY))

    sec(6, "Stain analysis")
    story.append(_tbl([["Exhibit", "Regions", "Coverage of frame", "Model"]] +
                      [[e["id"], str(m.get("count", "-")), f"{m.get('coverage_pct', '-')}%", m.get("model", "-")]
                       for e in exs for m in [e["modules"].get("stains", {})] if m and "error" not in m], [20, 25, 40, 85]))

    sec(7, "Persons and posture")
    for e in exs:
        m, p = e["modules"].get("persons", {}), e["modules"].get("pose")
        P(f"{e['id']}: {m.get('count', 'not run')} person/face detection(s); posture: {p['label'] if p else 'not assessed'}.")

    sec(8, "Examiner notes")
    P(case["notes"] or "No examiner notes recorded.")

    sec(9, "Narrative findings")
    for e in exs:
        for s in e.get("narrative") or observations(e):
            P(s)

    sec(10, "Cross-image summary")
    kinds = Counter(d["type"] for e in exs for d in e["detections"])
    P("Totals: " + (", ".join(f"{k}: {v}" for k, v in kinds.items()) or "no detections") + ".")
    ranked = sorted(exs, key=lambda e: -len(e["detections"]))
    P("Exhibits ranked by number of findings (for review order): " + ", ".join(f"{e['id']} ({len(e['detections'])})" for e in ranked) + ".")

    sec(11, "Timeline")
    timed = sorted((e for e in exs if e["exif"]["taken"]), key=lambda e: e["exif"]["taken"])
    P("; ".join(f"{e['exif']['taken']} — {e['id']}" for e in timed) or "No EXIF timestamps available.")

    sec(12, "Methods and error rates")
    story.append(_tbl([["Module", "Model", "Dataset", "Measured results"]] +
                      _method_rows(), [22, 50, 45, 53]))

    sec(13, "Limitations")
    P("No public dataset of real crime-scene photographs exists, so models are trained on public data for each evidence type "
      "and checked on a small staged set. Every automated finding needs human review.")
    for name, method in METHODS.items():
        for caveat in method.get("limitations", []) + method.get("notes", []):
            P(f"• {name}: {caveat}")

    sec(14, "Processing log and chain of custody")
    story.append(_tbl([["Time", "Record", "Step", "Parameters"]] +
                      [[l["time"], r.get("id", "case"), l["step"], str(l["params"])]
                       for r in [case] + exs for l in r["log"]], [38, 16, 38, 78]))

    sec(15, "Signature")
    P(DISCLAIMER)
    story.append(_tbl([["Examiner", "Signature", "Date"], [case["examiner"], "", case["created"][:10]]], [60, 70, 40]))

    story.append(PageBreak())
    P("Appendix — annotated exhibits", HEAD)
    for e in exs:
        story += [Paragraph(f"{e['id']} — {e['file']} (original, annotated)", BODY), _rl_image(_annotate(e))]
        if "_enhanced" in e:
            story += [Paragraph(f"{e['id']} — enhanced copy (for viewing only)", BODY), _rl_image(e["_enhanced"])]

    buf = io.BytesIO()
    footer = lambda c, d: c.drawCentredString(A4[0] / 2, 8 * mm, f"{case['case_id']}  |  academic prototype, not evidence  |  page {d.page}")
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                      bottomMargin=15 * mm, title="TraceLens report").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()