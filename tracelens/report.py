"""Builds the 15-section forensic report PDF from the case JSON. Missing modules are stated, never invented."""
import html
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
        ("M5", "m5_metrics.json"),
        ("M6", "m6_metrics.json"),
        ("M7", "m7_metrics.json"),
        ("M8", "m8_metrics.json"),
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
    conf = next(iter(m3["results"].values()))["video_confusion"]   # rows = true class, so row sums = videos per class
    per_class = [sum(r) for r in conf]
    rows.append(["M3", "always predict the largest class (reference)", dataset,
                 f"video_acc: {max(per_class) / sum(per_class):.4f}, video_f1 (macro): "
                 f"{2 * max(per_class) / (max(per_class) + sum(per_class)) / len(per_class):.4f}"])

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

    m5 = METHODS["M5"]
    dataset = f"{m5['data']}; {m5['images_scored']} images scored"
    rows.append(["M5", m5["model"], dataset, f"posture accuracy: {m5['keypoint_accuracy']}"])
    rows.append(["M5", "old face-position rule (baseline)", dataset, f"posture accuracy: {m5['old_rule_accuracy']}"])

    m6 = METHODS["M6"]   # face detectors at the app's thresholds (tools/m6_benchmark.py)
    dataset = f"{m6['data']}; IoU >= {m6['iou_threshold']}"
    for model, r in m6["results"].items():
        s20 = r["min_size_20px"]
        rows.append(["M6", model + (" (as in the app)" if model == "YuNet" else " (baseline)"), dataset,
                     f"faces >= 20 px: precision {s20['precision']}, recall {s20['recall']}, F1 {s20['f1']}; "
                     f"recall all sizes {r['min_size_0px']['recall']}, >= 50 px {r['min_size_50px']['recall']}; "
                     f"recall by occlusion (none/partial/heavy): "
                     + "/".join(str(v) for v in r["recall_by_occlusion"].values())
                     + f"; {r['ms_per_image_cpu']} ms/image (CPU)"])

    m7 = METHODS["M7"]
    for model, metrics in m7["results"].items():
        rows.append(["M7", model, m7["eval_data"], ", ".join(f"{k}: {v}" for k, v in metrics.items())])
    gguf = METRICS_DIR / "m7_gguf_metrics.json"   # the 8-bit model the app actually runs (tools/m7_eval_ollama.py)
    if gguf.exists():
        g = json.loads(gguf.read_text(encoding="utf-8"))
        for model, metrics in g["results"].items():
            if "GGUF" in model:
                rows.append(["M7", model, g["eval_data"], ", ".join(f"{k}: {v}" for k, v in metrics.items())])

    m8 = METHODS["M8"]
    for model, by_noise in m8["results"].items():
        rows.append(["M8", f"Whisper {model} (word error rate)", m8["data"]["wer"],
                     ", ".join(f"{n}: {r['wer_librispeech']}" for n, r in by_noise.items())])
        rows.append(["M8", f"Whisper {model} (commands, synthetic voice)", m8["data"]["commands"],
                     ", ".join(f"{n}: {r['command_accuracy_synthetic']}" for n, r in by_noise.items())])
    v2 = m8.get("command_eval_v2")
    if v2:   # the setting the app uses: Whisper biased toward the command words
        for noise in ("clean", "5dB"):
            accs = v2["with_command_prompt"][noise]
            indep = [a for k, a in accs.items() if k != "you_quiet"]   # you_quiet was used to design the prompt
            rows.append(["M8", f"Whisper {v2['model']} + command prompt (as in the app), {noise}",
                         "own recordings, 2 speakers, 4 sets x 27 clips; " + v2["noise"]
                         + "; you_quiet was used to design the prompt, so it is not an independent test",
                         "command accuracy: " + ", ".join(f"{k}: {a}" for k, a in accs.items())
                         + (f"; independent sets: {min(indep)}-{max(indep)}" if indep else "")])
    ft = m8.get("false_trigger_rate_with_prompt")
    if ft is not None:   # ordinary speech run through the app's command path (transcribe_command + match_command)
        rows.append(["M8", f"Whisper {m8['models'][0] if m8.get('models') else 'small'} + command prompt, false triggers",
                     m8["data"]["wer"] + ", no commands spoken",
                     f"false trigger rate: {ft}"])
    return rows


def _annotate(ex):
    img = ex["_bgr"].copy()
    mask = ex["modules"].get("stains", {}).get("_mask")
    if mask is not None and mask.any():  # stain pixels from M2, tinted
        img[mask > 0] = (0.5 * img[mask > 0] + (0, 0, 127)).astype(img.dtype)
    for i, d in enumerate(ex["detections"], 1):
        x, y, w, h = d["box"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(img, f"{ex['id']}-{i}", (x, max(y - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return img


def _rl_image(bgr, max_w=170, max_h=110):
    h, w = bgr.shape[:2]
    k = 1600 / max(h, w)   # about 240 dpi at the printed size: enough for print, keeps the PDF small
    small = cv2.resize(bgr, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else bgr
    ok, png = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 88])
    s = min(max_w * mm / w, max_h * mm / h, 1.0)
    return Image(io.BytesIO(png.tobytes()), w * s, h * s)


def _heat_view(ex):
    """M4 heatmap blended over the exhibit: red = pixels the model rates as likely pasted or copied."""
    heat = ex["modules"].get("integrity", {}).get("_heatmap")
    if heat is None:
        return None
    colour = cv2.applyColorMap((heat * 255).astype("uint8"), cv2.COLORMAP_JET)
    return cv2.addWeighted(ex["_bgr"], 0.5, colour, 0.5, 0)


def _event_text(m):
    if m["label"] == "Normal":
        return f"no event category indicated; scene consistent with normal activity ({_conf(m['conf'])}, M3)"
    return f"scene consistent with {m['label'].lower()} ({_conf(m['conf'])}, M3)"


def observations(ex):
    """Plain template sentences from module output. The NLP model (M7) will replace this later."""
    out, mods = [], {k: m for k, m in ex["modules"].items() if "error" not in m}
    if "event" in mods:
        out.append(f"{ex['id']}: {_event_text(mods['event'])}.")
    if "stains" in mods:
        m = mods["stains"]
        out.append(f"{ex['id']}: {m['count']} stain region(s) segmented, covering {m['coverage_pct']}% of the frame (M2).")
    if "persons" in mods:
        out.append(f"{ex['id']}: {mods['persons']['count']} face detection(s) recorded.")
    if "pose" in mods and mods["pose"].get("count"):
        out.append(f"{ex['id']}: {mods['pose']['count']} person(s) detected from body keypoints (M5).")
    if "pose" in mods and mods["pose"]["label"] != "no_person":
        out.append(f"{ex['id']}: posture of the largest person reads as {mods['pose']['label']} (M5).")
    if "integrity" in mods and mods["integrity"].get("score") is not None:
        g = mods["integrity"]
        side = ("" if g.get("above_threshold") is None
                else f", {'above' if g['above_threshold'] else 'below'} the decision threshold")
        out.append(f"{ex['id']}: tampering score {g['score']:.2g} (M4){side}; indicative only, see section 3.")
    return out or [f"{ex['id']}: no findings recorded."]


def _rule_paragraphs(P, exs, keys, title):
    """The old rule-based modules, as measurements: one paragraph per finding, its sub-lines appended."""
    from .workbench import rule_lines
    paras = []
    for e in exs:
        for main, text in rule_lines(e, keys):
            if main:
                paras.append(f"{e['id']}: {text}")
            elif paras:
                paras[-1] += f"; {text}"
    if paras:
        P(f"<b>{title}.</b> These come from fixed image rules, not trained models, and have not been tested on "
          "labelled data. They describe shapes and positions only.")
        for t in paras:
            P(html.escape(t) + ".")


def build_report(case):
    exs, story = case["exhibits"], []
    P = lambda t, s=BODY: story.append(Paragraph(t, s))
    sec = lambda n, t: P(f"{n}. {t}", HEAD)

    P("TRACELENS — FORENSIC IMAGE EXAMINATION REPORT", SS["Title"])
    sec(1, "Case header")
    from .case import CASE_FIELDS
    info = case.get("info", {})
    story.append(_tbl([["Field", "Value"], ["Case ID", case["case_id"]]] +
                      ([["Case number (examiner)", info["case_number"]]] if info.get("case_number") else []) +
                      [["Examiner", case["examiner"]], ["Opened", case["created"]]] +
                      [[CASE_FIELDS[k], info[k]] for k in ("location", "incident_date", "victim_name", "suspect_name")
                       if info.get(k)] + [["Number of exhibits", str(len(exs))]], [50, 120]))
    if any(info.get(k) for k in ("victim_name", "suspect_name")):
        P("Names are entered by the examiner as case context. TraceLens does not identify people and draws no "
          "conclusion about any named person.")

    sec(2, "Exhibit register")
    story.append(_tbl([["Exhibit", "File", "SHA-256", "Size (px)", "Camera", "Taken", "GPS"]] +
                      [[e["id"], e["file"], e["sha256"], "x".join(map(str, e["size"])), e["exif"]["camera"] or "n/a",
                        e["exif"]["taken"] or "n/a", "yes" if e["exif"]["gps"] else "no"] for e in exs],
                      [14, 26, 58, 16, 22, 20, 14]))

    sec(3, "Image integrity")
    def integrity_text(m):
        if not m or "error" in m:
            return "Not assessed (module not run)"
        if m.get("skipped"):
            return f"Not assessed: {m['skipped']}"
        side = ("" if m.get("above_threshold") is None
                else f"; <b>{'above' if m['above_threshold'] else 'below'}</b> the decision threshold {m['threshold']:.2g}")
        return (f"score {m['score']:.2g} (0 to 1, higher is more suspicious){side}; "
                f"{m['suspicious_area_pct']}% of pixels rated above 0.5")
    story.append(_tbl([["Exhibit", "Tampering model output (M4)", "Original file"]] +
                      [[e["id"], integrity_text(e["modules"].get("integrity")), "Unmodified, hash recorded at upload"]
                       for e in exs], [20, 90, 60]))
    m4 = METHODS["M4"]["results"]["seg_raw"]
    if m4.get("threshold"):
        cas, colu = m4["casia_test_all"], m4["columbia"]
        P(f"Above or below the threshold is indicative only. The threshold ({m4['threshold']:.2g}) was chosen for best "
          f"accuracy on a validation sample; most images, authentic or edited, score far below 0.01, and the model is "
          f"confident only on a minority of edited images. At this threshold: CASIA v2 test accuracy "
          f"{cas['accuracy']:.0%} (F1 {cas['f1']:.2f}), Columbia accuracy {colu['accuracy']:.0%} (F1 {colu['f1']:.2f}). "
          f"On the validation sample more than half of the edited images stayed below it and more than 1 in 10 authentic "
          f"images went above it.")
    else:
        P("The tampering score is indicative only and no decision threshold is applied.")
    P("On Columbia, the test set that shares no images or camera pipeline with training, the model and the error level "
      "analysis baseline perform about the same (AUC 0.74 to 0.76 vs 0.72); on CASIA v2 the baseline scored higher "
      "(section 12). Untouched photos can score high, and a low score does not show that an image is authentic.")

    sec(4, "Scene overview")
    for e in exs:
        m = e["modules"].get("event")
        if not m or "error" in m:
            P(f"{e['id']}: event classification not run.")
            continue
        others = ", ".join(f"{c.lower()} {p:.0%}" for c, p in list(m["probs"].items())[1:3])
        P(f"{e['id']}: {_event_text(m)}. Next most likely: {others}.")
    if any("event" in e["modules"] for e in exs):
        P("M3 was trained on frames of surveillance video showing events in progress. On other kinds of photograph, "
          "including ordinary street scenes in our tests, it still returns high confidence values, so this category is "
          "a weak indication only.")

    sec(5, "Evidence log")
    rows = [["Item", "Type", "Label", "Box (x,y,w,h)", "Confidence", "Source"]]
    rows += [[f"{e['id']}-{i}", d["type"], d["label"], str(d["box"]), _conf(d["conf"]), d["source"]]
             for e in exs for i, d in enumerate(e["detections"], 1)]
    story.append(_tbl(rows, [20, 20, 40, 40, 28, 22]) if len(rows) > 1 else Paragraph("No items detected.", BODY))

    sec(6, "Stain analysis")
    rows = [["Exhibit", "Regions", "Coverage of frame", "Size distribution", "Model"]]
    for e in exs:
        for key in ("stains", "stains_hsv"):
            m = e["modules"].get(key)
            if m and "error" not in m:
                sizes = ", ".join(f"{k}: {v}" for k, v in m.get("size_distribution", {}).items()) or "-"
                rows.append([e["id"], str(m["count"]), f"{m['coverage_pct']}%", sizes, m["model"]])
    story.append(_tbl(rows, [16, 16, 22, 56, 60]) if len(rows) > 1 else Paragraph("Stain analysis not run.", BODY))
    P("Observation: regions segmented by the model. Interpretation: colour and shape consistent with blood; "
      "no chemical test was made. Sizes are in pixels because no scale marker is detected.")
    rej = [(e["id"], r) for e in exs for r in e["modules"].get("stains", {}).get("rejected", [])]
    if rej:
        P("Colour check on the model output: " + "; ".join(
            f"{i}: candidate at {r['box']} ({_conf(r['conf'])}) rejected, median saturation {r['median_saturation']} "
            f"of 255" for i, r in rej) + ". The model judges shape and texture as well as colour and can mark "
          "colourless structures such as cracked glass; regions with almost no colour are not counted. In a "
          "black-and-white photograph every region is rejected, so stains there cannot be assessed. The test-set "
          "results in section 12 are for the model without this check.")
    if any("stains_hsv" in e["modules"] for e in exs):
        P("The HSV row is a comparison only: fixed colour rules applied to the copy the examiner edited (edit steps in "
          "section 14), not to the original image, so its result depends on those edits. The trained model (M2) always "
          "analyses the original. On the M2 test set (unedited images, built-in ranges) the HSV method reached Dice 0.13 "
          "against 0.76 for the model (section 12).")
    _rule_paragraphs(P, exs, ("spatter_rule", "injury_rule"), "Rule-based stain measurements (experimental)")

    sec(7, "Persons and posture")
    for e in exs:
        m, p = e["modules"].get("persons", {}), e["modules"].get("pose")
        if p and "error" not in p:
            posture = f"{p['label']} ({_conf(p['conf']) if p['conf'] else 'n/a'}; {p['reason']})"
        else:
            posture = "not assessed"
        rej = len(m.get("rejected", []))
        people = ""
        if p and "error" not in p and "count" in p:
            mix = ", ".join(f"{k} {v}" for k, v in p.get("postures", {}).items())
            people = f"{p['count']} person(s) detected from the body by M5" + (f" (postures: {mix})" if mix else "") + "; "
        P(f"{e['id']}: {people}{m.get('count', 'not run')} face detection(s)"
          + (f" ({rej} further candidate(s) rejected: no head keypoint from M5 inside the box and detector "
             f"confidence below 80%)" if rej else "") + f"; posture of the largest person: {posture}.")

    _rule_paragraphs(P, exs, ("weapon_rule",), "Elongated objects near a person (rule-based, experimental)")

    if any(e["modules"].get("pose", {}).get("count") for e in exs):
        P("A person whose face is turned away, covered or out of frame is counted as a person but not as a face, so the "
          "two counts can differ.")

    sec(8, "Examiner notes")
    if case.get("info", {}).get("scene_description"):
        P(f"<b>Scene description (as entered):</b> {case['info']['scene_description']}")
    P(html.escape(case["notes"]) if case["notes"] else "No typed examiner notes.")
    dictated = case.get("dictated_notes", [])
    if dictated:
        P(f"<b>Dictated notes</b> (speech to text by Whisper {dictated[0]['model']}, M8; text as transcribed unless "
          f"marked corrected, in which case the transcript is given too):")
        for d in dictated:
            extra = (f" <i>[corrected by the examiner; transcript: “{html.escape(d['transcript'])}”]</i>"
                     if d.get("corrected") else "")
            P(f"{d['exhibit'] or 'Case'}, {d['time_utc']}: “{html.escape(d['text'])}”{extra}")

    sec(9, "Narrative findings")
    gen = [g for e in exs for g in e["modules"].get("narrative", {}).get("groups", [])]
    if gen:
        from .narrative import OPEN, CLOSE
        P(OPEN)
    for e in exs:
        for s in e.get("narrative") or observations(e):
            P(s)
    if gen:
        P(CLOSE)
        used = sum(g["used"] == "model" for g in gen)
        P(f"<i>Source: {exs[0]['modules']['narrative']['model']}. {used} of {len(gen)} sentence groups were written by "
          f"the model; {len(gen) - used} fell back to template sentences because the faithfulness check found a word, "
          f"number or name not present in the detected facts.</i>")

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
    P("• M3: trained on surveillance video frames of events in progress, while TraceLens examines still photographs "
      "of scenes; its category output does not transfer reliably to that kind of image.")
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
        heat = _heat_view(e)
        if heat is not None:
            story += [Paragraph(f"{e['id']} — tampering heatmap (M4; red = higher score)", BODY), _rl_image(heat)]
        if "_enhanced" in e:
            story += [Paragraph(f"{e['id']} — enhanced copy (for viewing only)", BODY), _rl_image(e["_enhanced"])]

    buf = io.BytesIO()
    footer = lambda c, d: c.drawCentredString(A4[0] / 2, 8 * mm, f"{case['case_id']}  |  academic prototype, not evidence  |  page {d.page}")
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=15 * mm,
                      bottomMargin=15 * mm, title="TraceLens report").build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()