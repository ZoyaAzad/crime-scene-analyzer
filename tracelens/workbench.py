"""What the Analyze page does with one image, without Streamlit, so the page and the report use the same code.

- The trained models (M2 stains, faces checked by M5, M3 scene, M4 tampering) always run on the ORIGINAL image.
- The HSV colour method runs on the examiner's EDITED copy (contrast, equalisation ... make blood darker and easier
  for colour rules), and is reported as a comparison, labelled as computed on an edited copy.
- The older rule-based measurements (stain shapes, body-grid zones, elongated objects near a person) are fed by the
  M2 stain mask and are reported as rule-based and experimental."""
import cv2, numpy as np
from .case import log
from .pipeline import ENHANCE, analyze
from modules.color_segment import segment_color
from modules.edge_detection import canny_edges, sobel_edges, detect_contours, threshold_image

EDGE_MODES = ["None", "Canny Edges", "Sobel Edges", "Contours", "Thresholding"]
EXPERIMENTAL = "rule-based, experimental"


def settings(**kw):
    """Defaults for everything the sidebar can switch on. enhance = [(step, params)], hsv = None or
    {"lower": [h, s, v], "upper": [h, s, v], "builtin": bool}."""
    s = {"enhance": [], "edge": "None", "edge_params": {}, "stains": False, "hsv": None, "faces": False,
         "event": False, "integrity": False, "weapon": False}
    s.update(kw)
    return s


def edited_copy(bgr, enhance):
    view = bgr.copy()
    for step, params in enhance:
        view = ENHANCE[step](view, **params)
    return view


def examine(case, name, data, s, cache=None):
    """Adds one exhibit to the case and returns it. cache (a dict the caller keeps) stops a model from running twice
    on the same image when only a slider changed."""
    only = {k for k, on in (("stains", s["stains"]), ("persons", s["faces"]), ("pose", s["faces"]),
                            ("event", s["event"]), ("integrity", s["integrity"])) if on}
    ex = analyze(case, name, data, s["enhance"], only, cache)
    bgr, edited = ex["_bgr"], ex.get("_enhanced", ex["_bgr"])
    mods = ex["modules"]

    if s["hsv"]:
        h = s["hsv"]
        _, mask, n, cov = segment_color(edited.copy(), np.array(h["lower"]), np.array(h["upper"]), h["builtin"])
        where = "edited copy" if s["enhance"] else "original (no edits applied)"
        mods["stains_hsv"] = {"model": f"HSV colour rules on the {where}; slider range H {h['lower'][0]}-{h['upper'][0]}, "
                                       f"S {h['lower'][1]}-{h['upper'][1]}, V {h['lower'][2]}-{h['upper'][2]}"
                                       f"{' plus built-in blood ranges' if h['builtin'] else ' only'}",
                              "count": int(n), "coverage_pct": round(float(cov), 2), "_mask": mask}
        log(ex, "HSV stain comparison", image=where, lower=list(h["lower"]), upper=list(h["upper"]), builtin=h["builtin"])

    _rules(ex, s)

    if s["edge"] != "None":   # viewing only: nothing from the edge views enters the findings except a contour count
        ex["_edge_view"], extra = edge_view(bgr, edited, s["edge"], s["edge_params"])
        if extra:
            mods["contours_view"] = extra
        log(ex, f"view {s['edge'].lower()}", **s["edge_params"])
    return ex


def faces_of(ex):
    """Confirmed face boxes in the format the old rule modules expect."""
    return [{"bbox": tuple(d["box"]), "id": i, "confidence": d["conf"]}
            for i, d in enumerate((d for d in ex["detections"] if d["source"] == "persons"), 1)]


def stain_mask(ex):
    """(0/255 mask, source): M2 when it ran, otherwise the HSV comparison."""
    for key, src in (("stains", "M2 stain mask"), ("stains_hsv", "HSV stain mask")):
        m = ex["modules"].get(key, {})
        if m.get("_mask") is not None and m.get("count"):
            mask = m["_mask"]
            return (mask * 255 if mask.max() == 1 else mask).astype(np.uint8), src
    return None, None


def _rules(ex, s):
    from modules.bloodspatter import analyze_blood_spatter
    from modules.injury_localization import localize_injuries
    from modules.weapon_proximity import analyze_weapon_proximity
    bgr, mods = ex["_bgr"], ex["modules"]
    mask, src = stain_mask(ex)
    faces = faces_of(ex)
    strip = lambda r: {k: v for k, v in r.items() if k != "annotated_image"}
    jobs = []
    if mask is not None:
        jobs.append(("spatter_rule", lambda: analyze_blood_spatter(bgr, mask)))
        if faces:   # the body grid is placed from a face; with no person in the image it would be meaningless
            jobs.append(("injury_rule", lambda: localize_injuries(bgr, mask, faces)))
    if s["weapon"] and faces:
        jobs.append(("weapon_rule", lambda: analyze_weapon_proximity(bgr, faces, mask)))
    for key, fn in jobs:
        try:
            _, r = fn()
            if r:
                mods[key] = dict(strip(r), model=EXPERIMENTAL, mask_source=src)
                log(ex, f"rule {key}", mask=src, faces=len(faces))
        except Exception as e:
            mods[key] = {"error": str(e)}
            log(ex, f"rule {key}", ok=False, error=str(e))
    if s["weapon"] and not faces:
        log(ex, "rule weapon_rule", skipped="needs at least one confirmed face")


def edge_view(original, edited, mode, p):
    """The old edge-detection views. Same inputs as before: edges from the original, thresholding on the edited copy."""
    extra = None
    if mode == "Canny Edges":
        img = canny_edges(original, p["t1"], p["t2"])
    elif mode == "Sobel Edges":
        img = sobel_edges(original)[0]
    elif mode == "Contours":
        img, n, areas, impacts = detect_contours(original, p["min_area"])
        extra = {"model": "OpenCV contours (viewing aid)", "objects": int(n), "round_regions": int(impacts),
                 "largest_px": int(max(areas)) if areas else 0}
    else:
        img = threshold_image(edited, p["threshold"])
    return (cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img), extra


def overlay(ex):
    """The 'analyzed output' view: edited copy (or edge view) with the M2 stain tint, HSV outlines and boxes."""
    img = ex.get("_edge_view", ex.get("_enhanced", ex["_bgr"])).copy()
    H, W = img.shape[:2]
    t, fs = max(1, W // 500), max(0.3, W / 1600)
    m2 = ex["modules"].get("stains", {}).get("_mask")
    if m2 is not None and m2.any():
        sel = m2 > 0
        img[sel] = (0.45 * img[sel] + (0, 0, 140)).astype(img.dtype)
    hsv = ex["modules"].get("stains_hsv", {}).get("_mask")
    if hsv is not None:
        cs, _ = cv2.findContours(hsv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 215, 255), t)

    def box(b, colour, text, thick=t):
        x, y, w, h = map(int, b)
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, thick)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        ty = y - 6 if y - th - 8 >= 0 else y + th + 6   # inside the box when there is no room above it
        tx = min(max(0, x), max(0, W - tw))
        cv2.rectangle(img, (tx, ty - th - 4), (tx + tw + 4, ty + 4), (0, 0, 0), -1)   # dark backing, readable on any photo
        cv2.putText(img, text, (tx + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, colour, max(1, t // 2))

    people = [d for d in ex["detections"] if d["source"] == "pose"]
    for n, d in enumerate(people, 1):   # people first, so face boxes and labels are drawn on top
        posture = d["label"].split("posture ")[-1].replace(" (largest)", "")
        box(d["box"], (255, 200, 0), f"P{n}" + ("" if posture == "unknown" else f" {posture.upper()}"))
    for d in ex["detections"]:
        if d["source"] == "persons":
            box(d["box"], (0, 255, 0), f"FACE {d['conf']:.0%}" if d["conf"] else "FACE")
    for r in ex["modules"].get("stains", {}).get("rejected", []):
        box(r["box"], (120, 120, 120), "REJECTED: NO COLOUR", max(1, t // 2))
    for r in ex["modules"].get("persons", {}).get("rejected", []):
        box(r["box"], (120, 120, 120), "REJECTED", max(1, t // 2))
    for it in ex["modules"].get("weapon_rule", {}).get("items", []):
        box(it["weapon_bbox"], (0, 140, 255), f"OBJ#{it['weapon_id']} (rule)")
    return img


def findings(ex):
    """(main?, text) lines for the findings log: model results first, then the rule-based measurements."""
    from .report import _conf, _event_text
    m, out = ex["modules"], []
    for key, v in m.items():
        if "error" in v:
            out.append((True, f"⚠ {key}: failed ({v['error'][:120]})"))
    s = m.get("stains", {})
    if "count" in s:
        out.append((True, f"Blood stains (M2 trained model, original image): {s['count']} region(s), "
                          f"{s['coverage_pct']}% of frame"))
        if s.get("size_distribution"):
            out.append((False, ", ".join(f"{k}: {v}" for k, v in s["size_distribution"].items())))
        for r in s.get("rejected", []):
            out.append((False, f"rejected candidate at {r['box']} ({r['conf']:.0%}): almost no colour "
                               f"(median saturation {r['median_saturation']} of 255), not blood-like"))
    h = m.get("stains_hsv", {})
    if "count" in h:
        out.append((True, f"HSV colour method (comparison): {h['count']} region(s), {h['coverage_pct']}% of frame"))
        out.append((False, h["model"]))
    if "count" in m.get("persons", {}):
        out.append((True, f"Faces: {m['persons']['count']} detection(s)"
                          + (" (YuNet, each checked against M5 head keypoints)" if "rejected" in m["persons"] else "")))
        for r in m["persons"].get("rejected", []):
            out.append((False, f"rejected candidate at {r['box']} ({r['conf']:.0%}): no head keypoint from M5 inside it"))
    p = m.get("pose", {})
    if "count" in p:
        mix = ", ".join(f"{k} {v}" for k, v in p.get("postures", {}).items())
        out.append((True, f"Persons (M5, from body keypoints): {p['count']}" + (f" — postures: {mix}" if mix else "")))
        if "count" in m.get("persons", {}) and p["count"] != m["persons"]["count"]:
            out.append((False, "a person whose face is turned away, covered or out of frame is counted as a person, "
                               "not as a face"))
    if "label" in p:
        conf = _conf(p["conf"]) if p.get("conf") else "n/a"
        out.append((True, f"Posture of the largest person (M5): {p['label']} ({conf}), {p['reason']}"))
    e = m.get("event", {})
    if "label" in e:
        out.append((True, f"Scene (M3): {_event_text(e)}"))
        out.append((False, "weak indication only: trained on surveillance video, not scene photographs"))
    i = m.get("integrity", {})
    if i.get("skipped"):
        out.append((True, f"Integrity (M4): not assessed, {i['skipped']}"))
    elif i.get("score") is not None:
        if i.get("above_threshold") is None:
            out.append((True, f"Integrity (M4): tampering score {i['score']:.2g}, indicative only"))
        else:
            out.append((True, f"Integrity (M4): score {i['score']:.2g}, {'ABOVE' if i['above_threshold'] else 'below'} "
                              f"the model's decision threshold ({i['threshold']:.2g}, chosen on validation)"))
            out.append((False, "indicative only: at this threshold more than half of forged validation images stay below "
                               "it and more than 1 in 10 authentic ones go above it"))
    out += rule_lines(ex)
    c = m.get("contours_view")
    if c:
        out.append((True, f"Contour view: {c['objects']} outline(s), {c['round_regions']} round one(s) (viewing aid)"))
    return out


def rule_lines(ex, keys=("spatter_rule", "injury_rule", "weapon_rule")):
    """Neutral wording for the old rule-based modules: what was measured, never what it means."""
    m, out = {k: v for k, v in ex["modules"].items() if k in keys or not k.endswith("_rule")}, []
    sp = m.get("spatter_rule")
    if sp and "error" not in sp:
        out.append((True, f"Stain shapes ({EXPERIMENTAL}, from the {sp['mask_source']}): {sp['stain_count']} region(s), "
                          f"mean circularity {sp['avg_circularity']}, aspect ratio {sp['avg_aspect_ratio']}, "
                          f"edge irregularity {sp['edge_serration_index']}"))
        out.append((False, f"the shape rule's category is '{sp['pattern_type']}'; a fixed rule, not a validated "
                           f"bloodstain pattern analysis"))
    inj = m.get("injury_rule")
    if inj and "error" not in inj and inj.get("injury_summary"):
        zones = ", ".join(z["region"] for z in inj["injury_summary"])
        anchor = "the largest face box"
        out.append((True, f"Stain location ({EXPERIMENTAL}): stain regions fall in body-grid zone(s) {zones}"))
        out.append((False, f"grid of fixed proportions placed from {anchor}; stain location is not evidence of an injury"))
    w = m.get("weapon_rule")
    if w and "error" not in w:
        out.append((True, f"Elongated objects ({EXPERIMENTAL}; not a trained weapon detector): "
                          f"{w['weapon_count']} found by contour shape"))
        for it in w.get("items", []):
            out.append((False, f"object #{it['weapon_id']} at {it['weapon_bbox']}, {int(it['distance_px'])} px from "
                               f"the nearest estimated hand position"))
    return out
