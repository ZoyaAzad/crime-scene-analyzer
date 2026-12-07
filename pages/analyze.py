"""Analyze page: upload, edit, detect, report. The detection switches run the trained models on the original image;
the HSV colour method runs on the edited copy as a comparison. The work itself is in tracelens/workbench.py."""
import html, io, json, time, zipfile
from datetime import datetime
from pathlib import Path

import cv2
import streamlit as st

HR = "<hr style='border:1px solid #1a1a1a;margin:16px 0;'>"
NOTE = "<p style='font-family:\"Courier New\",monospace;font-size:11px;color:#888;margin:2px 0 10px;'>{}</p>"


@st.cache_data
def _m6_note():
    """Measured YuNet result from the M6 benchmark (tools/m6_benchmark.py); empty if the file is missing."""
    try:
        m6 = json.loads((Path(__file__).resolve().parent.parent / "metrics" / "m6_metrics.json").read_text(encoding="utf-8"))
        r = m6["results"]["YuNet"]["min_size_20px"]
    except (OSError, KeyError, ValueError):
        return ""
    return (f". M6: YuNet finds {100 * r['recall']:.1f}% of faces of 20 px or more on WIDER FACE "
            f"(crowd and event photos, not crime scenes)")
LABEL = ("<p style='font-family:\"Courier New\",monospace;font-size:9px;letter-spacing:4px;color:#CC0000;"
         "text-transform:uppercase;margin:24px 0 8px;'>▌ {}</p>")
HSV_KEYS = ["h_min", "h_max", "s_min", "s_max", "v_min", "v_max"]
# Sidebar values kept per image (edits and the HSV comparison) and for the whole case (which detections run)
EDIT_DEFAULTS = {"ed_contrast": 1.0, "ed_brightness": 0, "ed_hist": False, "ed_sharpen": False, "ed_kernel": 5,
                 "ed_gauss": False, "ed_median": False, "ed_edge": "None", "ed_t1": 50, "ed_t2": 130,
                 "ed_minarea": 500, "ed_thresh": 127, "ed_hsv": False, "ed_slider_only": False,
                 "h_min": 0, "h_max": 15, "s_min": 60, "s_max": 180, "v_min": 20, "v_max": 100}
TOGGLES = {"an_m2": False, "an_faces": False, "an_event": False, "an_integ": False, "an_weapon": False}


def _load_settings(name):
    """Before the widgets are drawn: put the values of the image in view into the widget keys. Also restores them
    after a visit to another page (Streamlit forgets the values of widgets that were not on screen)."""
    v = st.session_state
    if name is not None and (v.get("_ex_shown") != name or any(k not in v for k in EDIT_DEFAULTS)):
        v.update(_edits_of(name))
        v["_ex_shown"] = name
    for k, d in {**EDIT_DEFAULTS, **TOGGLES}.items():
        if k not in v:
            v[k] = v.get("_toggles", {}).get(k, d)


def _save_settings(name):
    v = st.session_state
    if name is not None:
        v.setdefault("_ex_settings", {})[name] = {k: v[k] for k in EDIT_DEFAULTS}
    v["_toggles"] = {k: v[k] for k in list(TOGGLES) + ["an_nlp"] if k in v}


def _edits_of(name):
    return {**EDIT_DEFAULTS, **st.session_state.get("_ex_settings", {}).get(name, {})}


def _settings(e):
    """Sidebar values of one image (+ the case-wide detection switches) -> tracelens.workbench settings."""
    from tracelens.workbench import settings
    t = {**TOGGLES, **st.session_state.get("_toggles", {})}
    enhance = []
    if e["ed_contrast"] != 1.0 or e["ed_brightness"] != 0:
        enhance.append(("contrast", {"alpha": e["ed_contrast"], "beta": e["ed_brightness"]}))
    for key, step in (("ed_hist", "equalize"), ("ed_sharpen", "sharpen")):
        if e[key]:
            enhance.append((step, {}))
    for key, step in (("ed_gauss", "gaussian"), ("ed_median", "denoise")):
        if e[key]:
            enhance.append((step, {"ksize": e["ed_kernel"]}))
    edge = e["ed_edge"]
    hsv = {"lower": [e["h_min"], e["s_min"], e["v_min"]], "upper": [e["h_max"], e["s_max"], e["v_max"]],
           "builtin": not e["ed_slider_only"]}
    return settings(enhance=enhance, edge=edge,
                    edge_params={"Canny Edges": {"t1": e["ed_t1"], "t2": e["ed_t2"]},
                                 "Contours": {"min_area": e["ed_minarea"]},
                                 "Thresholding": {"threshold": e["ed_thresh"]}}.get(edge, {}),
                    stains=t["an_m2"], hsv=hsv if e["ed_hsv"] else None, faces=t["an_faces"],
                    event=t["an_event"], integrity=t["an_integ"], weapon=t["an_weapon"])


@st.cache_resource(show_spinner=False)
def _engine():
    """Imported once per server process: registers the modules; each model loads on first use."""
    from tracelens import legacy, models  # noqa: F401
    from tracelens import narrative
    return narrative


def _read_uploads(uploads):
    """Uploaded files and zips -> (images [(name, bytes)], skipped names). Images are recognised by content."""
    from tracelens.pipeline import is_image
    items = []
    for u in uploads:
        data = u.getvalue()
        if zipfile.is_zipfile(io.BytesIO(data)):
            z = zipfile.ZipFile(io.BytesIO(data))
            items += [(n.split("/")[-1], z.read(n)) for n in sorted(z.namelist())
                      if not n.endswith("/") and "__MACOSX" not in n]
        else:
            items.append((u.name, data))
    images = [(n, b) for n, b in items if is_image(b)]
    return images, [n for n, b in items if not is_image(b)]


def _case_form():
    st.markdown(LABEL.format("Case information") + NOTE.format(
        "Fill in case details to include in the forensic report — all fields optional"), unsafe_allow_html=True)
    st.markdown("<div class='case-form'><div class='case-form-title'>// CASE METADATA</div>", unsafe_allow_html=True)
    fields = {}
    c1, c2 = st.columns(2)
    for col, keys in ((c1, (("case_number", "Case Number / ID", "e.g. TL-2024-0042"),
                            ("victim_name", "Victim / Subject Name", "Full name or UNKNOWN"),
                            ("suspect_name", "Suspect Name (if known)", "Full name or UNKNOWN"))),
                      (c2, (("location", "Crime Scene Location", "e.g. 14 Elm Street, Basement"),
                            ("investigator", "Investigating Officer", "Your name"),
                            ("incident_date", "Incident Date", "e.g. 2024-11-15")))):
        with col:
            for k, label, ph in keys:
                fields[k] = st.text_input(label, placeholder=ph, value=st.session_state.get(f"_{k}", ""), key=f"cf_{k}")
    fields["scene_description"] = st.text_area(
        "Crime Scene Description", height=100, value=st.session_state.get("_scene_description", ""), key="cf_scene",
        placeholder="Describe what is visible in the scene, known sequence of events, relevant context...")
    notes = st.text_area("Examiner Notes", height=70, value=st.session_state.get("_notes", ""), key="cf_notes",
                         placeholder="Observations you want recorded with the case (report section 8)")
    st.markdown("</div>", unsafe_allow_html=True)
    for k, v in list(fields.items()) + [("notes", notes)]:   # survive navigation to other pages
        st.session_state[f"_{k}"] = v
    return fields, notes


def _strip(images, idx):
    """All uploaded images as thumbnails; VIEW switches the exhibit (same as the sidebar picker)."""
    from tracelens.pipeline import decode
    thumbs = st.session_state.setdefault("_thumbs", {})
    st.markdown(LABEL.format(f"Exhibits in this case ({len(images)})"), unsafe_allow_html=True)
    per_row = 6
    for r in range(0, len(images), per_row):
        cols = st.columns(per_row)
        for col, i in zip(cols, range(r, min(r + per_row, len(images)))):
            name, data = images[i]
            if name not in thumbs:
                im = decode(data)   # fitted into the same 4:3 frame, so the buttons below line up
                k = min(240 / im.shape[1], 180 / im.shape[0])
                im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                top, left = (180 - im.shape[0]) // 2, (240 - im.shape[1]) // 2
                im = cv2.copyMakeBorder(im, top, 180 - im.shape[0] - top, left, 240 - im.shape[1] - left,
                                        cv2.BORDER_CONSTANT, value=(13, 13, 13))
                thumbs[name] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            with col:
                st.image(thumbs[name], width="stretch")
                st.button(("▶ " if i == idx else "") + f"EX-{i + 1:03d}", key=f"view_{i}", width="stretch",
                          disabled=i == idx, on_click=st.session_state.update, kwargs={"an_exhibit": i})


def _show(title, bgr):
    st.markdown(f"<div class='img-section-label'>{title}</div>", unsafe_allow_html=True)
    st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr.ndim == 3 else bgr, width="stretch")


def _findings_html(lines):
    return "".join(f"<div class='findings-entry {'main' if main else 'sub'}'>{'▶' if main else '└─'} "
                   f"{html.escape(t)}</div>" for main, t in lines)


# ── M8 voice: transcript first, action only after the examiner confirms ─────────────────────────────────────────
def _vc_clear():
    v = st.session_state
    v["_vc"], v["_vc_n"] = None, v.get("_vc_n", 0) + 1   # new widget keys empty the recorder and the upload box


def _vc_run():
    from tracelens.voice import ACTIONS, command_record
    v = st.session_state
    r = v["_vc"]
    cid = r["command"]["id"]
    for k, val in ACTIONS[cid][1].items():
        v[k] = val
        if k in TOGGLES:
            v.setdefault("_toggles", {})[k] = val
    if cid == "add_note":
        v["vc_mode"] = "Dictate note"
    if cid == "generate_report":
        v["_voice_generate"] = True
    v.setdefault("_voice_log", []).append(command_record(r))
    _vc_clear()


def _vc_add_note(exhibit_id):
    from tracelens.voice import note
    v = st.session_state
    r = v["_vc"]
    text = v.get(f"vc_note_{v.get('_vc_n', 0)}", r["text"]).strip()
    if text:
        v.setdefault("_dictated", []).append(note(r["text"], text, exhibit_id, r["model"]))
    _vc_clear()


def _voice_panel(exhibit_id):
    from tracelens.voice import EXAMPLES, listen
    v = st.session_state
    n = v.get("_vc_n", 0)
    st.markdown(HR + "\n\n#### 🎙 VOICE (M8)", unsafe_allow_html=True)
    mode = st.radio("Voice mode", ["Command", "Dictate note"], key="vc_mode", horizontal=True,
                    label_visibility="collapsed")
    clip = st.audio_input("Record", key=f"vc_rec_{n}", label_visibility="collapsed")
    up = st.file_uploader("or upload a recording", type=["wav", "mp3", "m4a", "ogg", "webm", "flac"], key=f"vc_up_{n}")
    src = clip or up
    m = "note" if mode == "Dictate note" else "command"
    if src is not None:
        data = src.getvalue()
        import hashlib
        last = v.get("_vc")
        if not last or last["sha256"] != hashlib.sha256(data).hexdigest() or last["mode"] != m:
            with st.spinner("Transcribing (Whisper small; the first time it loads the model)…"):
                try:
                    v["_vc"] = listen(data, m)
                except Exception as e:
                    v["_vc"] = None
                    st.error(f"Could not transcribe: {e}")
    r = v.get("_vc")
    if not r:
        st.markdown(NOTE.format(("Say a command, e.g. " + EXAMPLES) if m == "command" else
                                f"Dictate a note about {exhibit_id or 'the case'}; you can correct it before adding."),
                    unsafe_allow_html=True)
        return
    st.markdown(NOTE.format(f"Heard ({r['audio_seconds']} s of audio, transcribed in {r['seconds']} s):"),
                unsafe_allow_html=True)
    if r["mode"] == "command":
        st.markdown(f"<div class='findings-entry main'>“{html.escape(r['text']) or '(nothing)'}”</div>",
                    unsafe_allow_html=True)
        c = r["command"]
        if c:
            st.markdown(f"<div class='findings-entry sub'>└─ {html.escape(c['action'])} (match {c['score']}%)</div>",
                        unsafe_allow_html=True)
            a, b = st.columns(2)
            a.button("✔ RUN", key=f"vc_go_{n}", on_click=_vc_run)
            b.button("✕ DISCARD", key=f"vc_no_{n}", on_click=_vc_clear)
        else:
            st.markdown(NOTE.format("No command recognised, nothing was run. Try: " + EXAMPLES), unsafe_allow_html=True)
            st.button("✕ CLEAR", key=f"vc_no_{n}", on_click=_vc_clear)
    else:
        st.text_area("Transcript (correct it if needed)", value=r["text"], key=f"vc_note_{n}", height=90)
        a, b = st.columns(2)
        a.button("✔ ADD NOTE", key=f"vc_go_{n}", on_click=_vc_add_note, args=(exhibit_id,))
        b.button("✕ DISCARD", key=f"vc_no_{n}", on_click=_vc_clear)


def _dictated_list():
    notes = st.session_state.get("_dictated", [])
    if not notes:
        return
    st.markdown(NOTE.format(f"Dictated notes ({len(notes)}) — go into report section 8 as dictated"),
                unsafe_allow_html=True)
    for i, d in enumerate(notes):
        c1, c2 = st.columns([12, 1])
        c1.markdown(f"<div class='findings-entry main'>▶ {html.escape(d['exhibit'] or 'case')} · "
                    f"{html.escape(d['text'])}{' (corrected)' if d.get('corrected') else ''}</div>",
                    unsafe_allow_html=True)
        c2.button("✕", key=f"dn_del_{i}_{len(notes)}", on_click=lambda i=i: st.session_state["_dictated"].pop(i))


def _generate(images, fields, notes, use_nlp, narrative, cache):
    """All exhibits, each with its own edits (model results come from the cache), M7, then the 15-section PDF."""
    from tracelens.case import log, new_case, to_json
    from tracelens.report import build_report
    from tracelens.workbench import examine
    info = {k: v for k, v in fields.items() if k != "investigator"}
    case = new_case(fields.get("investigator") or "Examiner", notes, info)
    case["dictated_notes"] = list(st.session_state.get("_dictated", []))
    for rec in st.session_state.get("_voice_log", []):
        log(case, "voice command (M8)", **rec)
    bar, status, t0 = st.progress(0.0), st.empty(), time.perf_counter()
    for i, (name, data) in enumerate(images):
        status.markdown(f"<div class='findings-entry main'>▶ EX-{i + 1:03d} · {html.escape(name)} "
                        f"({i + 1}/{len(images)})</div>", unsafe_allow_html=True)
        examine(case, name, data, _settings(_edits_of(name)), cache)
        bar.progress((i + 1) / len(images))
    secs = time.perf_counter() - t0
    log(case, "throughput", images=len(images), seconds=round(secs, 1), seconds_per_image=round(secs / len(images), 1))
    if use_nlp:
        status.markdown(f"<div class='findings-entry main'>▶ Writing narrative findings with M7 "
                        f"({narrative.engine()})…</div>", unsafe_allow_html=True)
        narrative.add_narratives(case)
        log(case, "narrative (M7)", engine=narrative.engine(), seconds=case["narrative_seconds"])
    status.markdown("<div class='findings-entry main'>▶ Compiling the forensic report…</div>", unsafe_allow_html=True)
    st.session_state["tl_pdf"] = build_report(case)
    st.session_state["tl_json"] = to_json(case)
    st.session_state["tl_case"] = case
    bar.empty()
    status.empty()


def render():
    # Import theme helpers — but force sidebar open first
    from theme import inject_theme, tape_divider, section_header
    inject_theme("Analyze")

    # ── Force sidebar open + style it ─────────────────────────────────────────
    st.markdown("""
    <style>
    /* ── Force sidebar visible ───────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        display: flex !important;
        width: 320px !important;
        min-width: 320px !important;
    }

    /* ── Stretch every nested container to full sidebar width ────────────── */
    /* Streamlit wraps content in several nested divs — target them all */
    /* only the content container: "> div" also caught the invisible resize handle on the sidebar's right edge,
       which then became 320px wide and covered the left of the main page, blocking clicks there */
    section[data-testid="stSidebar"] > div:first-child,
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"],
    section[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"],
    section[data-testid="stSidebar"] .stVerticalBlock,
    section[data-testid="stSidebar"] .stSlider,
    section[data-testid="stSidebar"] .stSelectbox,
    section[data-testid="stSidebar"] .stCheckbox,
    section[data-testid="stSidebar"] .stFileUploader,
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .element-container,
    section[data-testid="stSidebar"] .stButton {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        box-sizing: border-box !important;
        flex-shrink: 0 !important;
    }

    /* Remove any padding/margin that compresses content inward */
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding-left: 1rem !important;
        padding-right: 1rem !important;
    }

    /* Sidebar toggle button — keep visible */
    button[data-testid="stSidebarNav"] { display: flex !important; }
    button[data-testid="collapsedControl"] { display: flex !important; }

    /* Sidebar internals */
    section[data-testid="stSidebar"] .stMarkdown h4 {
        font-family: var(--font-mono, 'Courier New') !important;
        font-size: 15px !important;
        letter-spacing: 3px !important;
        color: #CC0000 !important;
        text-transform: uppercase !important;
        margin: 28px 0 10px !important;
    }
    section[data-testid="stSidebar"] label {
        font-family: var(--font-mono, 'Courier New') !important;
        font-size: 11px !important;
        color:#ffffff !important;
        letter-spacing: 1px !important;
    }

    /* ── Slider: target ONLY the track bar, not the wrapper ─────────────── */
    /* The track is the last div inside the thumb container */
    section[data-testid="stSidebar"] [data-testid="stSlider"] > div > div > div {
        background: transparent !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
        background: #CC0000 !important;
        border-color: #CC0000 !important;
    }
    /* The filled portion of the track */
    section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTrack"] > div {
        background: #CC0000 !important;
    }
    /* Unfilled track portion */
    section[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stSliderTrack"] {
        background: #333 !important;
    }

    /* ── File uploader: clean up the dropzone ───────────────────────────── */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
        width: 100% !important;
        box-sizing: border-box !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        width: 100% !important;
        box-sizing: border-box !important;
        padding: 0 !important;
        background: transparent !important;
        border: none !important;
        margin-top: 0 !important;
    }
    /* Hide ALL text inside the dropzone — instructions, spans, small print */
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] {
        display: none !important;
    }
    /* Hide every span/text inside the button */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button span,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button p,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button div {
        display: none !important;
    }
    /* Style the button itself */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
        width: 100% !important;
        display: flex !important;
        align-items: center !important;
        justify-content: center !important;
        background: #0d0d0d !important;
        color: transparent !important;
        border: 1px solid #FFD700 !important;
        border-radius: 0 !important;
        padding: 10px !important;
        cursor: pointer !important;
        position: relative !important;
    }
    /* Inject "CLICK HERE" as the only visible text */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button::after {
        content: "CLICK HERE" !important;
        font-size: 11px !important;
        font-family: 'Courier New', monospace !important;
        letter-spacing: 2px !important;
        color: #FFD700 !important;
        display: block !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button:hover {
        background: #FFD700 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button:hover::after {
        color: #000 !important;
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: #0d0d0d !important;
        color: #FFD700 !important;
        border: 1px solid #FFD700 !important;
        font-family: var(--font-mono, 'Courier New') !important;
        font-size: 10px !important;
        letter-spacing: 2px !important;
        text-transform: uppercase !important;
        border-radius: 0 !important;
        padding: 6px 8px !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: #FFD700 !important;
        color: #000 !important;
    }
    section[data-testid="stSidebar"] .stCheckbox label {
        color: #ffffff !important;
        font-size: 12px !important;
    }
    section[data-testid="stSidebar"] .stSelectbox label {
        color: #FFD700 !important;
    }
    .analyze-header {
        padding: 40px 40px 20px;
        border-bottom: 1px solid #1a1a1a;
    }
    .case-form {
        background: #080808;
        border: 1px solid #1a1a1a;
        border-top: 2px solid #CC0000;
        padding: 28px;
        margin: 20px 0;
    }
    .case-form-title {
        font-family: 'Courier New', monospace;
        font-size: 9px;
        letter-spacing: 4px;
        color: #CC0000;
        text-transform: uppercase;
        margin-bottom: 16px;
    }
    .findings-entry {
        font-family: 'Courier New', monospace;
        font-size: 12px;
        line-height: 2;
        padding: 2px 0;
        border-bottom: 1px solid #111;
    }
    .findings-entry.main { color: #00FF99; }
    .findings-entry.sub  { color: #666; padding-left: 20px; }
    .img-section-label {
        font-family: 'Courier New', monospace;
        font-size: 11px;
        letter-spacing: 3px;
        color: #FFD700;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    section[data-testid="stSidebar"] .stCheckbox p,
    section[data-testid="stSidebar"] .stCheckbox span,
    section[data-testid="stSidebar"] .stCheckbox div {
        color: #d4d4d4  !important;
                font-size: 14px !important;
    }
                
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: 0 !important;
    margin-top: 0 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0 !important;
        padding-top: 0 !important;
    }
    
    section[data-testid="stSidebar"] [data-testid="stSlider"] label,
    section[data-testid="stSidebar"] [data-testid="stSlider"] p,
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stSlider p {
        font-size: 13px !important;
        letter-spacing: 2px !important;
    }
                
    </style>
    """, unsafe_allow_html=True)

    # ── Page header ───────────────────────────────────────────────────────────
    st.markdown("""
    <div class="analyze-header">
        <p style="font-family:'Courier New',monospace;font-size:10px;letter-spacing:4px;color:#CC0000;margin-bottom:8px;">
            [ FORENSIC ANALYSIS TERMINAL ]
        </p>
        <h1 style="font-family:'Special Elite',serif;font-size:48px;color:#fff;
                   text-shadow:0 0 20px rgba(204,0,0,0.3);margin:0;">
            Evidence Analyzer
        </h1>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style="padding:4px 0 12px;">
            <p style="font-family:'Courier New',monospace;font-size:19px;letter-spacing:3px;
                      color:#CC0000;text-transform:uppercase;margin:0;">
                 CONTROL PANEL
            </p>
            <div style="height:1px;background:linear-gradient(90deg,#CC0000,transparent);margin-top:8px;"></div>
        </div>
        """, unsafe_allow_html=True)

    narrative = _engine()
    from tracelens.workbench import EDGE_MODES, examine, findings, overlay

    with st.sidebar:
        # ── UPLOAD ────────────────────────────────────────────────────────────
        st.markdown("#### 📁 EVIDENCE UPLOAD")
        uploads = st.file_uploader("Evidence files", accept_multiple_files=True, key="analyze_uploader",
                                   label_visibility="collapsed")
        st.markdown(NOTE.format("One image, several images or a .zip of a case folder"), unsafe_allow_html=True)
        # Keep the images when the user goes to another page and comes back (the uploader itself is emptied)
        if uploads:
            st.session_state["_images"], st.session_state["_skipped"] = _read_uploads(uploads)
        images = st.session_state.get("_images", [])

        # ── EXHIBIT IN VIEW: each image keeps its own edits ───────────────────
        idx = 0
        if len(images) > 1:
            st.markdown(HR + "\n\n#### 🖼 EXHIBIT IN VIEW", unsafe_allow_html=True)
            if st.session_state.get("an_exhibit", 0) >= len(images) or "an_exhibit" not in st.session_state:
                st.session_state["an_exhibit"] = min(st.session_state.get("_ex_idx", 0), len(images) - 1)
            idx = st.selectbox("Exhibit", range(len(images)), key="an_exhibit", label_visibility="collapsed",
                               format_func=lambda i: f"EX-{i + 1:03d} · {images[i][0]}")
            st.markdown(NOTE.format(f"{len(images)} images. Edits and HSV settings below are kept separately for "
                                    f"each image; detection switches apply to all."), unsafe_allow_html=True)
        st.session_state["_ex_idx"] = idx
        _load_settings(images[idx][0] if images else None)
        _voice_panel(f"EX-{idx + 1:03d}" if images else None)

        # ── ENHANCEMENT ───────────────────────────────────────────────────────
        st.markdown(HR + "\n\n#### ⚙ ENHANCEMENT", unsafe_allow_html=True)
        st.slider("Contrast",   0.5, 3.0, key="ed_contrast")
        st.slider("Brightness", -100, 100, key="ed_brightness")
        st.checkbox("Histogram Equalization", key="ed_hist")
        st.checkbox("Sharpen Image", key="ed_sharpen")

        # ── NOISE REDUCTION ───────────────────────────────────────────────────
        st.markdown(HR + "\n\n#### 🌫 NOISE REDUCTION", unsafe_allow_html=True)
        st.slider("Kernel Size", 3, 31, step=2, key="ed_kernel")
        st.checkbox("Gaussian Blur", key="ed_gauss")
        st.checkbox("Median Filter", key="ed_median")

        # ── EDGE DETECTION ────────────────────────────────────────────────────
        st.markdown(HR + "\n\n#### 🔎 EDGE DETECTION", unsafe_allow_html=True)
        st.selectbox("Detection Method", EDGE_MODES, key="ed_edge")
        st.slider("Canny Threshold 1", 0, 255, key="ed_t1")
        st.slider("Canny Threshold 2", 0, 255, key="ed_t2")
        st.slider("Min Contour Area",  50, 5000, key="ed_minarea")
        st.slider("Threshold Value",   0, 255, key="ed_thresh")

        # ── BLOOD / STAIN DETECTION ───────────────────────────────────────────
        st.markdown(HR + "\n\n#### 🩸 STAIN DETECTION", unsafe_allow_html=True)
        st.checkbox("Detect Blood Stains (trained model M2)", key="an_m2")
        st.markdown(NOTE.format("Runs on the original image; edits do not change it"), unsafe_allow_html=True)
        st.checkbox("Compare: HSV Colour Method (on edited image)", key="ed_hsv")
        st.checkbox("Slider Range Only", key="ed_slider_only")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("🩸 FRESH"):
                st.session_state.update(h_min=0, h_max=10, s_min=150, s_max=255, v_min=80, v_max=200)
        with col_b:
            if st.button("🩸 DRIED"):
                st.session_state.update(h_min=0, h_max=15, s_min=60, s_max=180, v_min=20, v_max=100)
        with col_c:
            if st.button("↺ HSV"):
                st.session_state.update({k: EDIT_DEFAULTS[k] for k in HSV_KEYS})

        st.slider("Hue Min",        0, 179, key="h_min")
        st.slider("Hue Max",        0, 179, key="h_max")
        st.slider("Saturation Min", 0, 255, key="s_min")
        st.slider("Saturation Max", 0, 255, key="s_max")
        st.slider("Value Min",      0, 255, key="v_min")
        st.slider("Value Max",      0, 255, key="v_max")

        # ── FACE DETECTION ────────────────────────────────────────────────────
        st.markdown(HR + "\n\n#### 👤 FACE DETECTION", unsafe_allow_html=True)
        st.checkbox("Detect Faces / Persons + Posture", key="an_faces")
        st.markdown(NOTE.format("YuNet faces, checked against the pose model's head keypoints (M5); every person "
                                "found from the body by M5, with a posture each" + _m6_note()), unsafe_allow_html=True)

        # ── AI ANALYSIS ───────────────────────────────────────────────────────
        st.markdown(HR + "\n\n#### 🧠 AI ANALYSIS", unsafe_allow_html=True)
        st.checkbox("Scene Category (M3)", key="an_event")
        st.checkbox("Tampering Check (M4)", key="an_integ")
        st.checkbox("Weapon Proximity (rule-based, experimental)", key="an_weapon")
        eng = narrative.engine()
        fast = eng.startswith("Ollama")
        if "an_nlp" not in st.session_state:
            st.session_state["an_nlp"] = st.session_state.get("_toggles", {}).get("an_nlp", fast and narrative.available())
        use_nlp = st.checkbox("Write Report Narrative with M7", key="an_nlp")
        st.markdown(NOTE.format(f"M7 engine: {eng}, about {'20 s' if fast else '1.5 min'} per image when the report "
                                f"is generated. Off: template sentences."), unsafe_allow_html=True)

        # ── RESET ─────────────────────────────────────────────────────────────
        st.markdown(HR, unsafe_allow_html=True)
        if st.button("🔄 RESET ALL"):
            st.session_state.clear()
            st.rerun()

    _save_settings(images[idx][0] if images else None)

    # ═════════════════════════════════════════════════════════════════════════
    # MAIN CONTENT
    # ═════════════════════════════════════════════════════════════════════════
    if st.session_state.get("_skipped"):
        st.warning("Skipped (not an image): " + ", ".join(st.session_state["_skipped"]))
    if not images:
        st.markdown("""
        <div style='text-align:center;margin-top:80px;padding:60px;'>
            <div style='font-size:64px;margin-bottom:20px;
                        filter:drop-shadow(0 0 20px rgba(139,0,0,0.5));'>🗂</div>
            <p style='font-family:"Courier New",monospace;font-size:15px;letter-spacing:4px;
                      color:#CC0000;text-transform:uppercase;'>
                AWAITING EVIDENCE UPLOAD
            </p>
            <p style='font-family:"Courier New",monospace;font-size:12px;color:white;margin-top:8px;'>
                Upload a crime scene image (or several, or a zipped case folder) from the sidebar panel to begin analysis
            </p>
            <div style='border:4px dashed rgba(139,0,0,0.3);padding:20px 40px;
                        display:inline-block;margin-top:24px;
                        font-family:"Courier New",monospace;font-size:11px;color:white;'>
                ACCEPTED FORMATS: JPG &nbsp;•&nbsp; PNG &nbsp;•&nbsp; WEBP &nbsp;•&nbsp; AVIF &nbsp;•&nbsp; BMP &nbsp;•&nbsp; TIFF &nbsp;•&nbsp; ZIP
            </div>
        </div>
        """, unsafe_allow_html=True)
        return

    if len(images) > 1:
        _strip(images, idx)

    # ── Settings of the image in view ─────────────────────────────────────────
    v = st.session_state
    s = _settings(_edits_of(images[idx][0]))
    enhance, edge_mode = s["enhance"], s["edge"]
    use_m2, enable_color, apply_face, use_weapon = v["an_m2"], v["ed_hsv"], v["an_faces"], v["an_weapon"]
    cache = st.session_state.setdefault("_model_cache", {})
    name, data = images[idx]

    from tracelens.case import new_case
    case = new_case()
    with st.spinner("Running the selected models (the first run of each model loads it)…"):
        ex = examine(case, name, data, s, cache)
    ex["id"] = f"EX-{idx + 1:03d}"
    h, w = ex["_bgr"].shape[:2]

    # Evidence header bar
    st.markdown(f"""
    <div style='background:#0d0d0d;border:1px solid #222;border-left:4px solid #CC0000;
                padding:12px 24px;margin:16px 0;'>
        <p style='font-family:"Courier New",monospace;font-size:11px;letter-spacing:3px;
                  color:#FFD700;margin:0;'>
            📋 EVIDENCE FILE: {html.escape(name).upper()}{f" &nbsp;({idx + 1} OF {len(images)})" if len(images) > 1 else ""}
        </p>
        <p style='font-family:"Courier New",monospace;font-size:10px;color:#555;margin:4px 0 0;'>
            {w}×{h} px &nbsp;|&nbsp; SHA-256 {ex['sha256'][:16]}… &nbsp;|&nbsp;
            {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} &nbsp;|&nbsp; STATUS: ACTIVE
        </p>
    </div>
    """, unsafe_allow_html=True)

    fields, notes = _case_form()
    _dictated_list()
    st.markdown("<hr style='border:1px solid #1a1a1a;margin:32px 0;'>", unsafe_allow_html=True)

    # ── Display results ───────────────────────────────────────────────────────
    st.markdown(LABEL.format("Analysis output"), unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        _show("🖼 ORIGINAL EVIDENCE", ex["_bgr"])
    with col2:
        _show("🔬 ANALYZED OUTPUT", overlay(ex))
    legend = [t for on, t in ((use_m2, "red tint = M2 stain pixels"), (enable_color, "yellow outline = HSV regions"),
                              (apply_face, "green = face, blue = person, grey = rejected face candidate"),
                              (use_weapon, "orange = elongated object (rule)")) if on]
    if legend or enhance or edge_mode != "None":
        base = f"{edge_mode} view" if edge_mode != "None" else ("edited copy" if enhance else "original")
        st.markdown(NOTE.format(f"Shown on the {base}. " + " · ".join(legend)), unsafe_allow_html=True)

    views = []
    m2 = ex["modules"].get("stains", {}).get("_mask")
    if m2 is not None:
        views.append(("🩸 STAIN MASK — M2 MODEL (ORIGINAL)", m2 * 255))
    hm = ex["modules"].get("stains_hsv", {}).get("_mask")
    if hm is not None:
        views.append(("🎨 STAIN MASK — HSV (EDITED IMAGE)", hm))
    from tracelens.report import _heat_view
    heat = _heat_view(ex)
    if heat is not None:
        views.append(("🧪 TAMPERING HEATMAP (M4)", heat))
    if views:
        st.markdown("<hr style='border:1px solid #1a1a1a;margin:24px 0;'>", unsafe_allow_html=True)
        for col, (title, img) in zip(st.columns(len(views)), views):
            with col:
                _show(title, img)

    # ── Findings log ──────────────────────────────────────────────────────────
    st.markdown("<hr style='border:1px solid #1a1a1a;margin:32px 0;'>", unsafe_allow_html=True)
    st.markdown(LABEL.format("Findings log"), unsafe_allow_html=True)
    lines = [(True, f"Edit applied (viewing copy and HSV only): {step}"
                    + (" " + ", ".join(f"{k}={v}" for k, v in p.items()) if p else "")) for step, p in enhance]
    lines += findings(ex)
    if lines:
        st.markdown(f"<div class='case-form'>{_findings_html(lines)}</div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='case-form'><p style='font-family:\"Courier New\",monospace;font-size:12px;"
                    "color:#666;'>No techniques applied yet — enable modules from the sidebar.</p></div>",
                    unsafe_allow_html=True)

    # ── Report generation ─────────────────────────────────────────────────────
    st.markdown("<hr style='border:1px solid #1a1a1a;margin:32px 0;'>", unsafe_allow_html=True)
    if len(images) > 1:
        st.markdown(NOTE.format(f"The report covers all {len(images)} images, each with its own edits."),
                    unsafe_allow_html=True)
    if st.button("📄 GENERATE FORENSIC REPORT", key="gen_report_btn") or st.session_state.pop("_voice_generate", False):
        _generate(images, fields, notes, use_nlp, narrative, cache)
        st.session_state.navigate("Report")
