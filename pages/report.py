import streamlit as st
from theme import inject_theme, tape_divider, section_header
from datetime import datetime


def render():
    inject_theme("Report")

    st.markdown("""
    <style>
    .report-meta-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 1px;
        background: #1a1a1a;
        margin: 20px 0;
    }
    .meta-cell {
        background: #0d0d0d;
        padding: 16px 20px;
    }
    .meta-label {
        font-family: var(--font-mono);
        font-size: 9px;
        letter-spacing: 3px;
        color: var(--blood-bright);
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .meta-value {
        font-family: var(--font-type);
        font-size: 14px;
        color: var(--text);
    }
    .findings-summary {
        background: #080808;
        border: 1px solid #1a1a1a;
        border-left: 3px solid var(--green);
        padding: 20px;
        margin: 16px 0;
    }
    </style>

    <div style="padding:40px 40px 20px;">
        <p style="font-family:var(--font-mono);font-size:10px;letter-spacing:4px;color:var(--blood-bright);margin-bottom:8px;">
            [ CASE REPORT // CLASSIFIED OUTPUT ]
        </p>
        <h1 style="font-family:var(--font-horror);font-size:48px;color:#fff;text-shadow:0 0 20px rgba(204,0,0,0.3);">
            Forensic Report
        </h1>
    </div>
    """, unsafe_allow_html=True)

    tape_divider()

    if st.session_state.get("tl_case") is not None:
        _render_case(st.session_state["tl_case"])
        return

    # No report yet
    st.markdown("""
    <div style='text-align:center;padding:60px;'>
        <p style='font-family:var(--font-head);font-size:14px;letter-spacing:4px;color:white;text-transform:uppercase;'>
            No analysis data found
        </p>
        <p style='font-family:var(--font-mono);font-size:12px;color:white;margin-top:8px;'>
            Upload an image on the Analyze page and press GENERATE FORENSIC REPORT.
        </p>
    </div>
    """, unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("GO TO ANALYZE →", key="report_goto_analyze", use_container_width=True):
            st.session_state.current_page = "Analyze"
            st.session_state["sidebar_expanded"] = True
            st.rerun()
    return


def _render_case(case):
    """Summary of the last report generated on the Analyze page, and its 15-section PDF."""
    import html
    from collections import Counter
    from tracelens.report import observations
    esc = lambda v: html.escape(str(v))
    steps = {l["step"]: l["params"] for l in case["log"]}
    tp, nar = steps.get("throughput", {}), steps.get("narrative (M7)")
    cells = [("Case ID", case["case_id"]), ("Examiner", case["examiner"]), ("Opened", case["created"]),
             ("Exhibits", len(case["exhibits"])),
             ("Model processing", f"{tp.get('seconds', '?')} s ({tp.get('seconds_per_image', '?')} s per image)"),
             ("Narrative (M7)", f"{nar['engine']}, {nar['seconds']} s" if nar else "template sentences")]
    from tracelens.case import CASE_FIELDS
    cells += [(CASE_FIELDS[k], v) for k, v in case.get("info", {}).items() if k != "scene_description"]
    section_header("🗂", "Case Metadata")
    st.markdown("<div class='report-meta-grid'>" + "".join(
        f"<div class='meta-cell'><div class='meta-label'>{esc(k)}</div><div class='meta-value'>{esc(v)}</div></div>"
        for k, v in cells) + "</div>", unsafe_allow_html=True)
    if case.get("info", {}).get("scene_description"):
        st.markdown(f"<div class='findings-summary'><div style='font-family:var(--font-mono);font-size:9px;"
                    f"letter-spacing:3px;color:var(--gold);margin-bottom:10px;'>SCENE DESCRIPTION</div>"
                    f"<p style='font-family:var(--font-type);font-size:14px;line-height:1.8;'>"
                    f"{esc(case['info']['scene_description'])}</p></div>", unsafe_allow_html=True)
    if case.get("notes"):
        st.markdown(f"<div class='findings-summary'><div style='font-family:var(--font-mono);font-size:9px;"
                    f"letter-spacing:3px;color:var(--gold);margin-bottom:10px;'>EXAMINER NOTES</div>"
                    f"<p style='font-family:var(--font-type);font-size:14px;line-height:1.8;'>{esc(case['notes'])}</p>"
                    f"</div>", unsafe_allow_html=True)
    if case.get("dictated_notes"):
        items = "".join(f"<p style='font-family:var(--font-type);font-size:14px;line-height:1.8;margin:0 0 6px;'>"
                        f"{esc(d['exhibit'] or 'Case')}: “{esc(d['text'])}”"
                        f"{' <i>(corrected by examiner)</i>' if d.get('corrected') else ''}</p>"
                        for d in case["dictated_notes"])
        st.markdown(f"<div class='findings-summary'><div style='font-family:var(--font-mono);font-size:9px;"
                    f"letter-spacing:3px;color:var(--gold);margin-bottom:10px;'>DICTATED NOTES (M8, WHISPER)</div>"
                    f"{items}</div>", unsafe_allow_html=True)
    tape_divider()

    section_header("📋", "Narrative Findings", "Generated from detections only · consistent-with wording · needs review")
    lines = ""
    for e in sorted(case["exhibits"], key=lambda e: -len(e["detections"])):
        lines += (f"<div style='font-family:var(--font-mono);font-size:12px;line-height:1.9;color:#00FF99;'>"
                  f"▶ {esc(e['id'])} · {esc(e['file'])}</div>")
        for t in e.get("narrative") or observations(e):
            lines += (f"<div style='font-family:var(--font-mono);font-size:12px;line-height:1.9;color:#aaa;"
                      f"padding-left:20px;'>└─ {esc(t)}</div>")
    kinds = Counter(d["type"] for e in case["exhibits"] for d in e["detections"])
    lines += (f"<div style='font-family:var(--font-mono);font-size:12px;line-height:1.9;color:var(--gold);margin-top:8px;'>"
              f"▶ Case totals: {esc(', '.join(f'{k}: {v}' for k, v in kinds.items()) or 'no detections')}</div>")
    st.markdown(f"<div class='findings-summary'>{lines}</div>", unsafe_allow_html=True)
    tape_divider()

    section_header("📄", "Download Report", "15 sections: exhibit register, integrity, evidence log, methods and error rates, chain of custody")
    c1, c2 = st.columns(2)
    with c1:
        st.download_button("⬇ DOWNLOAD FORENSIC REPORT (PDF)", st.session_state["tl_pdf"], f"{case['case_id']}.pdf",
                           "application/pdf", width="stretch")
    with c2:
        st.download_button("⬇ DOWNLOAD RESULTS (JSON)", st.session_state["tl_json"], f"{case['case_id']}.json",
                           "application/json", width="stretch")
    st.markdown("<p style='font-family:var(--font-mono);font-size:11px;color:#888;margin-top:12px;'>"
                "Academic prototype. The output is not forensic evidence and every finding needs human review.</p>",
                unsafe_allow_html=True)
