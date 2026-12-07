import streamlit as st
from theme import inject_theme, tape_divider

G = "<strong style='color:var(--gold)'>{}</strong>"


def _card(n, tag, title, items):
    lis = "".join(f"<li>{i}</li>" for i in items)
    return (f"<div class='step-card'><div class='step-number'>{n:02d}</div><div class='step-tag'>{tag}</div>"
            f"<div class='step-title'>{title}</div><div class='step-desc'><ul>{lis}</ul></div></div>")


STEPS = [
    ("Step One", "📁 Upload Evidence", [
        f"Open {G.format('Analyze')} and use the upload area in the sidebar",
        "Upload one image, several images, or a .zip of a case folder",
        "JPG, PNG, WEBP, AVIF, BMP and TIFF; files are recognised by their content, not their extension",
        "Each image becomes an exhibit (EX-001, EX-002 …) and its SHA-256 hash is recorded",
    ]),
    ("Step Two", "🖼 Pick an Exhibit", [
        f"With several images, choose one under {G.format('Exhibit in View')} or click its thumbnail",
        "Each image keeps its own edits",
        "The findings panel lists what every switched-on module found for this image",
        "Model results are cached, so moving a slider does not re-run the models",
    ]),
    ("Step Three", "⚙ Edit for Viewing", [
        f"{G.format('Enhancement')}: contrast, brightness, histogram equalisation, sharpening",
        f"{G.format('Noise Reduction')}: Gaussian blur or median filter (keep the kernel small)",
        f"{G.format('Edge Detection')}: Canny, Sobel and contour views",
        "Edits are for viewing only: the trained models always analyse the original, and every edit is logged",
    ]),
    ("Step Four", "🩸 Blood Stains (M2)", [
        f"Tick {G.format('Detect Blood Stains')}: a fine-tuned YOLO26 segmentation model outlines stains",
        "Regions with almost no colour (for example cracked glass) are rejected and shown as rejected",
        f"{G.format('Compare: HSV Colour Method')} shows the old rule-based method on your edited image",
        "FRESH / DRIED presets and the HSV sliders affect only that comparison",
    ]),
    ("Step Five", "👤 Faces, Persons and Posture (M5, M6)", [
        f"Tick {G.format('Detect Faces / Persons + Posture')}",
        "M5 finds every person from body keypoints and reads a posture for each: standing, seated or lying",
        "YuNet face boxes are kept only if M5 places a head keypoint inside, or the detector is very confident",
        "M6 measured YuNet against two other detectors on WIDER FACE; its result is shown under the switch",
    ]),
    ("Step Six", "🧠 Scene and Tampering (M3, M4)", [
        f"{G.format('Scene Category (M3)')}: arson, assault, normal, robbery or shooting, with a confidence",
        f"{G.format('Tampering Check (M4)')}: a score and a heatmap of regions that may be pasted or copied",
        f"{G.format('Weapon Proximity')} is an old fixed rule with no trained model: experimental only",
        "Images above 13 MP are not assessed by M4, and the report says so",
    ]),
    ("Step Seven", "🎙 Voice (M8)", [
        f"Choose {G.format('Command')} or {G.format('Dictate note')}, then record or upload a clip",
        "Commands: detect stains, detect faces, classify scene, check tampering, enhance image, generate report, add note",
        f"You always see the transcript first; a command runs only when you press {G.format('RUN')}",
        "A dictated note can be corrected before you add it; the report says whether it was corrected",
    ]),
    ("Step Eight", "📄 Generate the Report", [
        "Fill in the case form (all fields optional) and any examiner notes",
        f"{G.format('Write Report Narrative with M7')} adds sentences written by the fine-tuned language model",
        f"Press {G.format('GENERATE FORENSIC REPORT')}; it covers every uploaded image with its own edits",
        "Download the 15-section PDF and a JSON file of all results from the Report page",
    ]),
]

TIPS = [
    ("tip", "Edits never change the analysis:", "Every trained model reads the original upload. Use the edits to "
     "see detail on dark or blurry images; they appear in the report's processing log, not in the findings."),
    ("tip", "Rejected candidates are shown, never hidden:", "Face boxes without a head keypoint and colourless stain "
     "regions are listed as rejected, so an examiner can overrule the cross-check."),
    ("tip", "Narrative speed:", "With Ollama running, M7 takes about 20 s per image; without it, PyTorch takes about "
     "1.5 min. If M7 is off or unavailable, the report uses template sentences. M7 sentences that add a word, "
     "number or claim not in the detections are replaced by template sentences."),
    ("tip", "Whole case folders without the UI:", "<span style='color:var(--gold);background:#0d0d0d;padding:2px 6px;border:1px solid #333;'>"
     "python run_case.py &lt;image | folder | zip&gt; --examiner \"Name\" --out out [--nlp]</span> "
     "writes the same PDF and JSON."),
    ("warn", "Not evidence:", "TraceLens is an academic prototype. Wording such as 'consistent with' describes model "
     "output only; every finding needs review by a qualified examiner."),
    ("warn", "Limitations:", "No public dataset of real crime-scene photographs exists, so each model was trained on "
     "public data for its own task. M3 learned from surveillance video and is a weak indication on still photos; "
     "M4 is confident on only a minority of edited images. Measured error rates are in report sections 12 and 13."),
]


def render():
    inject_theme("Guide")

    st.markdown("""
    <style>
    .guide-hero {
        padding: 60px 40px 20px;
        border-bottom: 1px solid #1a1a1a;
    }
    .step-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 1px;
        background: #1a1a1a;
        margin: 32px 0;
    }
    .step-card {
        background: var(--bg2);
        padding: 32px 28px;
        position: relative;
        transition: background 0.3s;
    }
    .step-card:hover { background: rgba(139,0,0,0.05); }
    .step-number {
        font-family: var(--font-horror);
        font-size: 64px;
        color: rgba(139,0,0,0.6);
        position: absolute;
        top: 12px; right: 20px;
        line-height: 1;
    }
    .step-tag {
        font-family: var(--font-mono);
        font-size: 9px;
        letter-spacing: 3px;
        color: var(--blood-bright);
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .step-title {
        font-family: var(--font-head);
        font-size: 16px;
        letter-spacing: 2px;
        color: var(--gold);
        text-transform: uppercase;
        margin-bottom: 12px;
        padding-right: 70px;
    }
    .step-desc {
        font-family: var(--font-mono);
        font-size: 12px;
        color: var(--text);
        line-height: 1.8;
    }
    .step-desc li {
        margin-bottom: 6px;
        padding-left: 8px;
        border-left: 2px solid #2a2a2a;
        list-style: none;
    }
    .tip-box {
        background: rgba(255,215,0,0.03);
        border: 1px solid rgba(255,215,0,0.15);
        border-left: 3px solid var(--gold);
        padding: 16px 20px;
        margin: 12px 0;
        font-family: var(--font-mono);
        font-size: 12px;
        color: #c8c8c8;
        line-height: 1.7;
    }
    .tip-box strong { color: var(--gold); }
    .warn-box {
        background: rgba(139,0,0,0.05);
        border: 1px solid rgba(139,0,0,0.3);
        border-left: 3px solid var(--blood-bright);
        padding: 16px 20px;
        margin: 12px 0;
        font-family: var(--font-mono);
        font-size: 12px;
        color:#c8c8c8;
        line-height: 1.7;
    }
    </style>

    <div class="guide-hero">
        <p style="font-family:var(--font-mono);font-size:10px;letter-spacing:4px;color:var(--blood-bright);margin-bottom:12px;">
            [ FIELD MANUAL // INVESTIGATOR GUIDE ]
        </p>
        <h1 style="font-family:var(--font-horror);font-size:52px;color:#fff;margin-bottom:12px;text-shadow:0 0 20px rgba(204,0,0,0.3);">
            How To Use TraceLens
        </h1>
        <p style="font-family:var(--font-type);font-size:15px;color:#c8c8c8;max-width:680px;line-height:1.8;letter-spacing:1px;">
            Upload one image, several, or a zipped case folder. Edit images for viewing, switch on the trained models,
            dictate notes by voice, and generate a 15-section PDF report. The models always read the original image,
            so you can switch them on in any order.
        </p>
    </div>

    """, unsafe_allow_html=True)

    tape_divider()

    # one markdown call, so the cards sit inside the grid
    st.markdown("<div style='padding:0 40px;'><div class='step-grid'>"
                + "".join(_card(n, tag, title, items) for n, (tag, title, items) in enumerate(STEPS, 1))
                + "</div></div>", unsafe_allow_html=True)
    tape_divider()

    boxes = "".join(f"<div class='{kind}-box'><strong>{head}</strong> {text}</div>" for kind, head, text in TIPS)
    st.markdown(f"""
    <div style="padding:0 40px;">
        <div style="margin:32px 0;">
            <p style="font-family:var(--font-head);font-size:14px;letter-spacing:3px;color:var(--gold);text-transform:uppercase;margin-bottom:16px;">
                ⚡ Tips and Limitations
            </p>
            {boxes}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("START ANALYZING →", key="guide_analyze", use_container_width=True):
            st.session_state.current_page = "Analyze"
            st.session_state["sidebar_expanded"] = True
            st.rerun()
