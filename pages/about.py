import streamlit as st
from theme import inject_theme, tape_divider, section_header

# (avatar, name, role, deep learning version, original classical version)
MEMBERS = [
    ("🔍", "Zoya Azad", "Lead Developer & Integration",
     "Trained the blood-stain segmentation (M2), scene category (M3) and tampering detection (M4) models. Integrated "
     "every module into the app, wrote the cross-checks between modules and the 15-section forensic report.",
     "Built the core analysis pipeline and the multi-method face detection and blood stain segmentation."),
    ("🧬", "Hafsa Choudary", "Persons, Posture & Face Detection",
     "Built posture reading for every person from body keypoints (M5), which also confirms the face boxes, and "
     "benchmarked the face detectors on WIDER FACE to choose and measure the one the app uses (M6).",
     "Implemented the enhancement, noise reduction and edge detection modules and researched HSV colour ranges "
     "for stain classification."),
    ("⚙", "Aly Ansar", "Language & Speech Models",
     "Fine-tuned Qwen3-1.7B with LoRA to write the report's narrative findings, with a faithfulness check (M7), and "
     "built voice commands and dictated notes with Whisper, evaluated on our own recordings (M8).",
     "Developed the YuNet face detection integration, the first PDF report generator and the multi-range blood "
     "detection refinements."),
]

# (module, task, model, measured result, owner)
MODULES = [
    ("M2", "Blood / stain segmentation", "YOLO26s-seg, fine-tuned", "Dice 0.76 on 354 test images (old HSV method: 0.13)", "Zoya"),
    ("M3", "Scene category", "DINOv3 ViT-S/16 (frozen) + linear head", "61% video accuracy, 5-fold CV (most frequent class: 43%)", "Zoya"),
    ("M4", "Tampering detection + heatmap", "ConvNeXt-T + FPN decoder", "AUC 0.74 on Columbia (unseen data)", "Zoya"),
    ("M5", "Persons and posture", "YOLO26m-pose + keypoint rules", "75% posture accuracy (old face-position rule: 48%)", "Hafsa"),
    ("M6", "Face detection benchmark", "YuNet vs OpenCV DNN and Haar", "86.5% of WIDER FACE faces of 20 px or more found", "Hafsa"),
    ("M7", "Narrative report sentences", "Qwen3-1.7B + LoRA, 8-bit GGUF in Ollama", "ROUGE-L 0.74, BLEU 61 (template: 0.48, 23.6)", "Aly"),
    ("M8", "Voice commands and notes", "Whisper small + fuzzy command matching", "3.3% word error rate; 85–100% command accuracy", "Aly"),
    ("—", "App, cross-checks, report", "Streamlit, ReportLab", "15-section PDF with every model's measured error rates", "Zoya"),
]

TECH = ["Python 3.12", "PyTorch", "Ultralytics YOLO26", "timm", "DINOv3", "ConvNeXt-T", "scikit-learn",
        "Hugging Face Transformers", "PEFT / LoRA", "Qwen3-1.7B", "Ollama (GGUF)", "faster-whisper", "RapidFuzz",
        "OpenCV 4.x", "YuNet", "Streamlit", "ReportLab", "NumPy", "Pillow", "Google Colab",
        "Haar Cascades", "HSV Colour Space", "Canny / Sobel"]


def _member_card(m, i):
    avatar, name, role, now, before = m
    now_html = (f"<p style='margin-bottom:12px;'>{now}</p>" if now else "")
    return f"""
        <div class="member-card">
            <div class="member-avatar">{avatar}</div>
            <div class="member-id">AGENT // {i:03d}</div>
            <div class="member-name">{name}</div>
            <div class="member-role">{role}</div>
            <div class="member-desc">{now_html}<p style="color:var(--text-dim);font-size:11px;">
                <span style="color:var(--blood-bright);">Original version:</span> {before}</p></div>
        </div>"""


def render():
    inject_theme("About")

    st.markdown("""
    <style>
    .about-hero {
        padding: 60px 40px 40px;
        text-align: center;
        border-bottom: 1px solid #1a1a1a;
    }
    .member-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 1px;
        background: #1a1a1a;
        margin: 40px 0;
    }
    .member-card {
        background: var(--bg2);
        padding: 40px 28px;
        text-align: center;
        position: relative;
        overflow: hidden;
        transition: background 0.3s;
    }
    .member-card:hover { background: rgba(139,0,0,0.06); }
    .member-card::after {
        content: '';
        position: absolute;
        bottom: 0; left: 0; right: 0;
        height: 2px;
        background: linear-gradient(90deg, transparent, var(--blood), transparent);
    }
    .member-avatar {
        width: 80px; height: 80px;
        border-radius: 0;
        border: 2px solid var(--blood);
        background: #1a1a1a;
        margin: 0 auto 20px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 32px;
        position: relative;
    }
    .member-avatar::before {
        content: '';
        position: absolute;
        inset: -4px;
        border: 1px solid rgba(139,0,0,0.3);
    }
    .member-id {
        font-family: var(--font-mono);
        font-size: 9px;
        letter-spacing: 3px;
        color: var(--blood-bright);
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .member-name {
        font-family: var(--font-head);
        font-size: 18px;
        color: var(--gold);
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }
    .member-role {
        font-family: var(--font-mono);
        font-size: 11px;
        color: var(--text-dim);
        letter-spacing: 1px;
        margin-bottom: 16px;
    }
    .member-desc {
        font-family: var(--font-mono);
        font-size: 12px;
        color: var(--text);
        line-height: 1.7;
    }
    .mission-block {
        background: #080808;
        border: 1px solid #1a1a1a;
        border-left: 4px solid var(--blood);
        padding: 40px;
        margin: 40px 0;
        position: relative;
    }
    .mission-block::before {
        content: '// MISSION STATEMENT';
        position: absolute;
        top: -10px;
        left: 20px;
        background: #080808;
        padding: 0 10px;
        font-family: var(--font-mono);
        font-size: 10px;
        color: var(--blood-bright);
        letter-spacing: 2px;
    }
    .module-table {
        width: 100%;
        border-collapse: collapse;
        margin: 24px 0 40px;
        background: var(--bg2);
        border: 1px solid #1a1a1a;
        font-family: var(--font-mono);
        font-size: 12px;
        color: var(--text);
    }
    .module-table th {
        text-align: left;
        font-size: 10px;
        letter-spacing: 2px;
        color: var(--blood-bright);
        text-transform: uppercase;
        border-bottom: 1px solid var(--blood);
        padding: 10px 12px;
    }
    .module-table td {
        border-bottom: 1px solid #1a1a1a;
        padding: 10px 12px;
        vertical-align: top;
        line-height: 1.6;
    }
    .module-table td:first-child { color: var(--gold); font-weight: bold; }
    .module-table tr:hover td { background: rgba(139,0,0,0.05); }
    .tech-tag {
        display: inline-block;
        border: 1px solid #333;
        padding: 4px 12px;
        font-family: var(--font-mono);
        font-size: 10px;
        color: var(--text-dim);
        letter-spacing: 1px;
        margin: 4px;
        background: #0d0d0d;
    }
    .tech-tag:hover { border-color: var(--blood); color: var(--blood-bright); }
    </style>

    <!-- Hero -->
    <div class="about-hero">
        <p style="font-family:var(--font-mono);font-size:10px;letter-spacing:4px;color:var(--blood-bright);margin-bottom:12px;">
            [ CASE FILE // TEAM DOSSIER ]
        </p>
        <h1 style="font-family:var(--font-horror);font-size:56px;color:#fff;margin-bottom:12px;text-shadow:0 0 30px rgba(204,0,0,0.4);">
            The Investigators
        </h1>
        <p style="font-family:var(--font-type);font-size:15px;color:#c8c8c8;letter-spacing:2px;max-width:640px;margin:0 auto;">
            A team of three students who built TraceLens twice: first with classical image processing,
            then with trained deep learning models for vision, language and speech.
        </p>
    </div>

    <div style="padding: 0 40px;">
    """, unsafe_allow_html=True)

    tape_divider()

    st.markdown(f"""
        <!-- Team -->
        <div class="member-grid">{"".join(_member_card(m, i) for i, m in enumerate(MEMBERS, 1))}</div>

        <!-- Mission -->
        <div class="mission-block">
            <p style="font-family:var(--font-type);font-size:16px;color:var(--text);line-height:1.9;">
                TraceLens began as a <span style="color:var(--gold)">Digital Image Processing</span> project: HSV colour
                rules for blood, Haar cascades for faces, Canny and Sobel for edges. It now uses
                <span style="color:var(--gold)">trained deep learning models</span> for blood stains, persons and
                posture, scene category and image tampering, a fine-tuned language model that writes the report's
                findings, and speech recognition for voice commands and dictated notes. The classical methods remain
                as clearly labelled baselines and as tools for viewing images.
            </p>
            <p style="font-family:var(--font-type);font-size:16px;color:var(--text);line-height:1.9;margin-top:20px;">
                Every analysis produces a <span style="color:var(--gold)">15-section forensic PDF report</span> that
                keeps observation separate from interpretation, records the original image's hash and every edit,
                and states each model's measured error rates. TraceLens is an academic prototype: its output is not
                evidence, and every finding needs review by a qualified examiner.
            </p>
        </div>
    """, unsafe_allow_html=True)

    tape_divider()

    rows = "".join(f"<tr><td>{m}</td><td>{task}</td><td>{model}</td><td>{res}</td><td>{who}</td></tr>"
                   for m, task, model, res, who in MODULES)
    st.markdown(f"""
        <div style="padding:40px 0 0;">
            <p style="font-family:var(--font-mono);font-size:13px;letter-spacing:4px;color:white;text-align:center;">
                [ MODULES AND WORK DIVISION ]
            </p>
            <table class="module-table">
                <tr><th>Module</th><th>Task</th><th>Model</th><th>Measured result</th><th>Built by</th></tr>
                {rows}
            </table>
        </div>
    """, unsafe_allow_html=True)

    tape_divider()

    st.markdown(f"""
        <!-- Tech stack -->
        <div style="text-align:center;padding:40px 0;">
            <p style="font-family:var(--font-mono);font-size:13px;letter-spacing:4px;color:white;margin-bottom:20px;">
                [ TECHNOLOGY STACK ]
            </p>
            <div>{"".join(f'<span class="tech-tag">{t}</span>' for t in TECH)}</div>
        </div>
    """, unsafe_allow_html=True)
