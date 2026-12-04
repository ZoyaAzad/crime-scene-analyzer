# TraceLens 🔍
### Forensic Digital Crime Scene Analyzer

An advanced **Digital Image Processing (DIP)** application designed to automate forensic analysis of crime scene imagery. TraceLens leverages classical computer vision techniques to enhance low-quality captures and extract critical forensic markers such as biological stains, facial data, blood spatter patterns, injury regions, and weapon placement.

---

## 📸 Features

- 🔬 **Image Enhancement** — improve low-light and blurry evidence images
- 🧹 **Noise Reduction** — clean degraded images before analysis
- 🔴 **Blood Stain Detection** — HSV-based color segmentation to isolate stains
- 🩸 **Blood Spatter Analysis** — classify pattern type and estimate origin direction
- 🎯 **Injury Localization** — map stains to named body regions with severity ratings
- 🔫 **Weapon Proximity** — detect objects and measure distance from subject's hands
- 🧍 **Body Pose Inference** — infer posture and flag scene staging inconsistencies
- 🕵️ **Face Detection** — Haar Cascade classifiers for facial region identification
- 📄 **PDF Report Generation** — export a complete forensic report automatically

---

## ⚙️ Tech Stack

- **Language** — Python 3.8+
- **UI Framework** — Streamlit
- **Computer Vision** — OpenCV, NumPy
- **Report Generation** — ReportLab
- **Image Processing** — Pillow (PIL)

---

## 🚀 Installation & Setup

### Prerequisites
Make sure you have the following installed:
- Python 3.8 or higher
- pip

### Step 1 — Clone the repository
```bash
git clone 
cd TraceLens
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the app
```bash
streamlit run app.py
```

### Step 4 — Open in browser
Streamlit will automatically open it in your browser

---

## Model weights (not in git)
Download the shared folder: <DRIVE LINK>
Put the files like this in the project root:
- models/blood_seg_best.pt
- models/event_classifier_ft.pt
- models/tamper_seg.pt
- models/m7_adapter/   (unzip the folder; it contains adapter_config.json and the adapter weights)
(models/event_classifier_frozen.joblib and models/classes.json are already in the repository.)

First run downloads (needs internet): Qwen3-1.7B (about 4 GB), Whisper small (about 0.5 GB) or large-v3-turbo (about 1.6 GB), and the YOLO26 pose weights. Without a GPU the Qwen model is slow, so the report falls back to template sentences.

**TraceLens — Forensic Digital Crime Scene Analyzer** | DIP University Project
