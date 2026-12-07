# TraceLens 🔍
### Forensic image analysis with trained deep learning models

TraceLens examines crime-scene photographs. You upload one image, several, or a zipped case folder. You can edit the
images for viewing, run trained models for blood stains, faces and posture, scene type and image tampering, dictate
notes by voice, and generate a 15-section PDF report that states every model's measured error rates.

It started as a classical image-processing project (HSV colour rules, Haar cascades). The deep learning modules now do
the detection, and the old methods remain as clearly labelled baselines.

> **Academic prototype.** Its output is not forensic evidence. Every finding needs review by a qualified examiner,
> and the report says so.

---

## What it does

| | Module | Model | Measured result |
|---|---|---|---|
| **M2** | Blood / stain segmentation | YOLO26s-seg, fine-tuned | Dice 0.76 on 354 test images (the old HSV method scores 0.13) |
| **M3** | Scene category | DINOv3 ViT-S/16 (frozen) + linear head | 61% video accuracy, 5-fold CV (most frequent class: 43%) |
| **M4** | Tampering detection + heatmap | ConvNeXt-T + FPN decoder | AUC 0.74 on Columbia (unseen); decision threshold chosen on validation |
| **M5** | Persons and posture | YOLO26m-pose (pretrained) + keypoint rules | 75% posture accuracy (old face-position rule: 48%) |
| **M6** | Face detection benchmark | YuNet (pretrained, as in the app) vs OpenCV DNN and Haar | Finds 86.5% of WIDER FACE faces ≥ 20 px (OpenCV DNN: 24.7%, Haar: 35.1%); 74% of its boxes are correct |
| **M7** | Narrative report sentences | Qwen3-1.7B + LoRA, run as 8-bit GGUF in Ollama | ROUGE-L 0.74, BLEU 61 (template: 0.48, 23.6) |
| **M8** | Voice commands and dictated notes | Whisper small + fuzzy command matching | 3.3% word error rate (clean); 85–100% command accuracy on our recordings |

Full numbers, datasets and limitations are in `metrics/*.json` and appear in sections 12 and 13 of every report.

**Cross-checks between modules**
- A face box is kept only if M5 places a head keypoint inside it, or if the face detector is very confident.
- A stain region is rejected if it has almost no colour, for example cracked glass.
- A tilted face is searched for again with the image turned in 30-degree steps.

Rejected candidates are shown, never hidden.

**Rules for the report wording**
- Observation is kept separate from interpretation.
- Hedged wording such as "consistent with" is used, never a verdict.
- The original image is never changed, and its SHA-256 hash is recorded.
- Every edit is logged.
- M7 sentences that add a word, number or claim not in the detections are replaced by template sentences.

---

## Setup

Tested on Windows 10 with Python 3.12, CPU only (Intel i5-4300U, 12 GB RAM). A GPU is not needed.

### 1. Get the code
```bash
git clone https://github.com/ZoyaAzad/crime-scene-analyzer.git
cd crime-scene-analyzer
git checkout integration
```

### 2. Python environment
```bash
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate      # macOS / Linux
pip install -r requirements.txt
```
On Windows, PyTorch also needs the **Microsoft Visual C++ Redistributable (x64)**:
https://aka.ms/vs/17/release/vc_redist.x64.exe. Without it, importing torch fails with a DLL error.

`requirements-dev.txt` contains the extra packages the notebooks and evaluation scripts need. The app doesn't need them.

### 3. Model weights (not in git; shared on Google Drive)
Download the `TraceLens/app_weights` folder from the team's Drive (link: _ask a team member_) and put the files here:

```
models/
├── blood_seg_best.pt                  M2, 23 MB
├── tamper_seg.pt                      M4, 112 MB
├── m7_qwen3_1.7b_lora_q8_0.gguf       M7 for Ollama, 1.8 GB
├── m7_adapter/                        M7 LoRA adapter, whole folder (6 files)
├── event_classifier_frozen.joblib     M3, already in git
└── classes.json                       already in git
```

`CHECKSUMS.txt` in the Drive folder lists the MD5 of each file. On Windows you can check a file with
`certutil -hashfile models\tamper_seg.pt MD5`.

These download by themselves on first use, so you need internet the first time:
- the YOLO26 pose weights (M5);
- the DINOv3 backbone (M3);
- Whisper small (M8, about 0.5 GB);
- the Qwen3-1.7B base model, but only if Ollama is not used (about 3.4 GB).

### 4. Ollama for the report narrative (M7)
1. Install Ollama from https://ollama.com/download. No account is needed.
2. From the project folder, register the model once:
   ```bash
   ollama create tracelens-m7 -f tools/m7.Modelfile
   ```
   If `ollama` is not recognised, open a new terminal, or use the full path:
   `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`.
3. Ollama runs in the background after installation. The sidebar shows "M7 engine: Ollama, 8-bit GGUF" when the app
   can reach it.

Without Ollama, M7 falls back to PyTorch, which is about five times slower on a CPU and needs about 4 GB of memory.
If that fails too, the report uses template sentences. The report never depends on M7.

### 5. Run
```bash
streamlit run app.py
```
Your browser opens at http://localhost:8501. Go to **Analyze**.

---

## Using it

1. **Upload** one or more images, or a `.zip` of a case folder, from the sidebar. JPG, PNG, WEBP, AVIF, BMP and TIFF
   are accepted. Files are recognised by their content, not their extension.
2. **Pick an exhibit** from the thumbnails. Each image keeps its own edits.
3. **Edit for viewing:** contrast, histogram equalisation, sharpening, blur and edge views. The trained models always
   analyse the *original*. Only the HSV comparison uses your edited copy.
4. **Switch on detections:** blood stains (M2), faces and persons with posture (M5), scene category (M3), tampering
   check (M4), and weapon proximity (an old rule-based method, marked experimental).
5. **Voice (M8):** say a command ("detect stains", "generate report"…) or dictate a note. You always see the transcript
   first. Commands run only when you press RUN, and notes can be corrected before you add them.
6. **Fill in the case form** and press **GENERATE FORENSIC REPORT**. You get a PDF and a JSON file of all results.

### Command line
```bash
python run_case.py <image | folder | zip> --examiner "Name" --notes "..." --out out [--nlp]
```
This writes the PDF and JSON report for a whole folder without the UI. `--nlp` adds M7 sentences.

### Speed on a laptop CPU
- About 3–10 s per image for M2, M3, M5 and faces.
- M4 takes about 3 s per megapixel. Images above 13 MP are skipped and reported as not assessed.
- M7 takes about 10 s per group of three facts.
- Whisper takes about 10 s per voice clip, mainly because Whisper always processes a 30-second window.

Each model loads on first use, then stays in memory. Changing a slider does not re-run the models.

---

## Project layout

```
app.py                  Streamlit entry point and navigation
theme.py                page styling
pages/                  Home, About, Guide, Analyze, Report
tracelens/
  pipeline.py           runs registered modules on an image; module registry, result cache
  models.py             M2, M3, M4, M5 and the face / stain cross-checks
  legacy.py             old rule-based modules kept as baselines (HSV stains, Haar/YuNet faces)
  workbench.py          what the Analyze page does with one image (shared by page and report)
  narrative.py          M7: facts -> sentences, faithfulness check, Ollama / PyTorch / template
  voice.py              M8 in the app: transcript, command confirmation, dictated notes
  report.py             15-section PDF report
  case.py               case and exhibit records, hashes, EXIF, processing log
modules/                image-processing functions and the M5 / M8 model code
notebooks/              training and evaluation notebooks (Google Colab), one or more per module
metrics/                measured results used by the report; test_set_review.md reviews 19 staged photos
tools/                  M5 evaluation, M6 face benchmark, M7 GGUF evaluation, Ollama Modelfile
models/                 weights (see Setup, step 3)
assets/                 face-detector files
run_case.py             command-line version
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `DLL load failed` when torch loads | Install the Visual C++ Redistributable (Setup, step 2) |
| `open() got an unexpected keyword argument 'metadata_errors'` when transcribing | PyAV 19 is installed: `pip install "av<19"` |
| Sidebar says "M7 engine: PyTorch" | Ollama is not running or the model is not registered; see Setup, step 4 |
| Ctrl+C keeps printing "Stopping…" | A model is still running. Close the terminal, or in PowerShell: `Get-CimInstance Win32_Process \| Where-Object { $_.CommandLine -like '*streamlit*run*' } \| ForEach-Object { Stop-Process -Id $_.ProcessId -Force }` |
| scikit-learn version warning for the M3 head | Install the pinned version: `pip install scikit-learn==1.6.1` |
| Symlink warning from Hugging Face on Windows | Harmless; the models still download |

---

## Limitations

- No public dataset of real crime-scene photographs exists. Each model is trained on public data for its own task and
  checked on a small set of staged photos (`metrics/test_set_review.md`).
- M3 was trained on surveillance video of events in progress, so on still scene photos its category is a weak
  indication only.
- M6 measures face detection on WIDER FACE (crowds and events), not on crime scenes. YuNet misses about half of
  heavily occluded faces, and at the app's threshold about a quarter of its boxes match no annotated face, which is
  why faces are cross-checked against M5 head keypoints.
- M4 is confident on only a minority of edited images. Above or below its threshold is indicative, never proof.
- The weapon-proximity and stain-location outputs are old fixed rules with no trained model and no evaluation, and
  are reported as experimental.

## Licences

- WebNLG (M7 training data) is CC BY-NC 4.0: academic, non-commercial use only.
- Ultralytics YOLO is AGPL-3.0.
- WIDER FACE (M6 benchmark data, downloaded by `python -m tools.m6_download`) is for non-commercial research use.
- Each dataset's licence is recorded in its `metrics/*.json` file.

---

**TraceLens**: university deep learning project.
