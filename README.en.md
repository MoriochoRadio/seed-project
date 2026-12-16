<img src="docs/readme/banner_en.png" width="100%" alt="SEED — normal-form rate on real videos from 0.5% to 16.3%, motility prediction error 6.90%p, first-author paper at KKITS 2026">

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-00FFFF) ![EfficientNet-B3](https://img.shields.io/badge/EfficientNet--B3-555555) ![Flask](https://img.shields.io/badge/Flask-000000?logo=flask&logoColor=white)

[한국어](README.md) | **English**

</div>

> [!IMPORTANT]
> This is a capstone project for academic purposes. It is not a medical device and does not replace diagnosis.

## At a glance

<table>
<tr><th width="130" align="left">Why</th><td>Sperm assessment varies between examiners and takes a long time. We set out to automate it with AI from a single video.</td></tr>
<tr><th align="left">Period · team</th><td>Mar – Jun 2026 (15 weeks) · team of 5 · Convergence Capstone Design I</td></tr>
<tr><th align="left">Tech stack</th><td>Python 3.10 · PyTorch · YOLO11 · ByteTrack · EfficientNet-B3 · Flask</td></tr>
<tr><th align="left">My role</th><td><b>Morphology analysis model · module integration (shared)</b><br>After the topic was set, I built an early version to test whether the whole flow worked, and shared it with the team</td></tr>
<tr><th align="left">Key results</th><td>The model was wrongly judging almost every sperm in real videos as abnormal. After the fix, the normal-form rate went from <b>0.5% → 16.3%</b> (into the WHO range of 4% or higher)<br>Motility prediction error <b>6.90%p</b> — met the target set at planning (7.0%p or lower)<br>Paper presented at the KKITS 2026 conference (<b>first author</b>) · Design-Course Showcase <b>Excellence Award</b> (2026-1)</td></tr>
</table>

<p align="center">
<a href="#1-why-we-built-it">Why we built it</a> ·
<a href="#2-what-it-does">What it does</a> ·
<a href="#3-how-we-built-it">How we built it</a> ·
<a href="#4-results-and-limits">Results and limits</a> ·
<a href="#5-review">Review</a> ·
<a href="#how-to-run">How to run</a>
</p>

## 1. Why we built it

Sperm assessment is mostly done by an examiner watching microscope video and recording by eye. Results differ with experience, and it takes a long time.

Automated analyzers (CASA) exist, but **they cost USD 30,000–40,000 and do not show morphology and motility together for the same sperm.**

| Problem | Direction |
|---|---|
| Results differ between examiners | Find and follow each sperm, then predict **motility as a number** from its speed and path |
| Morphology and motility are checked separately | Analyze motility and morphology (head · acrosome · vacuole · tail) of **the same sperm** together |
| Expensive equipment · trained staff | **Upload an ordinary microscope video** and get the report on the web |

## 2. What it does

| Stage | What happens | Tech | Owner |
|---|---|---|:---:|
| Detection · tracking | Finds sperm in the video and keeps following the same ones | YOLO11 · ByteTrack | Team |
| Motility analysis | Predicts motility (%) from path and speed | Ridge + RandomForest | Team |
| **Morphology analysis** | Classifies 4 parts of each sperm image as normal or not | EfficientNet-B3 | **Me** |
| **Integration** | Joins each sperm's motility grade and morphology result by tracking ID for an overall assessment | Python | **Me · team (shared)** |
| Web server · UI | Upload a video, run the analysis, show the result report | Flask | Team |

<p align="center"><img src="docs/readme/demo_wide.gif" width="760" alt="Demo: a microscope video is uploaded, five analysis stages run, then the final judgment, the original and AI-annotated videos, and the motility result appear"></p>

<p align="center"><b>Upload a video, five analysis stages run, and the result appears (3× speed)</b><br>Final judgment · sperm count · confidence → original and AI-annotated videos → motility result<br><sub>The app UI is in Korean.</sub></p>

<sub>More: [detailed report screen](docs/readme/screen_report.png) (motility · CASA metrics · morphology · per-sperm summary) · [full narrated demo video](docs/images/demo.mp4) (1 min 48 s, Korean)</sub>

## 3. How we built it

```mermaid
flowchart LR
    A[Microscope video<br/>upload] --> B[Video normalization<br/>640×480 · 50fps]
    B --> C[Detection · tracking<br/>YOLO11 · ByteTrack]
    C --> D[Motility analysis<br/>Ridge + RF]
    C --> E[Morphology analysis<br/>EfficientNet-B3]
    D --> F[Integration<br/>join by tracking ID]
    E --> F
    F --> G[WHO-based judgment<br/>result report · Flask]
    classDef mine fill:#FFFFFF,stroke:#C8322B,stroke-width:3px,color:#C8322B
    classDef shared fill:#FFFFFF,stroke:#C8322B,stroke-width:2px,stroke-dasharray:5 3,color:#2B3038
    class E mine
    class F shared
```

<sub>Thick red border = my part, dashed red border = shared with a teammate</sub>

### My part: morphology analysis

- **Model training**: trained a model that judges 4 parts (head · acrosome · vacuole · tail) on public sperm images (MHSMA, 1,540 images).
- **Speed**: changed one-by-one inference to batches of 128, cutting the stage from **53.6 s → 1.3 s**.
- **Integration (shared)**: produced a motility grade and a morphology result for each sperm, and worked with a teammate to join them by tracking ID into a per-sperm assessment.

### The hardest problem: almost everything came out abnormal on real videos

<img src="docs/readme/domain_gap_en.png" width="100%" alt="The clean sperm photos the model learned from look different from sperm in real microscope video, so blur, noise and lower resolution were added to the training photos and the model was retrained">

<sub>Images: excerpted from Figure 2 of the KKITS 2026 paper (first author) · source data MHSMA (Javadi &amp; Mirroshandel, 2019), VISEM-Tracking (Thambawita et al., 2023)</sub>

<table>
<tr><th width="130" align="left">Problem</th><td>A model trained on clean photos judged <b>only 0.5% as normal</b> on real microscope video (the WHO reference for normal is 4% or higher)</td></tr>
<tr><th align="left">Fix</th><td>Compared five approaches and chose <b>altering the training photos to match real video quality</b> → <b>16.3%</b><br>One approach reached 28.4%, but it made analysis 11 times slower, so it was dropped</td></tr>
<tr><th align="left">After</th><td>Wrote this up and presented it as a first-author paper at the KKITS 2026 conference</td></tr>
</table>

## 4. Results and limits

<img src="docs/readme/results_en.png" width="100%" alt="Normal-form rate on real videos from 0.5% to 16.3%, motility prediction error 6.90%p meeting the target, morphology analysis time from 53.6 s to 1.3 s">

| Area | Metric | Result | Target set at planning |
|---|---|:---:|:---:|
| Motility | Prediction error (MAE) | **6.90%p** | 7.0%p or lower ✅ |
| Sperm detection | mAP@50 | **0.677** | 0.65 or higher ✅ |
| Morphology | Mean AUC over parts | **0.727** | 0.72 or higher ✅ |

<sub>Data: VISEM-Tracking · VISEM (105 microscope videos) · MHSMA (1,540 sperm images), all public datasets</sub>

> [!WARNING]
> **Limits** — Morphology figures are less reliable than motility because training photos differ from real video, so they are shown for reference only. Videos with few sperm or blur can have larger errors; when the confidence score is below 60, the app recommends re-recording.

## 5. Review

Producing a motility grade and a morphology result for each sperm and joining them by tracking ID with a teammate built my **ability to connect several models into one analysis**. It cannot replace diagnosis, but grounded in WHO criteria it can be a reference tool for both the public and clinicians.

**If I did it again**, I would test on real video before choosing a model, and check the gap from the training photos first.

## How to run

```bash
git clone https://github.com/MoriochoRadio/seed-project.git
cd seed-project
conda create -n seed python=3.10 && conda activate seed
pip install -r requirements.txt     # install PyTorch separately for your environment
python setup_models.py              # download YOLO11 weights (needs GDRIVE_* env vars)
python app.py                       # http://localhost:8080
```

## More

| Document | Contents |
|---|---|
| [Full presentation walkthrough](docs/presentation.en.md) | Detailed write-up in the order of the final presentation (problem · actors · use cases · 21 deliverables · references · tech-choice Q&A) |
| [Performance details](docs/performance.md) | Model version comparison · cross-validation · domain adaptation experiments (Korean) |
| [System design](docs/architecture.md) | Module inputs and outputs · 4-layer structure (Korean) |
| [Final presentation · deliverables](deliverables/) | Presentation deck · design documents · MS Project (Korean) |
| [sperm-ai](https://github.com/MoriochoRadio/sperm-ai) | Early solo research done before the team project |

## Team T.O.P

| Role | Name | Development part |
|---|---|---|
| PM | Kim Min-ji | Motility analysis model |
| CM | Ji Seung-hyun | Data collection · preprocessing |
| QA | Seo Hyeon-jun | Sperm detection model |
| **ENG1** | **Kim Tae-kyoung** | **Morphology analysis model · module integration (shared)** |
| ENG2 | Kim Hye-hyeon | Web pages (upload · result report) · module integration (shared) · annotated analysis video · deployment |

<sub>Faculty advisor Prof. Song Gi-won · Konyang University, Dept. of Medical IT Engineering, 2026-1 Convergence Capstone Design I · MIT License</sub>
