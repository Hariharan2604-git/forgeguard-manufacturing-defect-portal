# ForgeGuard

### Manufacturing Defect Reporting & Quality Intelligence Portal

[![HTML5](https://img.shields.io/badge/HTML5-semantic%20markup-E34F26?logo=html5&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/HTML)
[![GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-222222?logo=githubpages)](https://hariharan2604-git.github.io/forgeguard-manufacturing-defect-portal/)
[![Project Stage](https://img.shields.io/badge/Stage-Phase%204%20Semantic%20Vision%20QC-0f766e)](PROJECT_BLUEPRINT.md)
[![Repository](https://img.shields.io/badge/Repository-Public-181717?logo=github)](https://github.com/Hariharan2604-git/forgeguard-manufacturing-defect-portal)

**ForgeGuard** is a portfolio project for multi-category manufacturing quality inspection. Its frontend now includes a camera-based Vision QC workspace, and the repository contains a FastAPI inference scaffold plus a YOLO26 semantic segmentation training pipeline. A trained ForgeGuard model and labelled dataset are not included yet, so real defect predictions are not active.

<p align="center">
  <a href="https://hariharan2604-git.github.io/forgeguard-manufacturing-defect-portal/"><strong>Open the live prototype →</strong></a>
</p>

---

## Project overview

Manufacturing defects need consistent reporting and traceable follow-up. When observations are recorded through disconnected spreadsheets, paper forms, or informal messages, important production context and visual evidence can be difficult to organize.

ForgeGuard is designed around a structured reporting workflow. An operator records a defect with product and production details, a quality inspector reviews the evidence, and a quality team tracks corrective action through resolution.

The current release includes the **HTML foundation (Phase 1)**, **CSS design system (Phase 2)**, **vanilla JavaScript interactions (Phase 3)**, and the **Vision QC / FastAPI scaffold (Phase 4, in progress)**. The Vision QC page can request webcam access, capture frames, upload inspection images, submit single frames or periodic live-scan snapshots to the API, and render a pixel-level semantic anomaly mask when a trained checkpoint is configured.

## Current release: what works today

| Area | Current state |
|---|---|
| Landing page and navigation | HTML pages and links are available |
| Shared visual system | Responsive CSS design system is shared across seven pages |
| Dashboard workspace | Dedicated sidebar, KPI cards, analytics panels, and recent activity table |
| Employee sign-in and registration | Native validation and demo feedback; no authentication or account creation |
| Defect submission | Native validation, local image previews, and browser-side file checks; no upload or data persistence |
| Quality dashboard | Responsive quality-operations workspace with illustrative KPIs, count/share chart modes, recent-report search, and AI readiness status |
| Vision inspection | Webcam capture, image upload, guarded periodic frame scanning, multi-category profile selection, and pixel-mask overlay; requires a trained semantic checkpoint |
| Defect reports | Client-side search and status/severity filters against five fictional sample rows; no backend query |
| AI image inspection | FastAPI semantic inference contract and YOLO26 semantic training pipeline are committed; no trained ForgeGuard checkpoint is included yet |
| Backend and database | FastAPI vision service scaffold is implemented; Spring Boot business APIs, MySQL persistence, authentication, and stored inspection history remain planned |

> **Prototype notice:** The portal forms and dashboard still use fictional data. The Vision QC page can capture and send images to a separately run local API, but the repository does not contain trained model weights. Until a validated semantic checkpoint is installed, the API will not return predictions. PASS/REJECT thresholds remain disabled until calibrated on validation data. Inspection history is session-only; no image or record is saved to a database. Do not use this prototype for production acceptance decisions or confidential factory data.

## Pages included

The published website is served from the repository's `docs/` directory.

| Page | File | Purpose |
|---|---|---|
| Home | [index.html](docs/index.html) | Introduces ForgeGuard and the proposed workflow |
| Dashboard | [dashboard.html](docs/dashboard.html) | Shows illustrative quality metrics and recent reports |
| Vision inspection | [vision-inspection.html](docs/vision-inspection.html) | Camera-based multi-category inspection workspace, frame capture, live scan control, and AI result panel |
| Report a defect | [report-defect.html](docs/report-defect.html) | Defines the structured defect-report form |
| Defect reports | [defect-reports.html](docs/defect-reports.html) | Shows the report-list and filter layout |
| Sign in | [login.html](docs/login.html) | Defines the employee sign-in form |
| Registration | [register.html](docs/register.html) | Defines the employee registration form |
| Shared stylesheet | [styles.css](docs/styles.css) | Provides the industrial theme, responsive layouts, and reusable component styling |
| JavaScript | [app.js](docs/app.js) | Adds portal interactions, webcam access, snapshot capture, upload handling, API requests, pixel-mask overlays, connected-region outlines, and session history |

## Proposed workflow

1. **Report** — an operator records product, batch, production-line, defect, and image details.
2. **Analyze** — the Vision QC page submits a camera snapshot to the local FastAPI endpoint; a validated checkpoint is required for anomaly detections.
3. **Review** — a quality inspector verifies or corrects the suggestion.
4. **Resolve** — the responsible team records corrective action and updates the report status.

AI output is intended to support inspection, not replace human quality decisions.

## Proposed architecture

The architecture below is the target design, not the current deployed implementation.

```mermaid
flowchart TD
    A["Operator / Quality Inspector"] --> B["Web Frontend<br/>HTML · CSS · JavaScript"]
    B --> C["Spring Boot REST API"]
    C --> D[("MySQL Database")]
    C --> E["Python FastAPI AI Service"]
    E --> F["YOLO26 Semantic Segmentation Model"]
    F --> C
    C --> G["Inspector Review & Corrective Action"]
```

The local Vision QC page currently communicates directly with the FastAPI vision service for development inference. The planned Spring Boot API and MySQL layer will later handle authentication, report workflow, persistence, and controlled access to the AI service. Model output remains advisory and must be reviewed by a quality inspector.

## Technology stack

| Layer | Technology | Status |
|---|---|---|
| Page structure | HTML5 | **Implemented in Phase 1** |
| Styling and responsive layout | CSS3 | **Implemented in Phase 2** |
| Browser interactions | Vanilla JavaScript | **Implemented in Phase 3** |
| Core application API | Java, Spring Boot | Planned |
| Data persistence | MySQL | Planned |
| AI inference API | Python, FastAPI | **Implemented as a local service scaffold; requires trained weights** |
| Vision model | Ultralytics YOLO26 semantic segmentation | Binary pixel-mask training pipeline scaffolded; no ForgeGuard checkpoint trained yet |
| Static hosting | GitHub Pages | **Configured** |
| Version control | Git and GitHub | In use |

The stack is intentionally phased. The frontend and browser interactions are implemented, and a local FastAPI / YOLO26 semantic segmentation scaffold is now present. Spring Boot, MySQL, persistent storage, authentication, dataset conversion on your Mac, model training, and production validation remain incomplete.

## Run locally

### Option A: Visual Studio Code + Live Server

1. Clone the repository:

   ```bash
   git clone https://github.com/Hariharan2604-git/forgeguard-manufacturing-defect-portal.git
   cd forgeguard-manufacturing-defect-portal
   ```

2. Open the folder in Visual Studio Code.
3. Install the **Live Server** extension if needed.
4. Open `docs/index.html`.
5. Right-click the editor and select **Open with Live Server**.

### Option B: Python local server

Python 3 is required.

```bash
git clone https://github.com/Hariharan2604-git/forgeguard-manufacturing-defect-portal.git
cd forgeguard-manufacturing-defect-portal
python3 -m http.server 5500 --directory docs
```

Open [http://localhost:5500/](http://localhost:5500/) in your browser. This serves the `docs/` folder at the root, so the Vision QC page can access camera APIs on localhost. Stop the server with `Ctrl+C`.

## Run the Vision Inspection API locally

The camera page uses a separate local FastAPI service. From the repository root, create and activate an environment, then install the API dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r api/requirements.txt
uvicorn app.main:app --app-dir api --host 127.0.0.1 --port 8000 --reload
```

Check model readiness at [http://127.0.0.1:8000/api/v1/health](http://127.0.0.1:8000/api/v1/health). Until `models/forgeguard-semantic-best.pt` is installed, the API reports `model_loaded: false` and inspection requests return HTTP 503.

### Prepare and train the semantic segmentation baseline

The recommended experiment uses the [VisA visual anomaly dataset](https://github.com/amazon-science/spot-diff), which contains 12 object subsets and pixel-level anomaly masks. VisA is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); retain attribution. It is a research benchmark and does not replace target factory images.

Follow [api/datasets/README.md](api/datasets/README.md) to download VisA and its official high-shot split, then convert the original pixel masks:

```bash
python api/datasets/prepare_visa_semantic.py \
  --visa-root api/datasets/VisA \
  --split-csv api/datasets/VisA/split_csv/2cls_highshot.csv \
  --output api/datasets/forgeguard-semantic-data

python api/datasets/audit_visa_semantic.py --dataset api/datasets/forgeguard-semantic-data

python api/train_semantic.py \
  --data api/datasets/forgeguard-semantic.yaml \
  --epochs 2 --imgsz 512 --batch 2 --device mps --workers 0 \
  --name visa-semantic-smoke
```

Review masks and validation plots before a longer run. Evaluate a frozen model on the held-out test split with `api/evaluate_semantic.py`, then copy the reviewed checkpoint to `models/forgeguard-semantic-best.pt`. The first model predicts a binary anomaly mask, not specific defect types.


### Establish genuine defect-detection performance

Do not connect an unvalidated checkpoint to the live camera interface. The full YOLO validation evaluator processes every validation image and writes per-category and per-image reports:

```bash
python api/evaluate_semantic_validation.py \
  --model runs/semantic/runs/forgeguard-semantic/visa-semantic-weighted-pilot/weights/best.pt \
  --dataset api/datasets/forgeguard-semantic-data \
  --split val --imgsz 512 --batch 2 --device mps \
  --output runs/forgeguard-benchmark/yolo-weighted
```

For a normal-only anomaly-detection comparison, the repository also includes a category-specific PatchCore benchmark. Keep it in a separate environment:

```bash
python3 -m venv .venv-patchcore
source .venv-patchcore/bin/activate
python -m pip install -r api/requirements-patchcore.txt

python api/datasets/prepare_patchcore_folders.py \
  --dataset api/datasets/forgeguard-semantic-data \
  --output api/datasets/forgeguard-patchcore-data

python api/train_patchcore.py \
  --dataset api/datasets/forgeguard-patchcore-data \
  --category candle --device mps --batch-size 4 --workers 0 \
  --coreset-ratio 0.05
```

PatchCore is fitted using normal training images only and evaluated on the same category's validation images and masks. The pilot starts with the candle subset; repeat for the remaining VisA categories only after the first run works. Compare per-category image and pixel metrics. Do not use the official test split for model or threshold selection. The live Vision QC API remains disconnected from these experimental checkpoints until validation and a final frozen test evaluation are satisfactory.

## Deployment

GitHub Pages is configured to publish from:

- **Branch:** `main`
- **Folder:** `/docs`

Live site: **[ForgeGuard on GitHub Pages](https://hariharan2604-git.github.io/forgeguard-manufacturing-defect-portal/)**

To publish changes after editing files:

```bash
git add .
git commit -m "Describe the change"
git push origin main
```

GitHub Pages will rebuild from the configured branch and folder.

## Project roadmap

- [x] **Phase 1 — HTML foundation:** semantic page structure, navigation, forms, and tables.
- [x] **Phase 2 — CSS design system:** industrial visual theme, responsive layouts, reusable form and table styles.
- [x] **Phase 3 — JavaScript interactions:** local report filtering, dashboard chart controls, image previews, password matching, and vision camera controls.
- [ ] **Phase 4 — Vision API and semantic model (in progress):** FastAPI semantic-mask inference contract, VisA PNG-mask converter, dataset audit, YOLO26 semantic training and test-evaluation scripts; generated data and trained weights remain local.
- [ ] **Phase 5 — Core backend:** Spring Boot APIs, authentication, authorization, and report workflow.
- [ ] **Phase 6 — Database:** MySQL schema and persistence.
- [ ] **Phase 7 — AI model:** multi-category semantic dataset preparation, training, held-out evaluation, anomaly-area threshold calibration, and checkpoint installation.
- [ ] **Phase 8 — Integration and release:** connect Spring Boot, persistent inspection records, security review, and deployment.

See [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) for the detailed requirements, proposed data model, API design, responsible AI approach, vision dataset plan, and implementation roadmap.

## Engineering principles

- **Human-in-the-loop quality decisions:** AI suggestions must be reviewed by a qualified inspector.
- **Traceability:** connect reports to production context, evidence, review decisions, and corrective actions.
- **Security by design:** validate file uploads and enforce permissions on the backend when it is implemented.
- **Honest evaluation:** publish model metrics only after testing against a documented, held-out dataset.
- **Privacy:** use synthetic data and appropriately licensed images in public demonstrations.

## Contributing

Suggestions, bug reports, and improvements are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening an issue or pull request. Use the repository's issue templates to provide reproducible details.

## Maintainer

**Hariharan** · [GitHub profile](https://github.com/Hariharan2604-git)

## License

No open-source license has been added yet. Until a license is provided, do not assume that public availability grants permission to reuse, modify, or redistribute this project.
