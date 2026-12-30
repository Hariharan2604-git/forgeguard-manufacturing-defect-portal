# ForgeGuard — AI-Based Manufacturing Defect Reporting Portal

## 1. Project summary

**Project type:** Portfolio-level industrial web application  
**Primary focus now:** vanilla JavaScript interactions (Phase 3, in progress)  
**Working product name:** ForgeGuard  
**Core users:** Production operators, quality inspectors, and quality managers

ForgeGuard is a proposed web application for capturing manufacturing defect reports, organizing image evidence, tracking investigation and corrective-action status, and assisting inspectors with AI-based image classification. The AI component is advisory: a human quality inspector confirms the final defect classification and disposition.

## 2. Problem statement

Manufacturing teams need a reliable way to record product defects with consistent production context and visual evidence. When reports are handled through disconnected spreadsheets, paper forms, or informal messages, information can be incomplete, difficult to trace, and slow to route to the right quality team. Recurring defect patterns can also be difficult to identify.

ForgeGuard will provide a centralized portal where employees can submit structured defect reports, attach product images, and monitor report status. Quality teams can review cases, record corrective actions, and use an AI image-analysis service to receive suggested defect classifications for supported image types.

## 3. Goals and measurable outcomes

- Standardize the information captured for each defect report.
- Make report status and ownership visible to authorized users.
- Preserve links between a report, its production batch, images, AI analysis, and corrective actions.
- Reduce avoidable manual sorting by using AI as a review aid, not as an autonomous quality decision-maker.
- Provide useful summaries of defect categories, severity, production lines, and resolution time.

Suggested evaluation metrics for the portfolio demonstration:

- Percentage of submitted reports containing all required fields.
- Time from report submission to first quality review.
- Time from review to resolution.
- Defect-classification precision, recall, and per-class F1 score on a held-out image test set.
- Confusion matrix and examples of uncertain or misclassified images.

Do not claim business impact or model accuracy until it has been measured with a documented test set.

## 4. Users and permissions

| Role | Main responsibilities | Example permissions |
|---|---|---|
| Production operator | Record an observed problem | Create a report; view reports they are permitted to access |
| Quality inspector | Investigate and verify defects | Review reports; confirm or correct AI suggestions; add inspection notes |
| Quality manager | Coordinate resolution and monitor trends | Assign ownership; update workflow status; view analytics |
| Administrator | Maintain the portal | Manage users, roles, and reference data |

For the first portfolio MVP, implement the operator, inspector, and manager workflows. Administrator tools can be kept minimal.

## 5. Functional scope

### MVP features

1. Employee registration and sign-in.
2. Role-aware dashboard.
3. Defect report submission with production details and image upload.
4. Defect report list with search and filters.
5. Report detail and inspection review.
6. AI-assisted image classification for a deliberately limited set of defect categories.
7. Human confirmation or correction of AI suggestions.
8. Status tracking and corrective-action notes.
9. Basic analytics and exportable report summaries.

### Out of scope for the first version

- Direct integration with factory machines, PLCs, or MES/ERP systems.
- Automated rejection of products based only on model predictions.
- Real-time video inspection.
- Multi-factory enterprise administration.
- Predictive maintenance or root-cause claims without suitable data.

## 6. User journey

1. An operator signs in.
2. The operator opens **Report a defect**.
3. The operator enters product code, batch, line, shift, production date, defect category, observed severity, quantity affected, and description.
4. The operator attaches one or more images.
5. The application validates the request and stores the report and image metadata.
6. The AI service analyzes an eligible image and returns a suggested class and confidence information.
7. A quality inspector reviews the image and AI result, then confirms or corrects the classification.
8. A quality manager assigns corrective action and an owner.
9. The report moves through the workflow until it is resolved or rejected with a reason.
10. Dashboard metrics update from stored records.

## 7. Defect categories and workflow

Initial candidate image classes (final classes depend on the dataset):

- Scratch
- Crack
- Dent
- Corrosion
- Misalignment
- Missing component
- Surface contamination
- Other / uncertain

Treat `Other / uncertain` as a safe fallback rather than forcing every image into a known class. Not every category will necessarily be visually distinguishable from a single photograph.

Suggested report status values:

`SUBMITTED` → `UNDER_REVIEW` → `ACTION_IN_PROGRESS` → `RESOLVED`

Additional terminal or exception states may include `REJECTED` and `ESCALATED`. Define allowed transitions in the backend rather than accepting arbitrary status strings from the browser.

## 8. Technical architecture

### Recommended implementation stack

| Layer | Technology | Responsibility |
|---|---|---|
| Frontend, Phase 1 | HTML5 | Semantic page structure and accessible forms |
| Frontend, Phase 2 | CSS3 | Industrial visual system and responsive layout |
| Frontend, Phase 3 | Vanilla JavaScript | Validation enhancements, image previews, filters, API calls |
| Core backend | Java + Spring Boot | Authentication, authorization, report workflow, business rules, REST API |
| Database | MySQL | Users, products, batches, reports, analysis, actions, audit history |
| AI service | Python + FastAPI | Image preprocessing and model inference endpoint |
| Model | Transfer-learning image classifier initially | Suggest a supported defect class from an image |
| Version control | Git + GitHub | Source history, issue tracking, portfolio presentation |

Keep the first frontend as HTML/CSS/JavaScript. React is an optional future refactor, not a requirement for this project's first release. Avoid maintaining two frontend implementations at once.

### Logical request flow

```text
Browser (HTML / CSS / JavaScript)
            |
            v
Spring Boot REST API  <---->  MySQL
            |
            | internal image-analysis request
            v
Python FastAPI AI service
            |
            v
Image preprocessing + trained model
            |
            v
Suggested class + confidence + model version
            |
            v
Spring Boot stores result for inspector review
```

The browser should communicate with the Spring Boot API. The AI service should not be exposed as an unrestricted public endpoint. The backend validates uploads, controls access, and calls the AI service.

## 9. Proposed data model

| Entity | Important fields |
|---|---|
| User | id, employee_id, full_name, email, department, role, password_hash, active |
| Product | id, product_code, product_name, description |
| ProductionBatch | id, batch_number, product_id, production_line, shift, production_date |
| DefectReport | id, report_number, reporter_id, batch_id, category, severity, description, quantity_affected, status, created_at, updated_at |
| DefectImage | id, report_id, storage_key, original_filename, mime_type, file_size, uploaded_at |
| AIAnalysis | id, report_id, image_id, predicted_class, confidence, model_version, reviewed_by, reviewer_decision, created_at |
| CorrectiveAction | id, report_id, owner_id, action_description, due_date, status, completed_at |
| AuditEvent | id, actor_id, report_id, event_type, old_value, new_value, created_at |

Store image files in controlled file/object storage and keep their metadata and storage keys in MySQL. Do not store raw passwords; store a secure password hash through the backend's established password encoder.

## 10. Proposed API contract

These are design targets; they are not implemented in the current static HTML/CSS frontend.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/auth/register` | Register an employee account |
| POST | `/api/auth/login` | Authenticate an employee |
| GET | `/api/dashboard/summary` | Get role-authorized summary metrics |
| POST | `/api/defect-reports` | Create a report with multipart image uploads |
| GET | `/api/defect-reports` | List reports with pagination and filters |
| GET | `/api/defect-reports/{id}` | Get a report and its review history |
| PATCH | `/api/defect-reports/{id}/status` | Apply a permitted status transition |
| POST | `/api/defect-reports/{id}/review` | Record inspector confirmation or correction |
| POST | `/api/defect-reports/{id}/corrective-actions` | Add a corrective action |

Example AI service contract (internal service-to-service call):

- `POST /internal/predict`
- Input: validated image file or controlled storage reference.
- Output: `predicted_class`, `confidence`, `model_version`, and optional top-k suggestions.
- The caller stores the result and marks it as **pending human review**.

## 11. AI approach and responsible use

Start with image classification, where each image is assigned one primary supported class. This is more achievable than trying to locate multiple defects in an image in the first version. Consider object detection or segmentation only if the use case requires defect localization and a suitably annotated dataset is available.

AI development steps:

1. Select a manufacturing image dataset with a clear license and documented classes.
2. Inspect class balance, image quality, duplicate images, and train/test leakage.
3. Define a reproducible train/validation/test split.
4. Build a simple baseline before using a more complex model.
5. Fine-tune a suitable pretrained image model if the dataset supports it.
6. Evaluate per-class precision, recall, F1, confusion matrix, and calibration/uncertainty behaviour.
7. Test on images from a different source or production context where possible.
8. Expose inference through FastAPI and version the model.
9. Display the AI result as a suggestion and require inspector confirmation.

A model confidence score is not proof that a prediction is correct. Low-confidence or unsupported images should be marked for manual review.

## 12. Security, privacy, and reliability requirements

- Enforce role-based authorization on the backend, not only by hiding frontend links.
- Validate image MIME type, actual file content, size, and count on the server.
- Rename stored files and keep uploads outside a public executable directory.
- Apply request-size limits and safe error handling.
- Protect authentication sessions or tokens using established security practices.
- Record status changes and inspection decisions in an audit trail.
- Do not include real employee, customer, or confidential production information in a public portfolio demo.
- Use synthetic demo data and licensed images for screenshots and demonstrations.
- Treat AI results as advisory and retain a human approval step.

## 13. Delivery roadmap

A reasonable part-time portfolio plan is approximately 10–12 weeks; adjust to available time and dataset complexity.

| Phase | Main work | Deliverable |
|---|---|---|
| 1. HTML foundation | Semantic pages, navigation, forms, tables | Static HTML prototype |
| 2. CSS design (completed) | Responsive industrial dashboard, component styles | Shared styled frontend |
| 3. JavaScript (in progress) | Client-side validation, image previews, report filters; API client remains future work | Interactive frontend prototype |
| 4. Backend | Spring Boot, MySQL, authentication, report CRUD | Persisted application |
| 5. AI service | Dataset preparation, model training, FastAPI inference | Tested AI endpoint |
| 6. Integration | Connect upload, inference, review workflow | End-to-end MVP |
| 7. Quality and release | Tests, security review, documentation, deployment | Portfolio-ready release |

## 14. Phase 1 — HTML foundation (completed)

### Pages created

- `index.html` — project landing page and workflow explanation.
- `login.html` — semantic employee sign-in form.
- `register.html` — employee registration form.
- `dashboard.html` — sample KPI summary and recent reports table.
- `report-defect.html` — main defect report form with production context and image upload control.
- `defect-reports.html` — sample report list and structural filter form.

### HTML concepts practised

- Document declaration, language, metadata, and page titles.
- Semantic structure: `header`, `nav`, `main`, `section`, `article`, `aside`, and `footer`.
- Accessible navigation, skip links, labels, and heading hierarchy.
- Forms: `form`, `fieldset`, `legend`, `label`, `input`, `select`, `textarea`, and `button`.
- Native browser constraints: `required`, `minlength`, `maxlength`, `min`, `step`, and `accept`.
- Tables: `caption`, `thead`, `tbody`, `th`, `td`, and `scope`.
- Summary data using `dl`, `dt`, and `dd`.

### Phase 1 acceptance checklist

- [x] Each page has a doctype, `lang`, charset, viewport, description, and useful title.
- [x] Every page has a primary `main` landmark and a descriptive `h1`.
- [x] Navigation links connect the six prototype pages.
- [x] Form controls have associated labels and `name` attributes.
- [x] Required fields use native HTML validation constraints.
- [x] Defect image input accepts the intended image formats.
- [x] Tables have captions and column/row headers.
- [x] Static sample data is clearly identified as fictional.
- [ ] Browser-based manual review on desktop and mobile.
- [ ] HTML validation with an online validator or local validation tool.

### What is deliberately not functional yet

The forms do not save data, the sign-in page does not authenticate users, the report filters do not filter records, the dashboard metrics are static, and no image is analyzed by AI. These are planned for later phases and should not be presented as working features yet.

## 15. Phase 2 — CSS design system (completed)

### Stylesheet created

- `docs/styles.css` — shared design system loaded by all six HTML pages.
- Each page has a small body-level page class so page-specific layouts can be styled without duplicating the stylesheet.

### Design system included

- Industrial visual identity using a dark graphite/navy header, teal actions, lime accents, neutral surfaces, and consistent spacing.
- Shared typography, content widths, cards, buttons, links, focus states, and footer styling.
- Responsive navigation, landing-page sections, dashboard KPI cards, defect category summaries, and report tables.
- Consistent form controls, fieldsets, file-input styling, and mobile-friendly form layouts.
- Responsive breakpoints for tablet and mobile layouts, including horizontal table scrolling on narrow screens.
- Reduced-motion handling and visible keyboard-focus styles.

### Phase 2 checklist

- [x] Create a centralized CSS design system.
- [x] Link the stylesheet to all six HTML pages.
- [x] Style the landing page, dashboard, reports, report form, sign-in, and registration pages.
- [x] Add responsive layouts for smaller screens.
- [x] Add keyboard-focus and reduced-motion styling.
- [ ] Perform manual browser review at desktop, tablet, and mobile widths.
- [ ] Run an HTML/CSS validation pass.

### Dashboard workspace refinement

The quality dashboard has been expanded into a dedicated operations workspace.

- A dashboard-specific top bar identifies the demo workspace and sample-data environment.
- A left navigation rail links to overview, defect reports, defect submission, project home, sign-in, and profile creation.
- KPI cards summarize total reports, awaiting inspection, corrective action in progress, and resolved reports using the existing illustrative totals.
- Defect-category bars visualize the existing sample category counts.
- A severity distribution panel uses clearly labelled illustrative values.
- A recent-reports table brings report ID, product/batch, category, severity, workflow status, and report date together.
- An AI readiness panel explicitly states that the AI service is not connected and that inference is not active.
- Responsive styles adapt the workspace for tablet and mobile widths.

All numbers remain static demonstration values. The page does not query a database, update reports, authenticate a user, or run AI inference.

### Phase 2 boundary

Phase 2 changed presentation only. The subsequent Phase 3 work adds browser-side interactions, but forms remain non-persistent, sign-in and registration do not authenticate users, dashboard values remain illustrative, and AI inference is not connected.

## 16. Phase 3 — Vanilla JavaScript interactions (in progress)

### Script created

- `docs/app.js` — framework-free browser interaction layer loaded with `defer` on all six HTML pages.
- The script initializes only the feature modules whose page elements exist, so shared code can safely run across the site.

### Implemented browser interactions

- **Defect report filters:** search report ID, product, batch, or row text; filter by workflow status and severity; update the visible-row count; show an empty state; and clear all filters.
- **Image previews:** display selected PNG, JPEG, and WebP images locally using temporary object URLs.
- **Client-side file checks:** allow up to five images, at 5 MB per image, and provide visible feedback for unsupported types or oversized selections.
- **Registration validation:** compare password and confirmation fields and provide a browser validity message when they differ.
- **Demo form handling:** use native browser constraints, then show explicit feedback explaining that submission, sign-in, and account creation are not connected.

### Phase 3 checklist

- [x] Add a shared vanilla JavaScript entry point.
- [x] Load the script on all six HTML pages without a framework.
- [x] Implement client-side search and status/severity filtering for sample defect rows.
- [x] Add a clear-filters action and accessible result count.
- [x] Add local image previews and client-side file checks.
- [x] Add password-confirmation validation.
- [x] Add honest demo-only feedback for report, sign-in, and registration forms.
- [x] Run a JavaScript syntax check.
- [ ] Manually test interactions in desktop and mobile browsers.
- [ ] Add automated browser tests.
- [ ] Build the API client after the Spring Boot endpoints are available.

### Phase 3 boundary and safety

All interactions run in the user's browser against static HTML and fictional sample data. Report filters and dashboard search do not query a backend. Chart count/share controls only reformat the existing illustrative values; they do not calculate live factory analytics. Image previews do not upload files; the 5-image and 5 MB checks are user-experience checks, not server-side security controls. Forms do not create reports or accounts, and no credentials are sent or stored. Server-side validation, authorization, upload inspection, persistence, and audit logging must be implemented in the backend before real factory information is used.

## 17. Running the repository version

The repository is organized for GitHub Pages publishing. The six static HTML pages live in `docs/`, which is the configured publishing directory.

### Run locally

1. Clone the repository:
   ```bash
   git clone https://github.com/Hariharan2604-git/forgeguard-manufacturing-defect-portal.git
   cd forgeguard-manufacturing-defect-portal
   ```
2. Start a local server:
   ```bash
   python3 -m http.server 5500
   ```
3. Open `http://localhost:5500/docs/` in a browser. Alternatively, open `docs/index.html` in Visual Studio Code and use the Live Server extension.
4. Stop the Python server with `Ctrl+C`.

### GitHub Pages deployment

The repository's GitHub Pages publishing source is configured as branch `main`, folder `/docs`.

Published site: `https://hariharan2604-git.github.io/forgeguard-manufacturing-defect-portal/`

After changing project files, commit and push the update:
```bash
git add .
git commit -m "Describe the change"
git push origin main
```

### Current limitations

The deployed site is still the Phase 1 static HTML prototype. Forms do not persist data, authentication is not implemented, dashboard data is illustrative, filters are not functional, and AI inference is not connected. Do not use real employee, customer, or confidential production data.

