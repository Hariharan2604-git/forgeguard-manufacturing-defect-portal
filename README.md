# ForgeGuard — AI-Based Manufacturing Defect Reporting Portal

Portfolio project: an industrial web portal prototype for reporting and tracking manufacturing defects, with AI-assisted image classification planned for a later phase.

## Phase 1 status

This release is the HTML-only prototype. It includes six pages in `docs/`:

- `index.html` — landing page and workflow
- `login.html` — employee sign-in structure
- `register.html` — employee registration structure
- `dashboard.html` — illustrative quality metrics and recent reports
- `report-defect.html` — defect reporting form and image upload field
- `defect-reports.html` — report table and filter controls

Forms are not connected to a backend, authentication is not active, sample dashboard data is illustrative, filters are not functional, and AI image analysis is not implemented yet. Do not enter real employee, customer, or factory-confidential information into this prototype.

## Run locally in Visual Studio Code

1. Extract the project ZIP.
2. In VS Code, choose **File → Open Folder** and select the extracted `ForgeGuard_Publish_Ready` folder.
3. Open `docs/index.html`.
4. Recommended: install the **Live Server** extension, right-click `docs/index.html`, and choose **Open with Live Server**.
5. Without an extension, open the VS Code terminal at the project root and run:

   ```bash
   python3 -m http.server 5500
   ```

6. Visit `http://localhost:5500/docs/` in your browser. Stop the local server with `Ctrl+C` in the terminal.

## Publish with GitHub Pages

The website is placed in `docs/` because GitHub Pages branch publishing supports the repository root or `/docs` as its publishing folder.

1. Create a **new public repository** on GitHub named `forgeguard-manufacturing-defect-portal`. Do not initialize it with a README, license, or `.gitignore` because this folder already contains project files.
2. In the VS Code terminal, make sure you are in the extracted project root, then run (replace the remote URL if you choose a different repository name):

   ```bash
   git init
   git add .
   git commit -m "Initial commit: ForgeGuard HTML prototype"
   git branch -M main
   git remote add origin https://github.com/Hariharan2604-git/forgeguard-manufacturing-defect-portal.git
   git push -u origin main
   ```

3. On GitHub, open the repository and choose **Settings → Pages**.
4. Under **Build and deployment**, set **Source** to **Deploy from a branch**.
5. Select branch **main**, folder **/docs**, then click **Save**.
6. GitHub will show the published site URL in the Pages section. For this repository name, the expected URL is:

   `https://hariharan2604-git.github.io/forgeguard-manufacturing-defect-portal/`

   Open that URL after the deployment workflow completes. The first publication can take several minutes.

## Push later updates

After editing files in VS Code:

```bash
git add .
git commit -m "Describe your changes"
git push
```

GitHub Pages will redeploy from the selected `main` branch `/docs` folder.

## Project blueprint

See [`PROJECT_BLUEPRINT.md`](PROJECT_BLUEPRINT.md) for the product scope, users, architecture, planned database/API design, AI workflow, security considerations, and roadmap.
