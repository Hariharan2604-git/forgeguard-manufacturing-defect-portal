# Contributing to ForgeGuard

Thank you for taking an interest in ForgeGuard. This repository is currently a Phase 1 HTML prototype, so contributions should preserve the lightweight static-site setup unless a change is explicitly part of a later roadmap phase.

## Before you begin

- Read the [project overview](README.md) and [project blueprint](PROJECT_BLUEPRINT.md).
- Check existing issues before starting substantial work.
- For major features or architecture changes, open an issue first so the scope can be discussed.
- Do not commit real employee, customer, or confidential manufacturing data.

## Local setup

```bash
git clone https://github.com/Hariharan2604-git/forgeguard-manufacturing-defect-portal.git
cd forgeguard-manufacturing-defect-portal
python3 -m http.server 5500
```

Open http://localhost:5500/docs/ in your browser. You can also use Visual Studio Code with the Live Server extension by opening `docs/index.html`.

## Contribution workflow

1. Create a focused branch from `main`.
2. Make a small, clearly scoped change.
3. Test all affected pages in a browser.
4. Check navigation links, form labels, heading order, and keyboard usability.
5. Confirm that no private data, credentials, API keys, or generated build files are included.
6. Commit with a descriptive message and open a pull request using the provided template.

Example branch names:

- `feature/responsive-report-form`
- `fix/navigation-link`
- `docs/update-setup-guide`

## Standards

- Prefer semantic HTML elements and accessible labels.
- Keep page structure, styles, and scripts separated as later phases introduce CSS and JavaScript.
- Use relative links for files within the static website.
- Keep the GitHub Pages publishing source in `docs/` unless the deployment configuration is deliberately changed.
- Clearly identify sample or fictional data.
- Do not describe planned backend or AI capabilities as implemented.
- Avoid adding dependencies when a native browser feature is sufficient.

## Pull request checklist

- [ ] The change has a clear purpose and focused scope.
- [ ] All affected pages open locally.
- [ ] Navigation and relative links work.
- [ ] Forms remain clearly identified as prototypes until backend integration exists.
- [ ] No secrets or confidential data are included.
- [ ] Documentation is updated when behaviour or setup changes.
