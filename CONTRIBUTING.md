# Contributing to RAMEI

Thanks for contributing to **RAMEI** (Reliability-Aware Adaptive Multimodal Emotion Intelligence).
This guide summarizes the workflow and checks enforced by CI so changes merge smoothly.

## Workflow

1. Create a branch from `main`:
   - `feat/<topic>` for new features
   - `fix/<topic>` for bug fixes
   - `docs/<topic>` for documentation updates
2. Keep changes focused and small, with matching tests where behavior changes.
3. Write commit messages using [Conventional Commits](https://www.conventionalcommits.org/), e.g.:
   - `fix(backend): neutralize formula injection in CSV session exports`
   - `feat(frontend): add session filter chip`
   - `docs: document local environment setup`
4. Open a pull request against `main` after the local checks below pass.

## Local checks (mirrors CI)

### Backend

```bash
cd backend
ruff check .
ruff format --check .
pytest -q
```

### ML

```bash
cd ml
ruff check .
pytest -q
```

### Frontend

```bash
cd frontend
npx tsc --noEmit -p tsconfig.json
npx vitest run
npx vite build
```

## Security & data hygiene

- Never commit secrets, `.env` files, credentials, datasets, model weights, or audio/video recordings.
- Treat emotion predictions as probabilistic signals and follow the responsible-use guidance in [README.md](README.md#responsible-use).
