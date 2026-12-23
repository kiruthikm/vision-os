# Contributing

Thanks for helping improve Sentinel Vision OS. This page covers how to set up, what to check before you push, and what
must never be committed.

## Set up

Follow [Quick start](README.md#quick-start) in the README. For a code-level tour read
[docs/DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Part | Needs |
| :--- | :--- |
| Backend and vision engine | Python 3.11, `pip install -r backend/requirements.txt` |
| Dashboard | Node 20, pnpm |
| Full stack | Docker with Compose v2 |

## Branches and commits

- Branch from `main`. Name the branch after the change: `feature/<topic>`, `fix/<topic>` or `docs/<topic>`.
- Keep each commit to one change. Start the message with a short imperative summary that says what changed and why it
  matters, for example *"Stop database work from blocking the event loop"*.
- Open a pull request into `main`. CI must be green before it is merged.

## Before you push

```bash
# Backend
PYTHONPATH=backend:. pytest backend/tests -q       # needs SECRET_KEY and EDGE_API_KEY set, see CI

# Dashboard
cd facial-recognition-dashboard
pnpm exec tsc --noEmit && pnpm run lint
pnpm test:unit
```

Add or update tests with your change. A fix for a bug should come with a test that fails without it.

## Detection changes

A change to detection or recognition ships only if **no detection metric gets worse and at least one gets better**,
shown on the scorecard described in [docs/DETECTION_OPTIMIZATION_PLAN.md](docs/DETECTION_OPTIMIZATION_PLAN.md).

## Never commit

- credentials of any kind: `.env` files, API keys, passwords, tokens or connection strings,
- camera footage, face crops, enrolment photos, screenshots that show people, or exported reports with names,
- databases, model weights or other large binaries (see [`.gitignore`](.gitignore)).

If you committed one by mistake, tell a maintainer **before** pushing: removing it later does not take it out of the
history. Report anything security-related through [SECURITY.md](SECURITY.md).

## Documentation

Update the README or the relevant page under [`docs/`](docs) when behaviour, configuration or deployment changes.
Diagrams use [Mermaid](https://mermaid.js.org/), which GitHub renders directly from the Markdown.
