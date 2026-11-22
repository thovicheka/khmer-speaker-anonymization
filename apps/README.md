# apps/: what users see

| Folder | What | Status (2026-11-22) |
|---|---|---|
| `api/` | HTTP API (FastAPI) + one web page that anonymizes uploaded or recorded Khmer speech. Stores no audio. | Moved here from `production_ready/` on 2026-11-22. Still serves a system from `systems/` through a worker; next step is to call `packages/anonymizer` instead. |
| `web/` | The user website. Calls the API. | Not started |
| `mobile/` | The mobile app. Calls the same API. | Technology to be chosen once the API is stable |

## The rule
Apps use the model **only** through `packages/anonymizer` (directly in `api/`, or through the API in `web/` and `mobile/`).
They never import from `systems/`. A better model reaches users only when `packages/anonymizer/MODEL_VERSION` changes
in a reviewed pull request.

The research website (`website/`, "try every system") is a research demo, not part of the product, so it stays where it is.
