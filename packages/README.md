# packages/: code shared between research and the product

**Purpose:** clean, reusable libraries that the apps can depend on. Research code in `systems/` may change at any
time; code here changes only through reviewed pull requests, so the product stays stable.

| Folder | What |
|---|---|
| `anonymizer/` | The **one** anonymization model the product uses, behind `anonymize()`; `MODEL_VERSION` names it (see its README) |
