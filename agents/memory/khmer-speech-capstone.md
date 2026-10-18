---
name: khmer-speech-capstone
description: "Master's capstone, CONFIRMED topic Khmer Speaker Anonymization (advisor HIM Soklong, CADT/IDRI), 1-month deadline Oct 2026"
metadata:
  node_type: memory
  type: project
  originSessionId: 1d2c2fb2-31df-4683-b10a-245841b9bd4c
  modified: 2026-10-01T13:00:44.345Z
---

User is doing a master's capstone on Khmer-language speech AI, ~1 month (started 2026-10-01, target end 2026-10-31).

**Confirmed topic (2026-10-01):** "Khmer Speaker Anonymization", proposed by advisor Mr. HIM Soklong (CADT/IDRI lecturer-researcher; interests: speaker verification, diarization; master's at Université de Lorraine). Objective: an anonymization pipeline that hides speaker identity while preserving intelligibility, content and naturalness in Khmer. Evaluated with EER (speaker verification) and the VoicePrivacy methodology.

The earlier session explored SER / deepfake detection / speaker ID and recommended deepfake detection. That recommendation is **superseded** (kept in repo files 01–05 as background).

**Why:** The user explicitly asked for memory so later Claude agents can continue the work.
**How to apply:** At session start, read repo `CLAUDE.md`, `PROGRESS.md` and `research/01_anonymization_project_plan.md` (the source of truth), and append to `PROGRESS.md` at session end. Key gotchas: Khmer has no word spaces, so use CER not WER; no Khmer SER exists, so emotion preservation can't be measured; the main data constraint is speaker count. See [[research-rigor-preference]] and [[user-profile]].
