# research/ — documents of the Khmer Speaker Anonymization project

Only documents about this project are here, numbered 01–09 in reading order. They were written 2026-10-01 → 2026-10-08 in the parent repo `Speech-Model-Base-Research` under numbers 06–14; cross-references were rewritten to the new numbers on 2026-10-15. Every claim carries a link; items tagged **[verify]** are unconfirmed.

| New | Old (parent repo) | Document | Role |
|---|---|---|---|
| `01_anonymization_project_plan.md` | 06 | Confirmed project: systems, RQs, eval protocol, data, 4-week plan | scope, source of truth |
| `02_requirements_analysis.md` | 07 | Requirements spec: threat model, FR/ER/DR/HW/SW/NFR, speaker budget, ethics, deliverables, risks | requirements |
| `03_problems_data_architecture_demos.md` | 08 | How anonymization works, architecture diagrams, 10 Khmer-specific problems, demo links, first demo results | background + design |
| `04_dataset_inventory.md` | 09 | Dataset inventory and role map (eval / target pool / attacker / CER) | data (AGENT-D) |
| `05_existing_systems_survey.md` | 10 | RQ1, Track A: existing English/Chinese systems on Khmer, results + why they fail | results chapter (AGENT-A) |
| `06_khmer_adaptation_methods.md` | 11 | RQ3, Track B: Khmer-adapted systems, ablations, results | results chapter (AGENT-B) |
| `07_data_chapter.md` | 12 | Thesis data chapter | thesis (AGENT-D) |
| `08_evaluation.md` | 13 | RQ2: evaluation protocol, attackers, statistics, master results table, pre-registered comparisons | thesis (AGENT-E) |
| `09_methods_overview.md` | 14 | Methods overview tying data → systems → evaluation → demo | thesis (AGENT-D) |
| `10_literature_review.md` | — | Chapter 2 literature review (working draft, from `literature/notes/`) | thesis (LEAD) |

Not included: the parent repo's `research/01–05` (speech-AI landscape review, feasibility scoring, the earlier deepfake-detection plan, per-language topic catalog, difficulty ranking). They pre-date the confirmed topic and are superseded; references to them in these files now read `Speech-Model-Base-Research/research/0X_…`.

Numbers in 05/06/08 come from `../results/<id>/metrics.json` and the regenerated reports in `../shared/eval/reports/`; never type a number by hand.
