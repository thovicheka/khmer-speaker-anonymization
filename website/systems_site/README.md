# Systems site: every tested system, explained

A static, self-contained HTML page (inline CSS + inline SVG, no external files) that explains **every
anonymization system tested on Khmer so far**: an architecture diagram, a plain-language "how it works",
what happened on Khmer, and its metrics with 95 % CIs. For the team and the advisor. Python standard library only:
no venv, no models, safe to build on the lab server or the Kali box.

## Build and view
```bash
python3 website/systems_site/build.py                # → website/systems_site/build/index.html (~160 KB)
python3 website/systems_site/build.py --with-audio   # + one demo clip per system (<audio>, relative links into results/)
```
Open `website/systems_site/build/index.html` in a browser (double-click is fine). `build/` is gitignored.
Without `--with-audio` the file is standalone and can be sent as one attachment. With it, the page only plays audio
inside a repo checkout (it links to `results/<id>/audio/*.wav`), and those are **real voices**: keep that version private.

After a new evaluation (e.g. B6) just rebuild: the generator reads `results/*/metrics.json` + `system.json` every
time. A system with a `metrics.json` automatically gets a section, a dot in the chart and a table row, and leaves
the "Not tested yet" list. The footer records the commit and score dates the page was built from.

## Files
| File | What |
|---|---|
| `build.py` | the generator (data loading, diagrams, scatter, table, page) |
| `content.py` | hand-written prose + diagram specs per system, the language legend, the "not tested" list |
| `tests/test_build.py` | 17 tests: sections = leaderboard rows with metrics, numbers = `metrics.json`, provisional badges, "–" for missing metrics, new-run behaviour, audio paths |

```bash
python3 -m pytest website/systems_site/tests -q      # or: python3 -m unittest discover -s website/systems_site/tests
```

## Add or update a system's content
1. Add an entry to `SYSTEMS` in `content.py` (the dict order is the page order): `short` (task ID), `name`,
   `family` (a key of `FAMILIES`), `compare`, `diagram`, `how` (3–6 short sentences), `khmer` (1–3 sentences),
   `sources` (the repo docs the text comes from).
2. **Never type a result number.** Write `{cer}`, `{eer_semi}`, … for this system's metrics or
   `{a_en_knnvc.cer}` for another system's; they are filled from `metrics.json` (`{rtf}` from `system.json`).
   Numbers quoted from a document (paired differences, dev sweeps) must name that document in the sentence.
   Unsure? Write `[verify]` (it is highlighted on the page).
3. Diagram: either reuse a base from `DIAGRAMS` and change blocks,
   ```python
   "diagram": {"base": "knnvc",
               "replace": {"voc": {"sub": "fine-tuned on Khmer\n(DDD pool voices)", "lang": "km"}},
               "changed": ["voc"], "changed_note": "Changed vs. B1: the vocoder is fine-tuned on Khmer."},
   ```
   or add a new base to `DIAGRAMS`. A block is `{"id", "col", "row", "label", "sub", "lang"}`
   (`row` < 0 = above the main line; `\n` = new line, keep lines ≤ 24 characters; `lang` = the language of the
   data that part was trained on: `en`, `zh`, `km`, `multi`, `none`, `unknown`; `"verify": True` prints [verify];
   `"tag"` overrides the language text). Edges are `(from_id, to_id)`; arrows go left → right, or up/down into a block.
4. A system without an entry still gets a section (from `system.json`'s `how_it_works`) with "Diagram not written
   yet", and the build prints a warning.
5. When something stops being "not tested", nothing needs editing: entries in `NOT_TESTED` are hidden once
   `results/<id>/metrics.json` exists. Update the `khmer` text of that system from `research/05` / `research/06`.

## Design notes
- Block colour = training language, with only three hues (English blue, Chinese orange, Khmer green; checked with
  the dataviz palette validator, all pairs, light and dark). Multilingual = hatch texture, no training = grey,
  unclear = dashed outline. Every block also prints its language as text, so colour is never the only cue.
- Scatter: x = CER, y = semi-informed EER; hollow dot = lazy EER used because no semi-informed score exists.
- Light/dark via `prefers-color-scheme`; phones: tables, diagrams and the chart scroll inside their own box.
- The Gradio app (`website/app.py`) is separate and unchanged.
