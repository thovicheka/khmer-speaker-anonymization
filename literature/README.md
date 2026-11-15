# Literature: reading list, notes, references and the Thesis Desk

Everything for **Chapter 2 (Literature Review)** of the thesis. Started 2026-11-14.

## What is here

| Path | What it is |
|---|---|
| `papers.json` | The reading list: 63 papers in 6 themes (= the 6 sections of Chapter 2). Each has a priority (P1 read before writing, P2 should read, P3 skim/cite), a plain "why read it", and flags `cited` (already cited in `research/*.md`) and `verified` (title/authors/year checked against OpenAlex or arXiv on 2026-11-14). |
| `notes/_TEMPLATE.md` | The note format. Section 8 holds formal sentences ready to copy into the chapter. |
| `notes/<key>.md` | One literature note per paper read. Every number names its table/section/page; unsure points are marked **[verify]**. |
| `references.bib` | BibTeX generated from `papers.json`. **Author lists are shortened** ("First and others"): complete them before submission. |
| `tracker/index.html` | Source of the Thesis Desk website. |
| `../research/10_literature_review.md` | The chapter draft itself. |

## The Thesis Desk website

**https://claude.ai/artifact/2eoaoKEACKQWtmPJeHDA8M** (private to the team leader; share it from the page's Share menu, as *Contributor* if a teammate should tick papers and add notes).

Tabs: **Overview** (progress numbers, reading progress per chapter section, next tasks, next papers) · **Reading list** (filter, open a card, set *To read / Reading / Read / Notes written*, write your own notes) · **Tasks** (To do / Doing / Done) · **Notes** (free notes, optionally linked to a paper) · **Literature review** (status and word count per section).

What you change on the site is saved in the site's own database, not in git. Claude can read and update that database, so the two stay in step this way:
- New papers: added to `papers.json` first, then pushed to the site.
- Your ticks and notes on the site: Claude reads them back when you ask ("sync the desk") and copies anything worth keeping (your notes on a paper) into the repo.

## How a paper goes from "found" to "cited"

1. **Find:** search (alphaXiv, OpenAlex, Google Scholar), then check the reference is real (title, first author, year) before adding it to `papers.json`. Never cite a paper nobody has opened.
2. **Read:** set it to *Reading* on the site.
3. **Note:** copy `notes/_TEMPLATE.md` to `notes/<key>.md` and fill it in. Numbers only with their location. Set the paper to *Notes written*.
4. **Write:** move the section-8 sentences into `research/10_literature_review.md`, cite with the key in brackets, and adjust the section's word count on the site.

## Status (2026-11-14)
- 63 papers listed (20 P1). 61 checked automatically; the 2 VLSP 2025 papers still need their details checked. The Sodimana 2018 title was checked on the ISCA page (OpenAlex has no record).
- 8 notes written by Claude agents from the full papers: `baas2023knnvc`, `franzreb2025privateknnvc`, `tomashenko2024plan`, `srivastava2020informed`, `meyer2024multilingual`, `miao2022sslsas`, `arefeen2026multilingualattacks`, `wang2026crosslingualvc`. Each lists its own open **[verify]** points (mostly page numbers worked out from extracted text).
- Chapter 2: outline for all 7 sections; first-draft paragraphs in §2.2–2.4.
