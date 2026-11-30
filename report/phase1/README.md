# Capstone report, phase 1

The report for the phase 1 presentation and defence. The whole report is one file, `thesis.tex`.

| File | What it is |
|---|---|
| `thesis.tex` | The report (LaTeX). Lines 1 to 144 are the setup and title pages; the chapters start after that. |
| `references.bib` | The reference list used by `thesis.tex`. |
| `figures/` | Images used in the report. |
| `README.txt` | The note that came with the original template. |

The built PDF is not kept in git. Build your own copy to check your work.

## Who writes what

Each chapter starts with a `\partchapter{...}` line in `thesis.tex`.

| Chapter | Owner |
|---|---|
| 1. Introduction | to be filled |
| 2. Presentation of the Project | to be filled |
| 3. Literature Review | to be filled |
| 4. Project Analysis and Concepts | to be filled |
| 5. Detail Concept | to be filled |
| 6. Implementation | to be filled |
| 7. Conclusion | to be filled |
| Setup and title pages (lines 1 to 144) | Tho Vicheka |

## Rules (these keep six people in one file from clashing)

1. **Edit only your own chapter.** If you see a mistake in another chapter, tell its owner.
2. **Do not paste a whole file over `thesis.tex`.** If you wrote somewhere else, paste only your chapter into the latest version.
3. **Do not let your editor re-wrap or reformat the file.** Each paragraph is one long line; leave it that way.
4. **Do not commit the PDF or build files.** They are ignored on purpose.
5. **New references go at the end of `references.bib`.**

## How to send your work

```
git checkout main
git pull origin main                     # get the latest report
git checkout -b task/report-<your-part>  # your own branch, for example task/report-ch3-literature
# ... write in your chapter, build the PDF, check it ...
git add report/phase1
git commit -m "Report: <what you wrote>"
git push origin task/report-<your-part>
```

Then open a pull request on GitHub. The team leader reviews and merges it.

If your pull request says it is out of date or has conflicts:

```
git fetch origin
git merge origin/main
```

Fix anything git marks, build the PDF again, then push.

## How to build the PDF

The report uses the `fontspec` package, so plain `pdflatex` does **not** work (the command in `README.txt` is out of date). Use Tectonic or XeLaTeX:

```
tectonic thesis.tex
```

or

```
xelatex thesis.tex && bibtex thesis && xelatex thesis.tex && xelatex thesis.tex
```

Fonts: Times New Roman, Khmer OS Muol Light and Khmer OS Siemreap. If they are missing, the report falls back to Liberation Serif and Noto Serif Khmer, so install those at least.
