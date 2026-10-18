---
name: no-latex-in-terminal
description: Never write LaTeX ($...$, $$...$$, \text, \frac) in chat replies; the user's terminal shows it raw and they cannot read it
metadata:
  type: feedback
---

Write maths in chat as plain text / Unicode (Δ, ≈, ×, ², √, f_s, "SNR = 6.02 × b + 1.76 dB"), ideally in a code block for longer formulas. No `$...$` or `$$...$$`, no `\text{}`, `\frac`, `\operatorname`.

**Why:** 2026-10-05 the user (tutoring session, course module 00) said the LaTeX looked like garbage in the Claude Code terminal: "i am human, i cant read it".

**How to apply:** All chat replies, especially tutoring ([[khmer-speech-capstone]] course in course/). Files on disk (lesson.md etc.) may keep LaTeX; only the chat output must be plain. When quoting a lesson formula, translate it.
