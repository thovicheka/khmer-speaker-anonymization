# Listening test: instructions for raters

*E5, Khmer voice privacy capstone (CADT). Prepared by AGENT-E on 2026-10-08. The wording matches the test page (W7, `website/listening_ui.py`), so raters read the same thing twice. Hand this out or paste it into the invitation. The Khmer version below is a **placeholder**: a native speaker must translate it, and the advisor should check it before use (TASKS H7). The Khmer labels already on the page come from AGENT-W and are not yet checked [verify].*

---

## English

**Thank you for helping!** You will hear short recordings of people speaking Khmer. Some are real voices. Others were changed by computer programs that try to hide who is speaking (voice anonymization). Your answers tell us which programs hide the speaker well **and** still sound like natural, understandable Khmer.

**What you need**
- About **20 minutes** in a quiet place. Please do the whole test in one sitting.
- **Headphones** if possible (earphones are fine). Set a comfortable volume at the start and do not change it during the test.
- A phone or computer with a web browser. You will get a link.
- You should be a **native Khmer speaker**.

**Imagine this.** You work at a TV or radio station. You want to broadcast an interview with a person who does not want to be recognized, so their voice is changed by an automatic tool. Some tools hide the person well but make the speech sound strange or hard to understand, and then the audience complains. Your job is to judge these tools.

**Part 1: voice quality (about 36 short clips).** Listen to each clip. You may play it again. Then answer two questions:

| Question | 1 | 5 |
|---|---|---|
| How **natural** does the voice sound? | totally unnatural | totally natural |
| How **easy is it to understand** what is said? | totally unintelligible | totally intelligible |

There is no text to compare with: judge only what you hear. Use the whole scale; 2, 3 and 4 are for everything in between.

**Part 2: same person? (about 29 pairs).** **A** is the real, unchanged voice of a person. **B** may be the same person or someone else, and may be changed by a tool. Listen to both.

| Question | 1 | 5 |
|---|---|---|
| Is the speaker in **B** the same person as in **A**? | different speakers | the same speaker |

Judge the **voice**, not the words: A and B usually say different sentences.

**Please note**
- There are no right or wrong answers, except for a few easy check questions that show us you are listening carefully. If they are answered wrongly, we cannot use the answers.
- Do not look up anything and do not discuss the clips with others while you rate.
- You can stop at any time. Answers you already gave are kept.

**Your data.** We store only your answers, a random code and whether you used headphones. We do **not** store your name, email or voice. Results are reported only as averages in a master's capstone project at CADT. To have your answers deleted later, send the student the code shown at the start of the test.

---

## ភាសាខ្មែរ (Khmer): translation placeholder

> **TO DO (native Khmer speaker, then advisor check):** translate the English section above, keeping the
> structure. The three questions and the scale end-points **must use exactly the same Khmer words as the test
> page**: the `KM` dictionary in `website/listening_ui.py` (nat_q / nat_1 / nat_5, int_q / int_1 / int_5,
> sim_q / sim_1 / sim_5, consent). Those labels were written by AGENT-W and are not yet checked [verify]. Correct
> them there at the same time. Until this is done, give raters the English version and offer to explain it orally
> in Khmer.

---

## For the organiser (not for raters)

- **Plan:** conditions, clips and the per-rater order are fixed in `shared/eval/listening/e5_clips.csv` (`python -m shared.eval.e5_clips`; design in `research/08` §9). 3 groups × 6 raters = up to **18 raters**. Recruit **12 or 18** (full groups) if possible; 10–20 is acceptable.
- **Per rater:** 65 items (36 quality clips + 20 system pairs + 6 anchor pairs + 3 checks), about 6 minutes of audio, about 20 minutes in total [estimate; to be timed in one pilot session].
- **Before the first rater:** AGENT-W's planner fix (gender from `eval_v2`) and loading this clip list into the page; one pilot run by the student; then freeze the plan. No plan change after the first real rater.
- **Exclusions** (decided now): a rater who fails an attention check (identical-file pair rated ≤ 3, or different-gender pair rated ≥ 3) or does not finish is excluded. The number excluded is reported.
