# Capstone Proposal: Khmer Speaker Anonymization

> **Status (2026-10-16): draft, not yet approved.** The team's working copy is the Word document on SharePoint, edited by the team leader; that copy is the official one. This file is the reference text drafted with Claude on 2026-10-16, kept in the repo so the project folder holds its own scope. If the two differ, the SharePoint copy wins: update this file after the advisor approves the proposal.
>
> Decisions recorded while drafting: no numeric targets until the advisor reviews the preliminary results; no reference to the VoicePrivacy Challenge (the project is not a challenge entry); members are not locked to one work part; plain, undergraduate-level language throughout.

**Faculty of Digital Engineering · Department of Computer Science · Specialized in Software Engineering and Data Science · Capstone Proposal**

| Field | Entry |
|---|---|
| Student names | Tho Vicheka (team leader), Sor Channorakpitou, Kheng Sothearith, Por Menghong, Somolty Lundy, Nuy Bunhou |
| Group | Group 11 |
| Project title | Khmer Speaker Anonymization |
| Advisor | Mr. HIM Soklong (CADT / IDRI) |
| Started date | 9 October 2026 |
| Ended date | 31 March 2027 |

---

## Project Description

This project builds the first voice-anonymization system for the Khmer language, together with a standard test kit for scoring it, so that Khmer voice recordings can be shared and used without revealing who is speaking.

**Problem statement.** A person's voice is like a fingerprint. Today's speaker-recognition software can identify who is talking from only a few seconds of audio. This means that anyone whose voice is stored in a Khmer voice app, a call-centre archive, an interview collection or a speech dataset can be identified later, even if their name was removed. Voice anonymization solves this by changing the voice so it no longer sounds like the original person, while keeping the words and meaning the same. This has been done for English and Chinese, but never for Khmer. Khmer brings its own challenges: it is written without spaces between words, so we must measure how well the words survive with character error rate instead of word error rate; it is not a tonal language, so the pitch of the voice can be changed more freely than in Thai or Vietnamese; and across all open Khmer speech datasets combined there are only about 100 speakers whose identity is labelled, so the methods used for English cannot simply be copied.

**Project goal.** Build a system that hides who is speaking in Khmer recordings while keeping what is said, a standard test kit so that any Khmer anonymization system can be scored the same way and checked by others, and a public demo website. Every system is tested against three kinds of attacker, from a naive one to one trained to defeat anonymization, and we always report the hardest result.

**Objectives in brief.**

1. Learn the basics of speech AI needed for this topic: how speech is represented, how speaker recognition works, how voice conversion works, and how voice privacy is measured.
2. Test existing anonymization systems, built for other languages, on Khmer speech and see how well they work.
3. Adapt at least one system to Khmer, for example by giving it a pool of Khmer target voices or a part trained on Khmer speech, and show that this makes it better.
4. Build an attacker trained on Khmer speech, so our privacy scores are honest and not inflated by a weak attacker trained on English.
5. Check with real Khmer listeners that the anonymized speech still sounds natural and is easy to understand.
6. Release the test kit, the code and a privacy-first web service that anyone can use.

**Benefits.** Organisations can share Khmer voice recordings for research or public service without exposing the speakers. Cambodian developers get an open, tested privacy tool for voice apps. Future students and researchers get a fair way to compare Khmer anonymization systems. The team gains hands-on experience with modern speech AI on a real problem for our own language.

---

## Project Objectives

We divided our work into six objectives. Exact numeric targets (how many systems, speakers and listeners, and the score thresholds) will be set together with the advisor at the end of the learning phase, once the preliminary results have been reviewed.

**First objective.** Every member learns the basics of speech AI and voice-privacy evaluation.
Measure of success: each member runs one existing anonymization system end to end on Khmer speech and presents one key paper to the group.
Due: 15 Nov 2026.

**Second objective.** Test anonymization systems built for other languages on Khmer.
Measure of success: a set of existing systems scored on our Khmer test set for privacy (EER), word preservation (CER) and naturalness (UTMOS); results table and chart published.
Due: 30 Nov 2026.

**Third objective.** Replace the English-trained attacker with one trained on Khmer.
Measure of success: a speaker-recognition attacker trained on anonymized Khmer speech from speakers that never appear in the test set; all systems re-scored with it and the change in privacy score reported.
Due: 20 Dec 2026.

**Fourth objective.** Deliver one Khmer-adapted system that beats the best unadapted one.
Measure of success: against the Khmer attacker, higher privacy (EER) than the best unadapted system while word preservation (CER) and naturalness (UTMOS) stay close to the original speech; the improvement confirmed with confidence intervals.
Due: 31 Jan 2027.

**Fifth objective.** Confirm with real listeners that the speech sounds natural and is understandable.
Measure of success: a group of native Khmer listeners rate the main systems for naturalness and write down what they hear; ethics approval obtained first.
Due: 28 Feb 2027.

**Sixth objective.** Publish the test kit, code, web service and capstone report.
Measure of success: public GitHub release with documentation, the web service running, capstone report submitted and defended; stretch: a short paper draft.
Due: 31 Mar 2027.

**How the scores work.** EER (equal error rate) measures how often the attacker fails to match the anonymized voice to the real speaker: 0 % means the attacker always wins, 50 % means the attacker is only guessing, so higher is more private. CER (character error rate) is the percentage of Khmer characters a speech-to-text model gets wrong on the anonymized audio, so lower means the words are better preserved. UTMOS is an automatic score of how natural the speech sounds, on a scale of 1 to 5.

---

## Methodology / Activities

The work is split into six parts, plus a learning phase at the start. Team members are not locked into one part. Two people can work on the same part, or one person can move to another part when it needs more help. The team leader checks this every week at the team meeting and moves people to where the work is.

**1. Learning phase (Oct to Dec 2026).** This topic is new to the team, so the first weeks are for learning. Each member learns the way that works best for them.
What we study: the main papers on the four anonymization methods (McAdams, kNN-VC, SSL-SAS and Private kNN-VC), material on how voice privacy is measured, and free online tutorials and code on digital audio, speech-to-text, speaker recognition and voice conversion.
How we learn: self-study with guidance from the advisor, plus one study session a week where one member explains a paper or shows a hands-on exercise. We keep a shared list of what each person has read.
What each member must finish: run one existing anonymization system on Khmer speech, and present one paper to the group.

**2. Work already done (1 to 15 Oct 2026).** Before the official start we listed the Khmer speech datasets that are free to use, checked their licences and how many speakers each one has, built a first version of the test set and the scoring scripts, and ran a first group of existing systems through them. So the project starts with a pipeline that already works, and we know where the weak points are.

**3. One shared pipeline.** Every system we test, old or new, is plugged into the same pipeline. It reads the same Khmer test audio and writes its scores in the same file format. This means all results can be compared fairly, and anyone can add a new system or re-run an old one without breaking someone else's work.

**4. The six parts of the work.**

**Part 1, Data and ethics.** Collect the open Khmer speech datasets (DDD Khmer speech, OpenSLR 42, iAny Khmer voice, FLEURS, and the oral-history interviews), plus English LibriSpeech for comparison. Check every licence. Split the data so that no speaker appears in both the training data and the test data, because otherwise the privacy score would be wrong. Decide which speakers go to the test set, which become the pool of target voices, and which train the attacker. Write a short description of the data. Prepare the ethics form needed before the listening test. Result: a clean Khmer test set, a data chapter for the report, and ethics approval.

**Part 2, Testing existing systems.** Take anonymization systems built for other languages that do not depend on the language (McAdams, kNN-VC, SSL-SAS, Private kNN-VC, OpenVoice, CosyVoice, Seed-VC, SALT). Plug each one into the shared pipeline and run it on the Khmer test set. Record how private, how understandable and how natural the output is. Result: a results table and a chart of privacy against quality for every system, so we can see which ones are worth improving.

**Part 3, Adapting a system to Khmer.** Take the best systems from Part 2 and change parts of them to suit Khmer. Ideas we will try: give the system a pool of Khmer voices to copy from instead of English voices; pick a target voice of the same gender as the speaker; fine-tune the part that turns features back into sound using Khmer speech; and change the timing of the speech using a Khmer forced aligner. Each change is tested against the version without it, so we know which changes actually help. Result: one Khmer-adapted system that we present as our main system, and a table of what helped and what did not.

**Part 4, Scoring and the attacker.** Build the three attackers used to measure privacy. The ignorant attacker is a normal speaker-recognition model that does not know the audio was changed. The lazy-informed attacker knows the audio was anonymized and anonymizes its own reference clips too, but is not retrained. The semi-informed attacker goes further and is retrained on anonymized speech so it learns to see through the anonymization. Today the semi-informed attacker is trained on English speech; this part retrains it on Khmer speech, using speakers that are not in the test set. Then every system is scored again with the new attacker, and we report how much the privacy score changed. Every score comes with a confidence interval so small differences are not over-read. Result: a Khmer-trained attacker, an updated leaderboard, and the evaluation chapter.

**Part 5, Listening test.** Automatic scores are useful but they are not the same as what people hear. We design a short online test where native Khmer speakers listen to anonymized clips from the main systems, rate how natural each one sounds, and type the words they hear. We recruit listeners on campus after ethics approval. Then we compare the human results with the automatic scores to see how well they agree. Result: listening-test results and a check on whether our automatic scores can be trusted.

**Part 6, Service and release.** Build a simple web service and API that runs the main system on the user's own machine, so no audio is ever uploaded or stored. Build a results website that shows the leaderboard and lets people hear examples. Publish the code, the test set and the scoring scripts on GitHub with documentation, so other people can score their own Khmer systems the same way. Coordinate the capstone report and the defence slides. Result: a running web service, a public test kit, and the final report.

**5. How we test.** For every system we report three things. Privacy: EER against each of the three attackers, where a higher number means the attacker fails more often. Word preservation: CER from a Khmer speech-to-text model, where a lower number means the words survived better. Naturalness: UTMOS, an automatic score from 1 to 5, later checked against the listening test. The final ranking is based on the privacy score against the strongest attacker, with word preservation and naturalness reported alongside.

**6. How the team works.** One team meeting a week, led by the team leader, where each part reports progress and people are moved if a part needs help. One check-in a week with the advisor. A shared task board where tasks are listed by part. One queue for long GPU jobs so that two people do not fight for the same machine. A dated progress log that records what was done and decided. A results registry that rebuilds the leaderboard from the results files automatically, so no number in the report is typed by hand.

---

## Project Milestone

Most of the technical work is scheduled in the first half of the project: the test of existing systems is done by the end of November 2026, the Khmer attacker before the December break, and the main system is frozen on 31 January 2027. February and March are kept for the listening test, the public release and the capstone report.

**Schedule of activities**

| Activity | Start | End |
|---|---|---|
| Work already done | 1 Oct 2026 | 15 Oct 2026 |
| Learning phase | 9 Oct 2026 | 20 Dec 2026 |
| Part 1: Data and ethics | 19 Oct 2026 | 20 Dec 2026 |
| Part 2: Testing existing systems | 19 Oct 2026 | 30 Nov 2026 |
| Part 3: Adapting a system to Khmer | 2 Nov 2026 | 31 Jan 2027 |
| Part 4: Scoring and the attacker | 9 Nov 2026 | 20 Dec 2026 |
| Part 5: Listening test | 11 Jan 2027 | 28 Feb 2027 |
| Part 6: Service and release | 1 Feb 2027 | 15 Mar 2027 |
| Capstone report writing | 18 Jan 2027 | 31 Mar 2027 |

The learning phase runs beside the first parts of the work, so study time is protected while the pipeline is built. The parts overlap on purpose: Part 3 needs the results of Part 2 to know which systems to adapt, and Part 4 needs anonymized audio from Parts 2 and 3 to train the attacker. Each milestone is a gate: the next phase starts only after the advisor has reviewed the deliverable.

**Milestones**

1. **M1, 15 Nov 2026.** Learning phase complete; every member has run one system and presented one paper.
2. **M2, 30 Nov 2026.** Results table and chart for the existing systems on the Khmer test set.
3. **M3, 20 Dec 2026.** Khmer-trained attacker finished and all systems re-scored with it.
4. **M4, 31 Jan 2027.** Khmer-adapted main system frozen, with the table of what helped; no more model changes after this date.
5. **M5, 28 Feb 2027.** Listening-test results from native Khmer listeners.
6. **M6, 31 Mar 2027.** Public release of code, test kit and web service; capstone report submitted and defended.

---

## Risks, Ethics and Limitations

The main risk is data, not computing power: open Khmer speech has very few labelled speakers, so every data split keeps speakers separate and every score is reported with a confidence interval.

| Risk | Likelihood | Mitigation |
|---|---|---|
| Too few Khmer speakers to train a strong attacker | High | Few labelled speakers remain once the test and target-pool speakers are set aside, so add pseudo-speakers separated from the oral-history interviews by diarization; also report the English-trained attacker for comparison |
| Systems built for English damage Khmer words | High | This is itself a finding of the project, measured with CER; the Khmer adaptation in Part 3 targets exactly this problem |
| Hard to recruit listeners | Medium | Start the ethics form in November, keep the test short, recruit on campus |
| Long GPU jobs stop or the laptop sleeps | Medium | One shared job queue, keep the lid open for overnight runs, save checkpoints, monitor disk space |
| A part of the work falls behind | Medium | Weekly status check at the team meeting; the leader moves people to the part that needs help early, not at the milestone |
| The team is new to the topic | Medium | Learning phase in the first weeks, a working pipeline from the work already done, weekly advisor check-ins |
| No Khmer emotion model exists, so we cannot measure whether emotion is preserved | Certain | Stated as a limitation; pitch similarity is reported as a partial substitute |

**Ethics.** All speech data is open-licensed (CC-BY-SA-4.0 or CC-BY-4.0) and used within its licence. The oral-history interviews are CC-BY-NC-SA-4.0, so they are used for research only and never inside a commercial version of the service. The listening test collects no personal data beyond age range and native language, and participants can stop at any time. The web service processes audio on the device and stores nothing. Anonymized voices are never used to imitate a real person.
