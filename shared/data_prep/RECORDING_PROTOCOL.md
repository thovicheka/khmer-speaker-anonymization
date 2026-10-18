# Own Khmer recordings: protocol and consent form (TASKS D6 / H4) — **DRAFT**

*AGENT-D, 2026-10-07. A draft for the user and the advisor (Mr. HIM Soklong) to change and approve. Nothing here has been approved yet, and no one may be recorded before that. Whether CADT requires ethics approval is an open question (`research/02` EL-2) [verify].*

## 1. Why we record
Open, consented, speaker-labelled Khmer speech gives only 64 adult evaluation speakers, and every open corpus has its own problem (SLR42: gender labels; iAny: per-device IDs, phone audio; DDD: the CER model was trained on it). A small set we record ourselves, with known gender and age and explicit consent, is the cleanest data the thesis can have (`research/02` §5.2 option B; `shared/sets/EVAL_V2_PROPOSAL.md`).

**Use:** evaluation speakers for a later set version (EER + CER), and, only where the speaker agrees, listening-test or demo-site clips. Never target-pool voices and never attacker training (roles stay disjoint).

## 2. Who
- Adults **18 or older**, Khmer as first language. No one under 18 (the iAny minors question, H3, does not apply here: we simply do not record minors).
- **Target 15–40 speakers, half women and half men**, several age bands (18–25, 26–45, 46–59, 60+, the DDD bands) and regions if possible.
- Participation is voluntary, unpaid unless the advisor decides otherwise [verify], and can be withdrawn (§6).

## 3. What each person reads (~10 min per person)
1. **The 86 iAny sentences** (`shared/data_prep/own_recording_sentences.csv`; median read time ≈ 4.6 min in total). Same sentences as iAny, so our trials stay text-controlled and comparable with iAny. Order: shuffled per speaker with a fixed seed (written in the session log), so fatigue does not always hit the same sentences. Some prompts are odd for adults (e.g. `numbers-01` "I am fourteen years old this year"); read them as written. The prompts come from a CC-BY-SA-4.0 dataset: credit E-KHMER Technology / iAny when the list is published.
2. **Optional: 1 minute of free speech** on a neutral topic (e.g. "describe your hometown"). Not used for CER (no reference text); useful for the listening test. Ask speakers not to say names, addresses or other personal details.

Minimum for evaluation: **13 usable sentences** (3 enrollment + 10 trials, each ≥ 2 s). Reading all 86 gives spare clips.

## 4. How to record
| Item | Rule |
|---|---|
| Room | quiet indoor room, doors/windows closed, no fan or TV; the same room for everyone if possible |
| Device | **one device type for everyone** (e.g. the same smartphone model or one USB microphone), so device is not confounded with speaker. Record the model in the session log |
| Format | WAV (or lossless), **≥ 16 kHz, mono, 16-bit**; no noise suppression, no automatic gain if the app allows |
| Position | microphone ~20–30 cm from the mouth, slightly to the side (no breath pops) |
| Takes | one file per sentence, named `<speaker_code>_<sentence_id>.wav`; re-record a sentence if it is misread, cut off, clipped or noisy |
| Check | after the session: listen to 3 random files, check that nothing clips (peak < 0 dBFS) and that silence is quiet |
| Time | ~20 min per person including consent and the check (`research/02` DR-8 estimate) |

## 5. What we store
- **Audio:** `data/own_v1/raw/<speaker_code>/…` on the user's Mac (git-ignored, never committed); later processed by `shared/io.py` like every other set.
- **Metadata** (`data/own_v1/speakers.csv`): `speaker_code` (random, e.g. `own-7f3a`), self-reported gender (female / male / other / prefer not to say), age band, region of origin, device, date, consent options (§6 items 3–6 as yes/no). **No names, phone numbers or ID numbers in any data file.**
- **Consent forms** (paper or signed PDF) with the name ↔ code link: kept separately from the audio (locked drawer or encrypted folder), seen only by the user and the advisor.
- **Retention:** until the thesis is graded + [period set by the advisor] [verify], then the raw audio and the name ↔ code link are deleted, except clips the speaker allowed to be published.
- **No upload** to any cloud service, Hugging Face or the website without the matching consent option and the user's explicit OK (TASKS §0.6).

## 6. Consent form (English draft; a Khmer translation is needed, ideally checked by a second Khmer speaker)

> **Khmer Speaker Anonymization research project: consent to be recorded**
>
> Researcher: [student name], Master's programme, CADT. Supervisor: Mr. HIM Soklong (CADT/IDRI). Contact: [email / phone].
>
> **What the project is about.** We study methods that change a voice so that the speaker cannot be recognized while the words stay understandable ("voice anonymization"). To test these methods on Khmer, we need recordings of people reading short Khmer sentences.
>
> **What you will do.** Read about 86 short sentences aloud (about 10 minutes), and, if you want, speak freely for 1 minute. Please do not say your name or other personal details in the recording.
>
> **What we will do with the recordings.** Computer programs will change your voice, and we will measure (a) whether a speaker-recognition program can still match the changed voice to you and (b) whether a speech-recognition program can still read the words. Your recordings are stored without your name, under a code. Your name appears only on this form, which is kept separately.
>
> **Your choices** (tick YES or NO for each; you can take part even if you answer NO to items 3–6):
>
> | # | | YES | NO |
> |---|---|---|---|
> | 1 | I agree to take part and to be recorded. | ☐ | ☐ |
> | 2 | My recordings may be used for the research described above and the resulting master's thesis (results are reported only as numbers, never with my name). | ☐ | ☐ |
> | 3 | **Anonymized** (voice-changed) versions of my recordings may be played on the project's demonstration website and in presentations. | ☐ | ☐ |
> | 4 | My **original** (unchanged) voice may be played on the project's demonstration website and in presentations. | ☐ | ☐ |
> | 5 | My recordings may be used in a listening test, where other volunteers listen to them and rate them. | ☐ | ☐ |
> | 6 | My recordings (under a code, without my name) may be released as an open research dataset under the CC-BY-SA-4.0 licence, which allows others to reuse them. I understand that a released recording cannot be fully withdrawn once others have copied it. | ☐ | ☐ |
>
> **Risks.** Your voice is personal (biometric) information: people who know you might recognize your original voice if it is played (items 4 and 6). If you say NO to items 4 and 6, your original voice is never shown outside the research team.
>
> **Withdrawing.** You can stop at any time during the recording. Until [date, e.g. 2026-10-25] you can ask us to delete your recordings, without giving a reason, by contacting [contact]. After that date, results that already include your recordings may stay in the thesis as numbers, but your audio will still be deleted on request.
>
> **I confirm that I am 18 years or older.** ☐
>
> Name: ____________  Signature: ____________  Date: ____________  Speaker code (filled in by the researcher): own-______
>
> Researcher signature: ____________

## 7. Checklist before the first recording
1. Advisor approves this protocol and the form; CADT ethics requirement clarified (EL-2) [verify].
2. Khmer translation of the form done and checked.
3. Device chosen and tested (3 test files through `shared/io.py`, listen).
4. Session log template ready (speaker code, device, room, shuffle seed, re-recorded sentences, notes).
5. AGENT-D adds the speakers to `roles.csv` in a **new** version (e.g. as part of eval_v2 or `own_v1`) after a LEAD go; nothing is added to frozen v1 files.
