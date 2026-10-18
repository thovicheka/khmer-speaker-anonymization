# TEAM.md: Khmer Speaker Anonymization, team roles (beginner guide)

*Written 2026-10-07. For teammates who are new to speech AI. The detailed task lists are in `TASKS.md`; each role below is also one Claude agent tab (AGENT-D, -A, -B, -E).*

## What is this project?

Your voice is like a fingerprint: people, and computers, can recognize you from it. This project builds and tests tools that **disguise who is speaking in a Khmer recording while keeping the words understandable**. This is called **speaker anonymization**.

Think of a TV interview where a witness's voice is disguised. We want a disguise that is:
- **strong**, so nobody can tell who it is;
- **clear**, so you can still understand every word;
- **natural**, so it doesn't sound like a robot.

Almost all research on this is in English. Nobody has tested it on Khmer, and that is our contribution. Deadline: **October 31, 2026**. Advisor: Mr. HIM Soklong (CADT/IDRI).

### The three research questions in plain words
- **RQ1** (role 2): do foreign voice-disguise tools work on Khmer?
- **RQ2** (role 4): do they still work against a *smart* attacker?
- **RQ3** (role 3): can we make them work *better* for Khmer?

### How the roles connect
```
     Role 1 (Data)
  gives clean recordings to everyone
          │
    ┌─────┴─────┐
    ▼           ▼
 Role 2      Role 3
 (test       (improve
 foreign     for Khmer)
 tools)
    │           │
    └─────┬─────┘
          ▼
     Role 4 (Judge)
 scores everything the same fair way
```

---

## Role 1: Data lead 📦 (AGENT-D)
**In one sentence:** you're in charge of the recordings the whole team uses.

**Analogy:** you're the kitchen's ingredient buyer. If the ingredients are bad, or stolen, every dish fails, however good the cooks are.

**What you'll do:**
1. **Look for more Khmer speech recordings** online, on sites like Hugging Face and OpenSLR.
2. **Check each dataset** before we use it:
   - Licence: are we legally allowed to use it?
   - Consent: did the speakers agree to their voices being shared?
   - Speaker labels: does it tell us *who* is speaking in each clip? We need that.
   - Overlap: is it just a copy of a dataset we already have?
3. **Add more speakers from iAny** to the test set. More test speakers makes the results more trustworthy.
4. **SLR42 gender check:** listen to the 16 SLR42 speakers and confirm whether each is male or female. The dataset's labels may be wrong.
5. **Maintain the speaker list (`shared/sets/roles.csv`)** so no person appears in two roles. For example, nobody can be both a test speaker and a voice the system copies.

**You hand over:** a clean list of datasets and speakers, and the "Data" chapter of the report (`research/07_data_chapter.md`).

**Good fit if:** you're careful, organized, and like reading documentation. Little coding needed.

**Words you'll meet:**
- **Dataset:** a collection of recordings, usually with text transcripts.
- **Speaker ID:** a label saying which person is talking in each clip.
- **Licence (CC-BY / CC-BY-SA):** rules for reusing data. CC-BY means "use it, but credit the author". CC-BY-SA adds "and share your results under the same rules".
- **Leakage:** when the same person or sentence appears in two places that should be separate. That makes results look better than they really are, like a student who saw the exam questions in advance.
- ⚠️ **Don't scrape** (auto-download) voices from YouTube or Facebook. This is a *privacy* project, so using people's voices without permission would contradict our own argument.

---

## Role 2: Track A lead (existing foreign systems) 🌍 (AGENT-A)
**In one sentence:** you test voice-disguise tools that were built for other languages and see how well they work on Khmer.

**Analogy:** you're a product tester. You take tools made for English or Chinese, try them on Khmer, and write a report on what breaks and *why*.

**What you'll do:**
1. **Run the remaining tools** on our Khmer test clips:
   - **Seed-VC**: a voice-conversion tool (its run stopped half-way and must be resumed).
   - **OpenVoice v2** (task A7): copies the "tone colour" of a voice.
   - **CosyVoice 2** (task A8): a Chinese voice-conversion system.
   - **VPC 2024 baseline** (task A10): a reference system from an international competition.
   - **English sanity check** (task A11): run our pipeline on English and compare with published numbers, to show our measurements are trustworthy.
2. **Explain failures.** For example, Private kNN-VC makes Khmer almost impossible to understand (113.6 % character error) because one of its parts was trained only on English sounds.
3. **Build the comparison table** of all the foreign tools.

**You hand over:** the main comparison table and an explanation of why each tool succeeds or fails on Khmer (`research/05_existing_systems_survey.md`). That answers **RQ1**.

**Good fit if:** you like running code, trying tools, and asking "why did that happen?"

**Words you'll meet:**
- **Voice conversion (VC):** changing a recording so it sounds like a different person said it.
- **Target voice:** the person the system makes you sound like.
- **Target pool:** the collection of voices the system can choose from.
- **Run "as released":** use the tool exactly as its authors published it, with no changes. That's what makes the comparison fair.
- **kNN-VC, McAdams, SSL-SAS, SALT:** names of existing tools, already tested.

---

## Role 3: Track B lead (adapting to Khmer) 🇰🇭 (AGENT-B)
**In one sentence:** you improve the tools so they work *better* for Khmer. This is the "our invention" part of the project.

**Analogy:** Role 2 tests imported cars on Cambodian roads. You modify the car for Cambodian roads.

**What you'll do:**
1. **Khmer target voices** (done, now analyse it): use *Khmer* speakers as the voices we convert into, instead of English ones. Early results show this helps on both privacy and clarity.
2. **Khmer rhythm model** (task B3): people's speaking rhythm also identifies them. One tool disguises rhythm with an English model, which breaks Khmer; we built a Khmer version and now need to run it.
3. **Khmer vocoder fine-tune** (task B6): the **vocoder** is the part that turns the system's internal numbers back into sound. Ours learned only from English, so we **fine-tune** it on Khmer speech using a GPU.
4. Smaller experiments: Khmer "average voices" for SSL-SAS (B4), tuned McAdams settings (B5).

**You hand over:** proof, with numbers, of which Khmer changes help (`research/06_khmer_adaptation_methods.md`). That answers **RQ3**.

**Good fit if:** you're comfortable with Python and want to learn model training.

**Words you'll meet:**
- **Fine-tune:** take a model someone already trained and train it a bit more on our data so it adapts. Like a chef from France learning Khmer food: they don't start from zero.
- **GPU:** a powerful graphics chip that makes training fast. We use Google Colab or Kaggle.
- **Model / weights:** the trained "brain" of a system. Weights are the numbers it learned.
- **Control experiment:** change only *one thing* so you know that thing caused the difference. Example: same system, same settings, only the target voices switched from English to Khmer.

---

## Role 4: Evaluation lead (the judge) ⚖️ (AGENT-E)
**In one sentence:** you make sure every number the team reports is honest and fair.

**Analogy:** you're the referee and exam marker. Everyone uses *your* exam, and you decide whether a result is real or just luck.

**What you'll do:**
1. **Maintain the scoring code (the "harness")**: the shared program that grades every system the same way.
2. **Build a smarter attacker** (task E1). The **attacker** is a program that tries to recognize who's speaking. Right now it is "naive". You train a smarter one that has *studied* disguised voices, like a detective who knows the disguise tricks. Many tools that look safe fail against it.
3. **Statistics:** check whether "System X beats System Y" is a real difference or just luck (confidence intervals, significance tests).
4. **Listening test (MOS):** ask 10–20 real people to listen to clips and rate how natural they sound from 1 to 5.

**You hand over:** trustworthy scores for every system (`research/08_evaluation.md`), and the answer to **RQ2**: does the privacy hold up against a smarter attacker?

**Good fit if:** you like maths and statistics, being careful, and catching mistakes.

**Words you'll meet:**
- **EER (Equal Error Rate):** the main *privacy* score: how often the attacker gets it wrong. **50 % = perfect disguise** (the attacker is flipping a coin). **0 % = no disguise.** Original Khmer audio scores about 2 %.
- **CER (Character Error Rate):** the *clarity* score. A Khmer speech-recognition program writes down what it hears, and we count the wrong characters. **Lower is better.** Original audio is about 7.6 %. We use characters, not words, because Khmer has no spaces between words.
- **UTMOS:** a computer's estimate of how natural the audio sounds, 1–5.
- **MOS (Mean Opinion Score):** the same 1–5 rating, but from real humans.
- **ECAPA:** the speaker-recognition model we use as the attacker.
- **Confidence interval:** a range like "45 % ± 3 %" that shows how sure we are about a number.

---

## For the project owner: running the 4 agents

Each role is a Claude Code tab with its own instructions (`scripts/agent.sh`). The agents coordinate through `TASKS.md` (who owns which task and which files), take turns on the Mac's GPU with `.gpu.lock`, and log their work in `PROGRESS.md`. You work from the **main tab** (the lead): you read their updates, answer the questions they leave in `TASKS.md` §5 ("Human tasks"), and commit.

```bash
scripts/start_agents_kitty.sh            # all four (D A B E) in one kitty window, 2x2 grid
scripts/agent.sh D --go                  # or one agent per terminal tab: D, A, B or E
scripts/agent.sh D                       # later: resume that agent's previous conversation
```

Things only you can do (§5): listen to the SLR42 clips (H6), recruit listeners (H7), run the Colab GPU notebooks the agents prepare (H8), ask the advisor (H3), commit (H1).
