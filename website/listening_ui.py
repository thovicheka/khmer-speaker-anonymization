"""W7: the "Listening test" tab (lab mode only). Logic and storage are in listening.py.

One rater = one browser session (gr.State). Each answer is written to disk as soon as it is given, so a closed tab
loses nothing that was already answered. Reloading the page starts a new session (new rater code).
"""

from __future__ import annotations

import gradio as gr

import listening

# Khmer strings: [verify] all of them with a native speaker before the first real session.
KM = {
    "tab": "តេស្តស្ដាប់",
    "nat_q": "តើសំឡេងនេះស្ដាប់ទៅធម្មជាតិប៉ុណ្ណា?",
    "nat_1": "មិនធម្មជាតិទាល់តែសោះ", "nat_5": "ធម្មជាតិទាំងស្រុង",
    "int_q": "តើអ្នកស្ដាប់យល់ខ្លឹមសារបានច្បាស់ប៉ុណ្ណា?",
    "int_1": "ស្ដាប់មិនយល់សោះ", "int_5": "ស្ដាប់យល់ទាំងស្រុង",
    "sim_q": "តើអ្នកនិយាយក្នុង B ជាមនុស្សតែមួយនឹង A ដែរឬទេ?",
    "sim_1": "មនុស្សផ្សេងគ្នា", "sim_5": "មនុស្សតែមួយ",
    "native": "ខ្ញុំជាអ្នកនិយាយភាសាខ្មែរជាភាសាកំណើត",
    "consent": "ខ្ញុំយល់ព្រមចូលរួម",
}


def _scale(lo_en, lo_km, hi_en, hi_km):
    return [(f"1 · {lo_en} · {lo_km}", 1), ("2", 2), ("3", 3), ("4", 4), (f"5 · {hi_en} · {hi_km}", 5)]


NAT = _scale("totally unnatural", KM["nat_1"], "totally natural", KM["nat_5"])
INT = _scale("totally unintelligible", KM["int_1"], "totally intelligible", KM["int_5"])
SIM = _scale("different speakers", KM["sim_1"], "the same speaker", KM["sim_5"])

# Role-play adapted from the VoicePrivacy 2022 evaluation plan §5.3 (arXiv 2203.12468).
ROLE_PLAY = """Imagine you work at a TV or radio station. You want to broadcast an interview with a person who does
not want to be recognized, so their voice is changed with automatic tools. Some tools hide the person well but
make the speech sound unnatural or hard to understand; then the audience complains. Your job is to judge these tools."""

PART1 = f"""**Part 1 of 2: voice quality.** Listen to the recording (you may replay it). Then answer two questions:
**how natural** does the voice sound, and **how easy is it to understand** what is said?
There is no text to compare with; just judge what you hear.
<span class="km">{KM['nat_q']} · {KM['int_q']}</span>"""

PART2 = f"""**Part 2 of 2: same person?** **A** is the real voice of a person (not changed). **B** may be the same
person or someone else, and may be changed by a tool. Listen to both. **Is the speaker in B the same person as in A?**
Judge the voice only, not the words. <span class="km">{KM['sim_q']}</span>"""


def _intro(plan) -> str:
    n = len(plan["raters"][0])
    return f"""**Thank you for helping!** You will hear short Khmer recordings. Some are real voices, some were changed
by voice-anonymization systems that try to hide who is speaking. There are **{n} short questions** in two parts,
about **{plan['estimate_minutes']:.0f} minutes**. Please use **headphones** in a quiet place if you can, and keep
the volume the same during the whole test.

{ROLE_PLAY}

**Your data.** We store only your answers, a random code, and whether you used headphones: no name, no email, no
recording of your voice. The answers are used for a master's capstone project (CADT, Khmer voice privacy) and
reported only as averages. You can stop at any time; answers you already gave are kept. If you want them deleted
later, send the student the code shown at the start of the test.
"""


def build_tab(plan: dict | None, data_dir=None, root=None, sources_md: str = ""):
    """Create the tab contents inside an open gr.Tab(). `sources_md`: where the recordings come from (dataset links)."""
    data_dir = data_dir or listening.DATA_DIR
    root = root or listening.loader.REPO_DIR
    gr.Markdown(f"## Listening test · <span class='km'>{KM['tab']}</span>")
    if plan is None:
        gr.Markdown("_No listening plan yet. The organizer creates one with "
                    "`.venvs/website/bin/python website/listening.py plan`, then restarts the lab._")
        return

    sess = gr.State(None)
    with gr.Column(visible=True) as intro_col:
        gr.Markdown(_intro(plan) + (f"\n\n<small>{sources_md}</small>" if sources_md else ""))
        native = gr.Checkbox(label=f"I am a native Khmer speaker · {KM['native']}")
        consent = gr.Checkbox(label=f"I have read the text above and agree to take part · {KM['consent']}")
        phones = gr.Radio([("Headphones", "yes"), ("Loudspeakers", "no")], label="I will listen with")
        start = gr.Button("Start the test", variant="primary")
        start_msg = gr.Markdown()
    with gr.Column(visible=False) as item_col:
        progress = gr.Markdown()
        instr = gr.Markdown(elem_classes=["note"])
        audio_a = gr.Audio(type="filepath", interactive=False, buttons=[], label="Recording", elem_classes=["lt-audio"])
        audio_b = gr.Audio(type="filepath", interactive=False, buttons=[], label="B", visible=False,
                           elem_classes=["lt-audio"])
        nat = gr.Radio(NAT, label="How natural does the voice sound?")
        intel = gr.Radio(INT, label="How easy is it to understand what is said?")
        sim = gr.Radio(SIM, label="Is the speaker in B the same person as in A?", visible=False)
        nxt = gr.Button("Next", variant="primary")
        msg = gr.Markdown()
    with gr.Column(visible=False) as done_col:
        done_md = gr.Markdown()

    item_outputs = [progress, instr, audio_a, audio_b, nat, intel, sim, msg]

    def show_item(s, note=""):
        it = s["items"][s["pos"]]
        pair = it["block"] == "pair"
        n_q = sum(1 for x in s["items"] if x["block"] == "quality")
        part_start = s["pos"] == n_q and pair
        return [
            f"Your code: `{s['rater_id']}` · question **{s['pos'] + 1} of {len(s['items'])}**",
            ("🔔 **Part 2 starts now. New task:**  \n" if part_start else "") + (PART2 if pair else PART1),
            gr.Audio(value=it["a"]["file"], label="A: the real person" if pair else "Recording"),
            gr.Audio(value=it["b"]["file"] if pair else None, visible=pair, label="B: same person?"),
            gr.Radio(value=None, visible=not pair),
            gr.Radio(value=None, visible=not pair),
            gr.Radio(value=None, visible=pair),
            note,
        ]

    def on_start(native_ok, consent_ok, phones_v, s):
        if s is not None:   # double click: keep the running session
            return [gr.update()] * 4 + show_item(s)
        if not (native_ok and consent_ok and phones_v):
            return ([s, gr.update(), gr.update(),
                     "⚠️ Please tick both boxes and choose headphones or loudspeakers. This test is for native "
                     "Khmer speakers."] + [gr.update()] * len(item_outputs))
        s = listening.start_session(plan, headphones=phones_v == "yes", root=root, data_dir=data_dir)
        return [s, gr.Column(visible=False), gr.Column(visible=True), ""] + show_item(s)

    start.click(on_start, [native, consent, phones, sess], [sess, intro_col, item_col, start_msg] + item_outputs,
                concurrency_limit=None)

    def played(side):
        def f(s):
            if s is not None:
                s["plays"][side] += 1
            return s
        return f

    audio_a.play(played("a"), sess, sess, concurrency_limit=None, show_progress="hidden")
    audio_b.play(played("b"), sess, sess, concurrency_limit=None, show_progress="hidden")

    def on_next(s, n, i, sm):
        keep = [gr.update()] * len(item_outputs)
        if s is None:
            return [s, gr.update(), gr.update(), gr.update()] + keep
        it = s["items"][s["pos"]]
        pair = it["block"] == "pair"
        missing = []
        if s["plays"]["a"] == 0:
            missing.append("play **A**" if pair else "play the recording")
        if pair and s["plays"]["b"] == 0:
            missing.append("play **B**")
        if pair and sm is None:
            missing.append("choose a rating")
        if not pair and (n is None or i is None):
            missing.append("answer both questions")
        if missing:
            keep[-1] = "⚠️ Please " + " and ".join(missing) + " first."
            return [s, gr.update(), gr.update(), gr.update()] + keep
        ratings = {"similarity": sm} if pair else {"naturalness": n, "intelligibility": i}
        if listening.record_answer(s, ratings, data_dir=data_dir):
            done = (f"## Thank you! · <span class='km'>អរគុណ!</span>\nAll {len(s['items'])} answers are saved. "
                    f"Your code: `{s['rater_id']}` (only needed if you want your answers deleted). "
                    "You can close this page.")
            return [s, gr.Column(visible=False), gr.Column(visible=True), done] + keep
        return [s, gr.update(), gr.update(), gr.update()] + show_item(s)

    nxt.click(on_next, [sess, nat, intel, sim], [sess, item_col, done_col, done_md] + item_outputs,
              concurrency_limit=None)
