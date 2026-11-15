"""Hand-written content for the systems site (AGENT-W, 2026-11-10).

Everything here is prose and diagram specs. **No result numbers are typed in here**: a placeholder such as
``{cer}`` (this system's metric) or ``{a_en_knnvc.eer_semi}`` (another system's metric) is filled from
``results/<id>/metrics.json`` at build time (``rtf`` comes from ``system.json``). Numbers that do appear literally
are quoted from a repo document, and the sentence names that document (paired differences, dev sweeps,
smoke tests).

Claims come from the repo docs listed in each entry's ``sources``. Anything not confirmed there carries
"[verify]" (in the text, or ``verify=True`` on a diagram block, which prints "[verify]" on the block).

How to add a system: see ``website/systems_site/README.md``.
"""

# --------------------------------------------------------------------------------------------------
# Languages: the colour of each diagram block = the language of the data its part was trained on.
# Only three hues are used (the dataviz rule: at most 3 categorical hues that stay distinguishable for
# colour-blind readers); the others use a hatch texture, plain grey or a dashed outline. Every block also
# prints its language as text, so colour is never the only cue.
# --------------------------------------------------------------------------------------------------
LANGS = {
    "en": {"tag": "English data", "legend": "Trained on English"},
    "zh": {"tag": "Chinese data", "legend": "Trained on Chinese"},
    "km": {"tag": "Khmer data", "legend": "Trained on (or made of) Khmer"},
    "multi": {"tag": "Multilingual data", "legend": "Multilingual (Khmer not included unless stated)"},
    "none": {"tag": "No training", "legend": "No training (fixed rule or signal processing)"},
    "unknown": {"tag": "Training data unclear", "legend": "Training language not documented in our repo"},
}

# Family names (from research/05 R.2 / R.3 and research/09 §14.3).
FAMILIES = {
    "dsp": "Signal processing (DSP)",
    "frame": "Frame-matching voice conversion (kNN-VC family)",
    "frame_dur": "Frame matching + rhythm anonymization",
    "ssl": "Disentangle + pseudo-speaker (SSL features)",
    "asrbn": "Disentangle (English ASR bottleneck)",
    "zeroshot": "Zero-shot voice conversion",
    "codec": "Neural-codec language model",
    "cascade": "ASR → TTS cascade",
    "reference": "Reference (no anonymization)",
}

IN = {"id": "in", "col": 0, "row": 0, "kind": "io", "label": "Khmer speech\n(input)"}


def _out(col, row=0):
    return {"id": "out", "col": col, "row": row, "kind": "io", "label": "Anonymized\nspeech"}


# --------------------------------------------------------------------------------------------------
# Base diagrams. Block fields: id, col, row (row may be negative = drawn above the main line), label
# (\n = new line), sub (small text, \n allowed), lang (key of LANGS), tag (optional custom language text),
# verify (bool), kind ("io" | "data" | default block). Edges: (from, to).
# --------------------------------------------------------------------------------------------------
KNNVC = {
    "blocks": [
        IN,
        {"id": "enc", "col": 1, "row": 0, "label": "WavLM-Large\nlayer 6", "sub": "1 vector per 20 ms\n(SSL features)", "lang": "en"},
        {"id": "knn", "col": 2, "row": 0, "label": "kNN matching", "sub": "each vector → mean of\n4 nearest target vectors", "lang": "none"},
        {"id": "voc", "col": 3, "row": 0, "label": "HiFi-GAN vocoder", "sub": "prematched, trained on\nLibriSpeech", "lang": "en"},
        _out(4),
        {"id": "pool", "col": 2, "row": 1, "label": "Target-voice pool", "sub": "40 LibriSpeech voices;\n1 random per recording", "lang": "en"},
    ],
    "edges": [("in", "enc"), ("enc", "knn"), ("knn", "voc"), ("voc", "out"), ("pool", "knn")],
}

SALT = {
    "blocks": [
        IN,
        {"id": "enc", "col": 1, "row": 0, "label": "WavLM-Base", "sub": "1 vector per 20 ms\n(SSL features)", "lang": "en"},
        {"id": "knn", "col": 2, "row": 0, "label": "kNN matching, mixed", "sub": "4 voices, random weights\n→ a voice of nobody", "lang": "none"},
        {"id": "voc", "col": 3, "row": 0, "label": "HiFi-GAN vocoder", "sub": "SALT's prematched\nvocoder", "lang": "unknown", "verify": True},
        _out(4),
        {"id": "pool", "col": 2, "row": 1, "label": "Target-voice pool", "sub": "20 LibriSpeech voices;\nnew mix per recording", "lang": "en"},
    ],
    "edges": [("in", "enc"), ("enc", "knn"), ("knn", "voc"), ("voc", "out"), ("pool", "knn")],
}

PRIVATE_KNNVC = {
    "blocks": [
        IN,
        {"id": "enc", "col": 1, "row": 0, "label": "WavLM-Large", "sub": "SSL features\n(layers 6 and 24)", "lang": "en"},
        {"id": "match", "col": 3, "row": 0, "label": "Phone-wise matching", "sub": "nearest of 16 centres\nof the same phone", "lang": "none"},
        {"id": "voc", "col": 4, "row": 0, "label": "HiFi-GAN vocoder", "sub": "from the authors'\nrelease", "lang": "en", "verify": True},
        _out(5),
        {"id": "phone", "col": 2, "row": 1, "label": "Phone predictor", "sub": "which sound is this?\n41 English phones", "lang": "en"},
        {"id": "dur", "col": 3, "row": 1, "label": "Duration predictor", "sub": "new length per phone\n0.7 predicted + 0.3 real", "lang": "en"},
        {"id": "pool", "col": 3, "row": -1, "label": "Target voices", "sub": "4 LibriTTS speakers,\nsame gender, random", "lang": "en"},
    ],
    "edges": [("in", "enc"), ("enc", "match"), ("match", "voc"), ("voc", "out"), ("enc", "phone"),
              ("phone", "dur"), ("dur", "match"), ("pool", "match")],
}

SSLSAS = {
    "blocks": [
        IN,
        {"id": "enc", "col": 1, "row": 0, "label": "HuBERT-base\nsoft units", "sub": "what was said\n(200 units, 20 ms)", "lang": "en"},
        {"id": "voc", "col": 3, "row": 0, "label": "HiFi-GAN vocoder", "sub": "trained on\nLibriTTS-clean-100", "lang": "en"},
        _out(4),
        {"id": "f0", "col": 1, "row": 1, "label": "Pitch (F0)", "sub": "YAAPT tracker;\noriginal contour kept", "lang": "none"},
        {"id": "spk", "col": 1, "row": 2, "label": "ECAPA speaker\nvector", "sub": "NII's released model", "lang": "unknown", "verify": True},
        {"id": "pseudo", "col": 2, "row": 2, "label": "Pseudo-speaker", "sub": "average of far-away\nvoices; 1 per speaker", "lang": "none"},
        {"id": "pool", "col": 2, "row": 3, "label": "Pseudo-speaker pool", "sub": "1,160 LibriTTS voices;\n200 farthest → 100 avg", "lang": "en"},
    ],
    "edges": [("in", "enc"), ("enc", "voc"), ("voc", "out"), ("in", "f0"), ("f0", "voc"), ("in", "spk"),
              ("spk", "pseudo"), ("pseudo", "voc"), ("pool", "pseudo")],
}

MCADAMS = {
    "blocks": [
        IN,
        {"id": "lpc", "col": 1, "row": 0, "label": "LPC analysis", "sub": "vocal-tract filter\nper 20 ms frame", "lang": "none"},
        {"id": "warp", "col": 2, "row": 0, "label": "Move the formants", "sub": "pole angle φ → φ^α", "lang": "none"},
        {"id": "syn", "col": 3, "row": 0, "label": "Re-synthesis", "sub": "warped filter +\noriginal excitation", "lang": "none"},
        _out(4),
        {"id": "alpha", "col": 2, "row": -1, "label": "Coefficient α", "sub": "α ~ U(0.5, 0.9),\nnew per recording", "lang": "none"},
    ],
    "edges": [("in", "lpc"), ("lpc", "warp"), ("warp", "syn"), ("syn", "out"), ("alpha", "warp")],
}

VPC_B5 = {
    "blocks": [
        IN,
        {"id": "asr", "col": 1, "row": 0, "label": "ASR bottleneck", "sub": "wav2vec2 + TDNN-F,\nLibriSpeech ASR", "lang": "en"},
        {"id": "vq", "col": 2, "row": 0, "label": "Vector quantizer", "sub": "squeezed into\n48 sound codes", "lang": "en"},
        {"id": "voc", "col": 3, "row": 0, "label": "HiFi-GAN vocoder", "sub": "speaks the codes in\nthe chosen voice", "lang": "en"},
        _out(4),
        {"id": "f0", "col": 1, "row": 1, "label": "Pitch (F0)", "sub": "YAAPT tracker;\noriginal contour kept", "lang": "none"},
        {"id": "spk", "col": 3, "row": -1, "label": "One-hot target voice", "sub": "1 of 247 training\nspeakers, random", "lang": "en", "verify": True},
    ],
    "edges": [("in", "asr"), ("asr", "vq"), ("vq", "voc"), ("voc", "out"), ("in", "f0"), ("f0", "voc"), ("spk", "voc")],
}

SEEDVC_V2 = {
    "blocks": [
        IN,
        {"id": "enc", "col": 1, "row": 0, "label": "HuBERT-large\n+ ASTRAL quantizer", "sub": "compact content\ntokens", "lang": "en"},
        {"id": "ar", "col": 2, "row": 0, "label": "Autoregressive\nmodel", "sub": "regenerates rhythm\nand accent", "lang": "unknown"},
        {"id": "dit", "col": 3, "row": 0, "label": "Diffusion\ntransformer", "sub": "paints speech in an\n'average voice'", "lang": "unknown"},
        {"id": "voc", "col": 4, "row": 0, "label": "BigVGAN vocoder", "sub": "22.05 kHz audio", "lang": "unknown"},
        _out(5),
    ],
    "edges": [("in", "enc"), ("enc", "ar"), ("ar", "dit"), ("dit", "voc"), ("voc", "out")],
}

OPENVOICE = {
    "blocks": [
        IN,
        {"id": "enc", "col": 1, "row": 0, "label": "Flow encoder", "sub": "removes the source\ntone colour", "lang": "unknown"},
        {"id": "dec", "col": 2, "row": 0, "label": "Flow decoder", "sub": "adds the target\ntone colour", "lang": "unknown"},
        _out(3),
        {"id": "sce", "col": 1, "row": 1, "label": "Tone-colour\nextractor", "sub": "measures the\nsource timbre", "lang": "unknown"},
        {"id": "tgt", "col": 1, "row": -1, "label": "Target voice", "sub": "random LibriSpeech\nspeaker, ~20 s", "lang": "en"},
        {"id": "tce", "col": 2, "row": -1, "label": "Tone-colour\nextractor", "sub": "measures the\ntarget timbre", "lang": "unknown"},
    ],
    "edges": [("in", "enc"), ("enc", "dec"), ("dec", "out"), ("in", "sce"), ("sce", "enc"), ("tgt", "tce"), ("tce", "dec")],
}

COSYVOICE = {
    "blocks": [
        IN,
        {"id": "tok", "col": 1, "row": 0, "label": "Speech tokenizer v1", "sub": "supervised, 25 Hz;\nzh/en/ja/yue/ko", "lang": "multi", "tag": "Multilingual, no Khmer"},
        {"id": "flow", "col": 2, "row": 0, "label": "Flow-matching\ndecoder", "sub": "regenerates speech\nin the prompt voice", "lang": "multi", "verify": True},
        {"id": "voc", "col": 3, "row": 0, "label": "HiFT vocoder", "sub": "22.05 kHz audio", "lang": "multi", "verify": True},
        _out(4),
        {"id": "tgt", "col": 1, "row": -1, "label": "Prompt voice", "sub": "random LibriSpeech\nspeaker, ~20 s", "lang": "en"},
        {"id": "spk", "col": 2, "row": -1, "label": "CAM++ embedding\n+ prompt tokens", "sub": "describes the\nprompt voice", "lang": "unknown"},
    ],
    "edges": [("in", "tok"), ("tok", "flow"), ("flow", "voc"), ("voc", "out"), ("tgt", "spk"), ("spk", "flow")],
}

STREAMVOICEANON = {
    "blocks": [
        IN,
        {"id": "tok", "col": 1, "row": 0, "label": "Content tokenizer", "sub": "distilled from\nan ASR model", "lang": "multi", "tag": "No Khmer training data [verify]"},
        {"id": "lm", "col": 2, "row": 0, "label": "Codec language\nmodel", "sub": "re-speaks the tokens,\ncontinuing the prompt", "lang": "multi"},
        {"id": "voc", "col": 3, "row": 0, "label": "Firefly-GAN\ncodec decoder", "sub": "44.1 kHz audio", "lang": "multi"},
        _out(4),
        {"id": "tgt", "col": 1, "row": -1, "label": "Prompt: 4 strangers", "sub": "random VCTK speakers,\n3 s each", "lang": "en"},
        {"id": "spk", "col": 2, "row": -1, "label": "Speaker embeddings\n+ noise", "sub": "blurred:\n0.9 x emb + 0.1 x noise", "lang": "unknown"},
    ],
    "edges": [("in", "tok"), ("tok", "lm"), ("lm", "voc"), ("voc", "out"), ("tgt", "spk"), ("spk", "lm")],
}

ASR_TTS = {
    "blocks": [
        IN,
        {"id": "asr", "col": 1, "row": 0, "label": "Qwen3-ASR-0.6B-\nKhmer", "sub": "writes down the\nwords", "lang": "km"},
        {"id": "text", "col": 2, "row": 0, "kind": "data", "label": "Khmer text", "sub": "only the words\nsurvive"},
        {"id": "tts", "col": 3, "row": 0, "label": "MMS-TTS-khm", "sub": "VITS, one synthetic\nvoice for everyone", "lang": "km"},
        _out(4),
    ],
    "edges": [("in", "asr"), ("asr", "text"), ("text", "tts"), ("tts", "out")],
}

ORIGINAL = {
    "blocks": [
        IN,
        {"id": "none", "col": 1, "row": 0, "kind": "data", "label": "No change", "sub": "the recording as it is"},
        {"id": "out", "col": 2, "row": 0, "kind": "io", "label": "Original speech"},
    ],
    "edges": [("in", "none"), ("none", "out")],
}

DIAGRAMS = {
    "knnvc": KNNVC, "salt": SALT, "private_knnvc": PRIVATE_KNNVC, "sslsas": SSLSAS, "mcadams": MCADAMS,
    "vpc_b5": VPC_B5, "seedvc_v2": SEEDVC_V2, "openvoice": OPENVOICE, "cosyvoice": COSYVOICE,
    "streamvoiceanon": STREAMVOICEANON,
    "asr_tts": ASR_TTS, "original": ORIGINAL,
}

KM_POOL_SUB = "17 Khmer DDD voices;\n1 random per recording"

# --------------------------------------------------------------------------------------------------
# Systems. Keys: short (task ID from TASKS.md / research docs), name, family (key of FAMILIES),
# compare (what it is compared against), diagram ({"base": key, "replace": {block_id: {fields}},
# "changed": [ids], "changed_note": text}), how (3-6 sentences), khmer (1-3 sentences), sources.
# Order of this dict = order on the page.
# --------------------------------------------------------------------------------------------------
SYSTEMS = {
    "original": {
        "short": "REF",
        "name": "Original audio (no anonymization)",
        "family": "reference",
        "compare": "Every system is read against this row.",
        "diagram": {"base": "original"},
        "how": "The Khmer test recordings, unchanged. They show how easily the attacker recognizes real voices and how "
               "well the Khmer speech recognizer understands real speech. Every other system should push EER up from "
               "here while keeping CER close to this row's value.",
        "khmer": "On real voices the attacker almost never makes a mistake (EER {eer_ignorant} %, semi-informed "
                 "{eer_semi} %), and the speech recognizer gets {cer} % of characters wrong. UTMOS {utmos} is the "
                 "naturalness score of real Khmer speech; other systems' UTMOS should be compared with it.",
        "sources": ["results/original/system.json", "research/08 (evaluation)"],
    },
    # ---------------------------------------------------------------- Track A
    "a_en_mcadams": {
        "short": "A1",
        "name": "McAdams coefficient (VoicePrivacy 2024 baseline B2)",
        "family": "dsp",
        "compare": "Baseline of B5 `b_km_mcadams_tuned`; the floor every system should beat (research/05 §2.1).",
        "diagram": {"base": "mcadams"},
        "how": "Pure signal processing: no neural network and no training. Every 20 ms the method estimates the "
               "vocal-tract filter (LPC analysis). The peaks of that filter, the formants, are a large part of what "
               "makes a voice yours. The method moves them by raising each pole angle φ to a power α between 0.5 and "
               "0.9, drawn again for every recording, then plays the original 'buzz' through the warped filter.",
        "khmer": "It has no language-dependent part, yet it loses more Khmer content than the neural systems (CER {cer} %). "
                 "The loss depends almost entirely on α: CER 61.6 % for α 0.5–0.6 but 14.2 % for α 0.8–0.9 "
                 "(research/05 §4.1). A trained (semi-informed) attacker brings EER down to {eer_semi} %.",
        "sources": ["systems/a_en_mcadams/README.md", "research/05 §2.1, §4.1"],
    },
    "a_en_knnvc": {
        "short": "A2",
        "name": "kNN-VC with an English target pool",
        "family": "frame",
        "compare": "Baseline of B1 `b_km_knnvc_kmpool` (same model, Khmer pool).",
        "diagram": {"base": "knnvc"},
        "how": "A large self-supervised speech model (WavLM-Large, layer 6) turns the recording into one vector every "
               "20 ms. For each vector, kNN-VC finds the 4 most similar vectors in about 8 minutes of a target "
               "speaker's speech and averages them. A HiFi-GAN vocoder (the part that turns vectors back into a sound "
               "wave) then plays the result: the same sounds, rebuilt from someone else's voice. The target is a random "
               "English LibriSpeech speaker, drawn again for every recording.",
        "khmer": "The best Track A system under the flagship rule, but CER rises from {original.cer} % to {cer} % "
                 "(research/05 R.6). Female crowd-sourced (iAny) speech loses the most content (research/05 §4.2).",
        "sources": ["systems/a_en_knnvc/README.md", "research/05 §2.2, §4.2, R.6"],
    },
    "a_zh_salt": {
        "short": "A13",
        "name": "SALT (kNN-VC with a random mix of 4 English voices)",
        "family": "frame",
        "compare": "Compared with A2 `a_en_knnvc` (one target instead of a mix).",
        "diagram": {"base": "salt"},
        "how": "Works like kNN-VC, but each 20 ms piece is rebuilt from 4 randomly chosen English speakers at once, "
               "mixed with random weights. The result is a made-up 'pseudo-speaker' that matches nobody. A new mix is "
               "drawn for every recording. The released setup uses the smaller WavLM-Base model and SALT's own vocoder.",
        "khmer": "Mixing 4 voices did not beat plain kNN-VC on Khmer: it is less private against the semi-informed "
                 "attacker (difference −5.6 [−9.4, −2.3] EER points vs. A2) and keeps no more content (research/05 "
                 "Table R2). This comparison is confounded by the smaller WavLM-Base. The SALT repo has no license file.",
        "sources": ["systems/a_zh_salt/README.md", "research/05 §4.5, Table R2"],
    },
    "a_en_private_knnvc": {
        "short": "A4",
        "name": "Private kNN-VC (English phone + duration models)",
        "family": "frame_dur",
        "compare": "Baseline of B3 `b_km_private_knnvc` (Khmer predictors) and its ablation `_enpred`.",
        "diagram": {"base": "private_knnvc"},
        "how": "kNN-VC keeps the speaker's rhythm, and rhythm alone can identify people. Private kNN-VC adds two "
               "steps. A phone predictor splits the speech into sounds, and a duration predictor gives each sound a "
               "new, mostly 'average' length. Then each frame is replaced by one of 16 typical versions of the same "
               "sound in the target's voice. Both predictors were trained on English.",
        "khmer": "Khmer content is destroyed: CER {cer} % (above 100 % means the recognizer outputs mostly wrong or "
                 "extra characters), and the output is shorter than the input (research/05 §4.3). The same wrapper "
                 "works on English (WER 6.3 %), so the English phone and duration models are the cause, which B3 confirms.",
        "sources": ["systems/a_en_private_knnvc/README.md", "research/05 §2.4, §4.3"],
    },
    "a_en_sslsas": {
        "short": "A3",
        "name": "SSL-SAS (NII, English LibriTTS pseudo-voices)",
        "family": "ssl",
        "compare": "Baseline of B4 `b_km_sslsas_kmpool` (Khmer pseudo-speaker pool).",
        "diagram": {"base": "sslsas"},
        "how": "Speech is split into three streams. HuBERT soft units keep what was said, the pitch curve (F0) is kept "
               "as it is, and a speaker vector describes who is speaking. The speaker vector is replaced by a "
               "'pseudo-speaker': the average of 100 English voices picked from the 200 that sound least like the "
               "speaker. A HiFi-GAN vocoder speaks the content with that voice. Each speaker always gets the same "
               "pseudo-voice.",
        "khmer": "Against the ignorant attacker it looks very private (EER {eer_ignorant} %), but an attacker who "
                 "anonymizes its own enrollment links the fixed pseudo-voice again: lazy {eer_lazy} %, semi-informed "
                 "{eer_semi} %. This matches published results for this system on European languages (research/05 §4.6). "
                 "It has the highest UTMOS of all systems.",
        "sources": ["systems/a_en_sslsas/README.md", "research/05 §2.3, §4.6"],
    },
    "a_zh_seedvc_v2anon": {
        "short": "A6",
        "name": "Seed-VC v2, anonymization-only mode ('average voice')",
        "family": "zeroshot",
        "compare": "Compared with A2 `a_en_knnvc` (research/05 Table R2).",
        "diagram": {"base": "seedvc_v2"},
        "how": "A zero-shot voice-conversion tool, built for voice cloning rather than privacy. Speech becomes compact "
               "content tokens. An autoregressive model regenerates the rhythm and accent, and a diffusion transformer "
               "paints new speech, which a BigVGAN vocoder turns into sound. In 'anonymization-only' mode the reference "
               "voice is ignored and everyone is converted towards one 'average voice'.",
        "khmer": "About as private as kNN-VC (lazy difference +1.7 [−1.5, 4.7]) but it loses far more content: CER "
                 "{cer} %, a difference of +41.9 points vs. A2 (research/05 §4.4). The pitch contour is almost gone "
                 "(ρF0 {rho_f0}), because the model regenerates the prosody. Semi-informed EER was not scored.",
        "sources": ["systems/a_zh_seedvc/README.md", "research/05 §2.6, §4.4"],
    },
    "a_en_openvoice": {
        "short": "A7",
        "name": "OpenVoice V2 tone-colour converter (random English voice)",
        "family": "zeroshot",
        "compare": "Track A only; shares A2's target rule (same random LibriSpeech voice per recording).",
        "diagram": {"base": "openvoice"},
        "how": "A small neural model measures the 'tone colour' (timbre) of the recording and of a randomly chosen "
               "English speaker. A flow model removes the source tone colour and adds the target's. Rhythm, pitch "
               "movement and the words come from the original recording. Its README says the input can be in any "
               "language.",
        "khmer": "Measured on Khmer: CER {cer} %, ρF0 {rho_f0} (the source intonation is kept), semi-informed EER "
                 "{eer_semi} %. Keeping the source prosody was expected to leak identity (research/05 §2.7). "
                 "[verify] No written analysis of the full run is in research/05 yet (its §R.3 still lists A7 as pending).",
        "sources": ["systems/a_en_openvoice/README.md", "research/05 §2.7"],
    },
    "a_en_vpc_b5": {
        "short": "A10",
        "name": "VoicePrivacy baseline B5 (English ASR bottleneck + 48 codes)",
        "family": "asrbn",
        "compare": "Track A only; reference numbers on English in research/05 §2.11.",
        "diagram": {"base": "vpc_b5"},
        "how": "An English speech recognizer's internal features keep what was said. They are squeezed into only 48 "
               "'sound codes', which removes most speaker detail. The original pitch curve is kept. A HiFi-GAN vocoder "
               "speaks the codes in the voice of one of its own English training speakers, chosen at random for every "
               "recording.",
        "khmer": "As the 3-clip smoke test suggested (research/05 §2.11), the English bottleneck destroys Khmer content: "
                 "CER {cer} %, while privacy is close to chance (semi-informed {eer_semi} %). "
                 "[verify] No written analysis of the full run is in research/05 yet (§R.3 still lists A10 as pending).",
        "sources": ["systems/a_en_vpc_b5/README.md", "research/05 §2.11"],
    },
    "a_zh_streamvoiceanon": {
        "short": "A12",
        "name": "StreamVoiceAnon (codec language model, random English voices)",
        "family": "codec",
        "compare": "Track A only (no Khmer counterpart).",
        "diagram": {"base": "streamvoiceanon"},
        "how": "A 2026 anonymizer from Singapore. The recording is turned into 'what was said' tokens; a language model "
               "then re-speaks those tokens while continuing a short prompt made of 4 random English strangers' voices, "
               "and the voice fingerprint is blurred with random noise. A codec decoder turns the result into sound.",
        "khmer": "Very private on Khmer, even against the attacker trained on its own output (semi-informed EER "
                 "{eer_semi} %), and the most natural-sounding system (UTMOS {utmos}, original {original.utmos}). But it "
                 "loses Khmer words: CER {cer} % vs {original.cer} % for the original, so it cannot be the flagship. Its "
                 "tokenizer and language model were not trained on Khmer [hypothesis for the loss]. Run on Modal GPUs "
                 "(CUDA only), scored on Kali (research/05 §4.7).",
        "sources": ["systems/a_zh_streamvoiceanon/README.md", "research/05 §4.7"],
    },
    "a_zh_cosyvoice": {
        "short": "A8",
        "name": "CosyVoice-300M voice conversion (random English voice)",
        "family": "zeroshot",
        "compare": "Track A only; shares A2's target rule.",
        "diagram": {"base": "cosyvoice"},
        "how": "CosyVoice is a text-to-speech system from Alibaba; its 300M model also has a voice-conversion mode. "
               "A speech tokenizer trained for speech recognition turns the recording into 'what was said' tokens. A "
               "flow-matching model then regenerates the speech in the voice of a 20-second prompt from a random "
               "English speaker, and a HiFT vocoder makes the sound wave.",
        "khmer": "Measured on Khmer: CER {cer} %, EER lazy {eer_lazy} %; it is slow on CPU (RTF {rtf}). Its tokenizer "
                 "was not trained on Khmer (research/05 R.3). Semi-informed EER was not scored. "
                 "[verify] No written analysis of the full run is in research/05 yet (§R.3 still lists A8 as pending).",
        "sources": ["systems/a_zh_cosyvoice/README.md", "research/05 §2.8"],
    },
    # ---------------------------------------------------------------- Track B
    "b_km_knnvc_kmpool": {
        "short": "B1",
        "name": "kNN-VC with a Khmer target pool (flagship until 2026-11-12)",
        "family": "frame",
        "compare": "Baseline A2 `a_en_knnvc` (pre-registered comparison C1).",
        "diagram": {"base": "knnvc", "replace": {"pool": {"sub": KM_POOL_SUB, "lang": "km"}},
                    "changed": ["pool"], "changed_note": "Changed vs. A2: the target pool is Khmer."},
        "how": "Exactly A2's kNN-VC, but the new voices are 17 Khmer speakers from the DDD corpus (about 8 minutes "
               "each) instead of 40 English ones. Every 20 ms of speech is rebuilt from the 4 most similar 20 ms pieces "
               "of a random Khmer stranger's voice. Everything else (WavLM, k = 4, vocoder, random target per "
               "recording) is unchanged.",
        "khmer": "Flagship from 2026-10-08 until B6 was evaluated: CER {cer} % at semi-informed EER above 30 %. B6 (B1 with a "
                 "Khmer fine-tuned vocoder) now has a slightly lower CER and is the flagship by the rule; the two are not "
                 "significantly different (research/06 §4.6). "
                 "Compared with A2, CER is −3.1 [−6.3, −0.1] points (not significant after correction) and semi-informed "
                 "EER +5.5 [+1.3, +9.1] (unadjusted). Whether pool size or language causes the gain is open.",
        "sources": ["systems/b_km_knnvc_kmpool/README.md", "research/06 §4.1, §6"],
    },
    "b_km_knnvc_kmpool_samegender": {
        "short": "B1-sg",
        "name": "kNN-VC, Khmer pool, same-gender target",
        "family": "frame",
        "compare": "B1 `b_km_knnvc_kmpool` (selection rule, S2) and the English control `b_en_knnvc_samegender` (C2).",
        "diagram": {"base": "knnvc",
                    "replace": {"pool": {"sub": "17 Khmer DDD voices;\nsame-gender target", "lang": "km"}},
                    "changed": ["pool"], "changed_note": "Changed vs. B1: the target is always the same gender."},
        "how": "B1 with one change: a woman's speech is always rebuilt from another Khmer woman's voice, and a man's "
               "from another man's. Part of a 2 × 2 design (pool language × selection rule) that separates the effect "
               "of the pool language from the effect of the selection rule.",
        "khmer": "First run, made with the old gender labels (SLR42 speakers counted as men): same content as B1, but "
                 "less private (lazy −12.79, semi-informed −12.09 EER points vs. B1; S2, research/06 §3). The re-run "
                 "with the corrected labels is listed as B1-sg v2.",
        "sources": ["systems/b_km_knnvc_kmpool/README.md", "research/06 §3, §4.1"],
    },
    "b_km_knnvc_kmpool_samegender_v2": {
        "short": "B1-sg v2",
        "name": "kNN-VC, Khmer pool, same-gender target (corrected gender labels)",
        "family": "frame",
        "compare": "B1 `b_km_knnvc_kmpool` (selection rule) and its own first run B1-sg.",
        "diagram": {"base": "knnvc",
                    "replace": {"pool": {"sub": "17 Khmer DDD voices;\nsame-gender target", "lang": "km"}},
                    "changed": ["pool"], "changed_note": "Changed vs. B1: the target is always the same gender."},
        "how": "B1-sg again, with the SLR42 speakers correctly labelled as women, so every woman really gets a "
               "woman's voice. Outputs made on Modal (2026-10-19), scored on the Mac (2026-11-12).",
        "khmer": "More private than the first run (semi-informed EER {eer_semi} % vs 31.40 %), so the wrong labels "
                 "explained part of its drop, but still less private than B1's random targets (43.49 %) at about the "
                 "same CER ({cer} %). Same-gender selection does not help with this pool (research/06 §4.1).",
        "sources": ["systems/b_common/mac_sg_v2.sh", "research/06 §4.1"],
    },
    "b_en_knnvc_samegender": {
        "short": "B1-ctrl",
        "name": "kNN-VC, English pool, same-gender target (control)",
        "family": "frame",
        "compare": "A2 `a_en_knnvc` (S1) and B1-sg (C2): it is the English half of the 2 × 2 design.",
        "diagram": {"base": "knnvc",
                    "replace": {"pool": {"sub": "40 LibriSpeech voices;\nsame-gender target"}},
                    "changed": ["pool"], "changed_note": "Changed vs. A2: the target is always the same gender."},
        "how": "A control experiment, not a candidate system: A2's kNN-VC with the English voices, but the target is "
               "always a same-gender voice. Comparing it with A2 and with B1-sg separates the effect of the selection "
               "rule from the effect of the pool language.",
        "khmer": "Same-gender selection costs privacy here too: lazy −10.63 and semi-informed −7.60 EER points vs. A2 "
                 "(S1, descriptive; research/06 §3). Provisional.",
        "sources": ["systems/b_km_knnvc_kmpool/README.md", "research/06 §3"],
    },
    "b_km_asr_tts": {
        "short": "B2",
        "name": "ASR → TTS cascade (Khmer ASR + Khmer TTS)",
        "family": "cascade",
        "compare": "B1 (pre-registered comparison C7) and `original`.",
        "diagram": {"base": "asr_tts"},
        "how": "A Khmer speech recognizer writes down the words, then a Khmer text-to-speech voice reads them aloud. "
               "Only the words survive: voice, pitch, rhythm and accent are all replaced, and every speaker comes out "
               "with the same synthetic voice. It is meant as the maximum-privacy reference (the idea of VoicePrivacy "
               "baseline B3, here with Khmer parts).",
        "khmer": "The CER here is circular (the evaluation uses the same recognizer that is inside the system), so read "
                 "the independent Whisper-Khmer CER instead: {cer_alt} % vs. {cer_alt_original} % on the originals "
                 "(iAny clips only). Against the pretrained attackers it is near chance, like B1, but no more private "
                 "and 6.8 CER points worse (C7, research/06 §4.2). No semi-informed EER: the Khmer TTS cannot read the "
                 "English attacker training text.",
        "sources": ["systems/b_km_asr_tts/README.md", "research/06 §4.2"],
    },
    "b_km_private_knnvc": {
        "short": "B3",
        "name": "Private kNN-VC with Khmer phone + duration predictors",
        "family": "frame_dur",
        "compare": "Baseline A4 `a_en_private_knnvc` (pre-registered comparison C3); ablation `_enpred`.",
        "diagram": {"base": "private_knnvc",
                    "replace": {
                        "phone": {"sub": "which sound is this?\n32 Khmer classes (kfa)", "lang": "km"},
                        "dur": {"sub": "new length per phone,\ntrained on DDD", "lang": "km"},
                        "pool": {"sub": "17 Khmer DDD voices,\nsame gender, random", "lang": "km"},
                    },
                    "changed": ["phone", "dur", "pool"],
                    "changed_note": "Changed vs. A4: Khmer phone and duration predictors, Khmer target voices."},
        "how": "A4's Private kNN-VC with its English parts replaced. The phone and duration predictors were retrained "
               "on about 5 hours of Khmer DDD speech, with phone labels from the Khmer forced aligner kfa. The target "
               "voices are B1's 17 Khmer speakers. The authors' architecture, WavLM, vocoder and settings are kept.",
        "khmer": "The only pre-registered 'better' result: CER falls by 64.5 points [−75.1, −54.3] vs. A4 at unchanged "
                 "privacy against all three attackers (research/06 §6). The ablation puts −50.6 of that on the "
                 "predictors and −13.9 on the targets. Provisional (gender labels).",
        "sources": ["systems/b_km_private_knnvc/README.md", "research/06 §4.3, §6"],
    },
    "b_km_private_knnvc_enpred": {
        "short": "B3-enpred",
        "name": "Private kNN-VC, English predictors + Khmer targets (ablation)",
        "family": "frame_dur",
        "compare": "A4 (targets only) and B3 (predictors only, S3).",
        "diagram": {"base": "private_knnvc",
                    "replace": {"pool": {"sub": "17 Khmer DDD voices,\nsame gender, random", "lang": "km"}},
                    "changed": ["pool"], "changed_note": "Changed vs. A4: only the target voices are Khmer."},
        "how": "An ablation (a test that changes one part at a time): the released English phone and duration "
               "predictors, but B3's 17 Khmer target voices. Comparing it with A4 and B3 shows how much of B3's gain "
               "comes from the Khmer targets and how much from the Khmer predictors.",
        "khmer": "Khmer targets alone help a little (CER −13.9 vs. A4); the Khmer predictors bring the big drop (−50.6 "
                 "from this row to B3; research/06 §3). Provisional.",
        "sources": ["systems/b_km_private_knnvc/README.md", "research/06 §3, §4.3"],
    },
    "b_km_sslsas_kmpool": {
        "short": "B4",
        "name": "SSL-SAS with a Khmer pseudo-speaker pool",
        "family": "ssl",
        "compare": "Baseline A3 `a_en_sslsas` (pre-registered comparison C4); control `b_en_sslsas` (S4).",
        "diagram": {"base": "sslsas",
                    "replace": {"pool": {"sub": "17 Khmer DDD voices;\n2–3 averaged", "lang": "km"}},
                    "changed": ["pool"], "changed_note": "Changed vs. A3: the pseudo-speakers are made from Khmer voices."},
        "how": "SSL-SAS as in A3, but the pseudo-speaker is averaged from the 17 Khmer DDD voices instead of 1,160 "
               "English ones. With so few voices, each pseudo-voice is an average of only 2–3 real voices. Content "
               "encoder, pitch and vocoder are unchanged.",
        "khmer": "A negative result: no evidence of better content, and less private than the released system (lazy "
                 "−5.37, semi-informed −3.49 EER points vs. A3; research/06 §6). Pseudo-voices made from 2–3 voices are "
                 "easy to link again; language and pool size cannot be separated here. Provisional.",
        "sources": ["systems/b_km_sslsas/README.md", "research/06 §4.4, §6"],
    },
    "b_km_sslsas_multilan_kmpool": {
        "short": "B4-ml",
        "name": "SSL-SAS, Khmer pool + multilingual vocoder",
        "family": "ssl",
        "compare": "B4 `b_km_sslsas_kmpool` (vocoder only, S5).",
        "diagram": {"base": "sslsas",
                    "replace": {"pool": {"sub": "17 Khmer DDD voices;\n2–3 averaged", "lang": "km"},
                                "voc": {"sub": "multilingual (MLS,\n8 European languages)", "lang": "multi"}},
                    "changed": ["voc"], "changed_note": "Changed vs. B4: the vocoder is NII's multilingual one."},
        "how": "B4 with a second change: the English HiFi-GAN vocoder is replaced by NII's released multilingual one, "
               "trained on Multilingual LibriSpeech (8 European languages, no Khmer). Everything else is B4.",
        "khmer": "The multilingual vocoder changes nothing measurable: CER +0.15 and semi-informed −0.67 EER points vs. "
                 "B4, both inside noise (S5; research/06 §6). Provisional.",
        "sources": ["systems/b_km_sslsas/README.md", "research/06 §4.4"],
    },
    "b_en_sslsas": {
        "short": "B4-ctrl",
        "name": "SSL-SAS, small English pool (control)",
        "family": "ssl",
        "compare": "A3 (pool size) and B4 (pool language at a similar size, S4).",
        "diagram": {"base": "sslsas",
                    "replace": {"pool": {"sub": "40 LibriSpeech voices;\n5 averaged"}},
                    "changed": ["pool"], "changed_note": "Changed vs. A3: a small English pool (40 voices)."},
        "how": "A control experiment: SSL-SAS with a small English pool of A2's 40 LibriSpeech voices and the same "
               "scaled selection rule as the Khmer pool. Comparing it with B4 isolates the pool language at a similar "
               "pool size; comparing it with A3 shows the effect of pool size.",
        "khmer": "The smaller pool makes SSL-SAS even easier to attack: lazy −8.08 EER points vs. A3 (research/06 §3). "
                 "At similar size, the Khmer pool is slightly more private than this English one (S4). Provisional.",
        "sources": ["systems/b_km_sslsas/README.md", "research/06 §3, §4.4"],
    },
    "b_km_mcadams_tuned": {
        "short": "B5",
        "name": "McAdams with the α range tuned on Khmer",
        "family": "dsp",
        "compare": "Baseline A1 `a_en_mcadams` (pre-registered comparison C5).",
        "diagram": {"base": "mcadams",
                    "replace": {"alpha": {"label": "Coefficient α", "sub": "range chosen on Khmer\ndev → U(0.5, 0.9)"}},
                    "changed": ["alpha"],
                    "changed_note": "Changed vs. A1: the α range is chosen on Khmer development speakers."},
        "how": "Same signal processing as A1, but the range α is drawn from was to be chosen on Khmer development "
               "speakers with a rule fixed in advance: the lowest CER among ranges whose privacy is not below A1's. "
               "16 settings were tested on dev, A1's own range among them.",
        "khmer": "No tested range kept A1's privacy, so the rule picked A1's own range U(0.5, 0.9) (research/06 §4.5). "
                 "The outputs are byte-identical to A1's, so every number equals A1's. Its semi-informed EER was not "
                 "scored separately (A1: {a_en_mcadams.eer_semi} %).",
        "sources": ["systems/b_km_mcadams_tuned/README.md", "research/06 §4.5"],
    },
    # ---------------------------------------------------------------- pending (section appears once metrics exist)
    "b_km_knnvc_vocft": {
        "short": "B6",
        "name": "kNN-VC with a Khmer fine-tuned vocoder (flagship)",
        "family": "frame",
        "compare": "Baseline B1 `b_km_knnvc_kmpool` (pre-registered comparison C6).",
        "diagram": {"base": "knnvc",
                    "replace": {"pool": {"sub": KM_POOL_SUB, "lang": "km"},
                                "voc": {"label": "HiFi-GAN vocoder", "sub": "fine-tuned on Khmer\n(DDD pool voices)",
                                        "lang": "km", "tag": "Khmer data (fine-tuned)"}},
                    "changed": ["voc"], "changed_note": "Changed vs. B1: the vocoder is fine-tuned on Khmer."},
        "how": "B1 with one change: kNN-VC's English-trained vocoder is fine-tuned on Khmer features of the same 17 "
               "DDD pool voices it plays at run time. Everything else (pool, k = 4, target per recording) is B1's, so "
               "the comparison with B1 isolates the vocoder.",
        "khmer": "The current flagship: the lowest CER ({cer} %) among systems with semi-informed EER ≥ 30 % (rule fixed "
                 "2026-10-08, applied by the team leader on 2026-11-12). Against B1 on the same 43 speakers: CER −0.91 "
                 "[−3.84, +1.85], lazy EER +1.31 [−0.65, +3.02]; neither is significant, so B6 and B1 are statistically tied. "
                 "Pitch is kept slightly less well (ρF0 0.569 vs 0.614). Fine-tuning used 4.8 h of the 17 pool voices.",
        "sources": ["systems/b_km_knnvc_vocft/README.md", "research/06 §4.6"],
    },
}

# --------------------------------------------------------------------------------------------------
# Not tested / still to do. An entry is hidden automatically once results/<id>/metrics.json exists.
# --------------------------------------------------------------------------------------------------
NOT_TESTED = [
    {"id": "b_km_knnvc_vocft", "short": "B6", "name": "kNN-VC with a Khmer fine-tuned vocoder",
     "status": "Trained, evaluation pending",
     "why": "Fine-tuned on a Colab T4 GPU (8,000 of 20,000 planned steps; the best validation step was 5,000, not "
            "step 0, so by the pre-registered rule it goes to evaluation). The evaluation run has not happened yet.",
     "source": "PROGRESS.md 2026-11-05 (evening); research/06 §4.6"},
    {"id": "a_zh_seedvc", "short": "A6 v1", "name": "Seed-VC v1 (Whisper-small content + reference voice)",
     "status": "Cut (lowest priority)",
     "why": "Lowest priority and first to cut (LEAD, 2026-10-07). Its sibling Seed-VC v2 already lost most Khmer "
            "content.",
     "source": "research/05 R.3, §4.4; research/09 §14.9"},
    {"id": "a_zh_mssl_sas", "short": "A5", "name": "Multilingual SSL-SAS (mHuBERT-147)",
     "status": "Not runnable as released",
     "why": "The repo ships training code only; no trained model exists to download, so it cannot be run 'as "
            "released'. Training it would take GPU-days.",
     "source": "research/05 §2.5, §4.8"},
    {"id": "a_vi_th", "short": "A9", "name": "Vietnamese / Thai systems",
     "status": "None released",
     "why": "No Vietnamese or Thai voice-conversion or anonymization system with public weights was found (the "
            "VLSP 2025 winner released no checkpoints).",
     "source": "research/05 §3; TASKS.md A9"},
]


# --------------------------------------------------------------------------------------------------
# Systems kept off this page on purpose. They have results but are not presented yet.
# --------------------------------------------------------------------------------------------------
HIDDEN = {
    "b_km_knnvc_vocft_v2": "B6 v2: vocoder fine-tuned partly on our own scraped YouTube data (49 of 66 speakers). "
                           "Not presented yet (team leader, 2026-11-16).",
}

# --------------------------------------------------------------------------------------------------
# What data each system was trained on. "ours" = what WE trained or chose (Track A: nothing, run as released).
# "parts" = (part, what that part was trained on / what data it uses). Sources: research/05 (Track A),
# research/06 (Track B), the diagrams above, systems/<id>/README.md. Not confirmed in our documents = [verify].
# --------------------------------------------------------------------------------------------------
_WAVLM_L = ("WavLM-Large (content features)", "English: Libri-Light, GigaSpeech, VoxPopuli EN (WavLM paper, arXiv 2110.13900)")
_KNNVC_VOC = ("HiFi-GAN vocoder", "English: LibriSpeech train-clean-100 (kNN-VC release)")
_LS40 = ("Target voices", "English: 40 LibriSpeech test-clean speakers")
_DDD17 = ("Target voices", "Khmer: 17 DDD speakers, about 8 min each")
_PKNN_PRED_EN = ("Phone + duration predictors", "English: LibriSpeech train-clean-100 (phones) and LJSpeech (durations), "
                 "the authors' release")
_PKNN_VOC = ("HiFi-GAN vocoder", "the authors' release [verify]")
_SSL_ENC = ("HuBERT-base soft units (content)", "English: LibriSpeech [verify exact set]")
_SSL_VOC = ("HiFi-GAN vocoder", "English: LibriTTS train-clean-100")
_SSL_ECAPA = ("ECAPA speaker vector", "NII's released model [verify]")
_SSL_POOL = ("Pseudo-speaker pool", "English: 1,160 LibriTTS voices")
_NO_TRAIN_A = "Nothing. Run as released, with the authors' weights."
_NO_TRAIN = "Nothing trained."

DATA = {
    "original": {"ours": "Not a system: the recordings as they are.", "parts": []},
    "a_en_mcadams": {"ours": _NO_TRAIN_A, "parts": [("Whole system", "No training data: a fixed signal-processing rule")]},
    "a_en_knnvc": {"ours": _NO_TRAIN_A, "parts": [_WAVLM_L, _KNNVC_VOC, _LS40]},
    "a_zh_salt": {"ours": _NO_TRAIN_A, "parts": [("WavLM-Base (content features)", "English: LibriSpeech 960 h (WavLM paper)"),
                                                ("HiFi-GAN vocoder", "SALT's release [verify]"),
                                                ("Target voices", "English: 20 LibriSpeech speakers, mixed")]},
    "a_en_private_knnvc": {"ours": _NO_TRAIN_A, "parts": [_WAVLM_L, _PKNN_PRED_EN, _PKNN_VOC,
                                                          ("Target voices", "English: 4 LibriTTS speakers")]},
    "a_en_sslsas": {"ours": _NO_TRAIN_A, "parts": [_SSL_ENC, _SSL_VOC, _SSL_ECAPA, _SSL_POOL]},
    "a_zh_seedvc_v2anon": {"ours": _NO_TRAIN_A, "parts": [
        ("HuBERT-large content encoder", "English: Libri-Light 60k h (hubert-large-ll60k)"),
        ("Autoregressive model, diffusion transformer, BigVGAN vocoder", "not stated in our documents [verify]")]},
    "a_en_openvoice": {"ours": _NO_TRAIN_A, "parts": [("Tone-colour converter", "not stated in our documents [verify]"),
                                                      ("Target voices", "English: random LibriSpeech speakers")]},
    "a_en_vpc_b5": {"ours": _NO_TRAIN_A, "parts": [("ASR bottleneck (wav2vec2 + TDNN-F)", "English: LibriSpeech"),
                                                   ("Vocoder + target voices", "English: 247 training speakers [verify exact set]")]},
    "a_zh_streamvoiceanon": {"ours": _NO_TRAIN_A, "parts": [
        ("Codec language model + tokenizer", "Emilia: multilingual, mostly Chinese + English [verify]; no Khmer"),
        ("Prompt voices", "English: 4 random VCTK speakers")]},
    "a_zh_cosyvoice": {"ours": _NO_TRAIN_A, "parts": [
        ("Speech tokenizer", "Chinese, English, Japanese, Cantonese, Korean; no Khmer"),
        ("Flow decoder + vocoder", "multilingual [verify]"),
        ("Prompt voices", "English: random LibriSpeech speakers")]},
    # ---- Track B
    "b_km_knnvc_kmpool": {"ours": "Nothing trained. We chose the target voices: 17 Khmer DDD speakers.",
                          "parts": [_WAVLM_L, _KNNVC_VOC, _DDD17]},
    "b_km_knnvc_kmpool_samegender": {"ours": "Nothing trained. Same 17 DDD voices, picked by gender (gender labels as in eval_v1).",
                                     "parts": [_WAVLM_L, _KNNVC_VOC, _DDD17]},
    "b_km_knnvc_kmpool_samegender_v2": {"ours": "Nothing trained. Same 17 DDD voices, picked by the corrected gender labels (eval_v2).",
                                        "parts": [_WAVLM_L, _KNNVC_VOC, _DDD17]},
    "b_en_knnvc_samegender": {"ours": "Nothing trained. English control: same-gender pick from A2's English voices.",
                              "parts": [_WAVLM_L, _KNNVC_VOC, _LS40]},
    "b_km_asr_tts": {"ours": "Nothing trained. We chose two released Khmer models.",
                     "parts": [("Qwen3-ASR-0.6B-Khmer (speech → text)", "Khmer: trained on DDD by its authors"),
                               ("MMS-TTS-khm (text → speech)", "Khmer: Meta's MMS project data [verify]")]},
    "b_km_private_knnvc": {"ours": "We trained the phone + duration predictors: Khmer DDD, 17 speakers, 1,811 clips, "
                                   "4.89 h, phone labels from the Khmer forced aligner kfa.",
                           "parts": [_WAVLM_L, ("Phone + duration predictors", "Khmer: DDD 4.89 h (trained by us)"),
                                     _PKNN_VOC, _DDD17]},
    "b_km_private_knnvc_enpred": {"ours": "Nothing trained. Ablation: the released English predictors with B3's Khmer voices.",
                                  "parts": [_WAVLM_L, _PKNN_PRED_EN, _PKNN_VOC, _DDD17]},
    "b_km_sslsas_kmpool": {"ours": "Nothing trained. We chose the pseudo-speaker pool: 17 Khmer DDD voices.",
                           "parts": [_SSL_ENC, _SSL_VOC, _SSL_ECAPA, ("Pseudo-speaker pool", "Khmer: 17 DDD voices")]},
    "b_km_sslsas_multilan_kmpool": {"ours": "Nothing trained. B4 plus NII's released multilingual vocoder.",
                                    "parts": [_SSL_ENC, ("HiFi-GAN vocoder", "Multilingual LibriSpeech: 8 European languages, no Khmer"),
                                              _SSL_ECAPA, ("Pseudo-speaker pool", "Khmer: 17 DDD voices")]},
    "b_en_sslsas": {"ours": "Nothing trained. English control: a small pool of A2's 40 English voices.",
                    "parts": [_SSL_ENC, _SSL_VOC, _SSL_ECAPA, ("Pseudo-speaker pool", "English: 40 LibriSpeech voices")]},
    "b_km_mcadams_tuned": {"ours": "Nothing trained. We chose the α range on 21 Khmer dev speakers (16 iAny + 5 SLR42, eval_v1 dev).",
                           "parts": [("Whole system", "No training data: a fixed signal-processing rule")]},
    "b_km_knnvc_vocft": {"ours": "We fine-tuned the vocoder: Khmer DDD, the 17 pool voices, 1,792 train + 95 validation "
                                 "clips (4.77 h + 0.26 h), starting from the English release.",
                         "parts": [_WAVLM_L, ("HiFi-GAN vocoder", "English release, then fine-tuned by us on Khmer DDD 4.8 h"),
                                   _DDD17]},
}

# --------------------------------------------------------------------------------------------------
# The five types of Khmer change in Track B (team leader, 2026-11-16). Every Track B system belongs to one type;
# controls and ablations are listed with the type they help explain. Order = page order.
# --------------------------------------------------------------------------------------------------
TRACK_B_TYPES = [
    {"id": "swap-voices", "title": "Swap English voices for Khmer voices",
     "what": "Keep the model exactly as it is. Only the voices it borrows from (the target or pseudo-speaker pool) "
             "are Khmer speakers instead of English ones.",
     "training": "No training. We only choose different data.",
     "systems": ["b_km_knnvc_kmpool", "b_km_sslsas_kmpool", "b_km_sslsas_multilan_kmpool"],
     "controls": ["b_en_sslsas"]},
    {"id": "gender", "title": "Pick target voices by gender",
     "what": "A woman's speech gets a woman's target voice and a man's gets a man's, instead of a random voice.",
     "training": "No training. A selection rule.",
     "systems": ["b_km_knnvc_kmpool_samegender", "b_km_knnvc_kmpool_samegender_v2"],
     "controls": ["b_en_knnvc_samegender"]},
    {"id": "finetune", "title": "Fine-tune a part on Khmer",
     "what": "Keep a released part but train it a little more on Khmer speech, starting from its English weights.",
     "training": "Yes, a little: we fine-tuned on about 5 h of Khmer.",
     "systems": ["b_km_knnvc_vocft"], "controls": []},
    {"id": "replace", "title": "Replace a part with a Khmer-trained one",
     "what": "Take out a part that only knows English and put in one trained on Khmer, by us or by others.",
     "training": "B3: we trained new predictors (about 5 h of Khmer). B2: Khmer models others trained.",
     "systems": ["b_km_private_knnvc", "b_km_asr_tts"], "controls": ["b_km_private_knnvc_enpred"]},
    {"id": "tune", "title": "Tune the settings on Khmer data",
     "what": "No part changes. A setting (a number) is chosen by trying values on Khmer development speakers.",
     "training": "No training. We only pick a setting, on dev speakers, never on test.",
     "systems": ["b_km_mcadams_tuned"], "controls": []},
]
