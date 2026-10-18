## What is this?

Your voice identifies you, much like your face or fingerprint. **Speaker anonymization** changes a recording so that
listeners and speaker-recognition software can no longer tell *who* is speaking, while keeping *what* is said
understandable. This makes it possible to share or study speech data without exposing the people in it.

Almost all anonymization research has been done on English, plus some Mandarin and Japanese. This project asks how well
these methods work for **Khmer**, and how they can be adapted to it. To our knowledge (literature search, October 2026),
no speaker-anonymization study or tool for Khmer had been published before this project.

This site lets you:
1. **Listen**: hear the same Khmer sentence through every system and judge it yourself.
2. **Leaderboard**: compare all systems with the same measurements on the same Khmer test set.
3. **Systems**: read how each system works, where it comes from, and what was changed for Khmer.
4. **Try it**: anonymize your own voice with the systems that are light enough to run here.

## Project

Master's capstone project, October 2026. Advisor: **Mr. HIM Soklong** (CADT / IDRI).
<!-- AUTHOR: add the student's name / contact here once they agree to be named publicly. -->

Systems come in two tracks. **Track A** runs existing systems from English and Chinese research exactly as released.
**Track B** builds on those systems with a Khmer-specific change, such as a Khmer target-voice pool or Khmer phone durations.
Every system is evaluated by the same code on the same speakers, so the numbers can be compared.

## How systems are evaluated

The protocol follows the [VoicePrivacy Challenge](https://www.voiceprivacychallenge.org/), adapted for Khmer:
- **Privacy**: equal error rate (EER) of an ECAPA-TDNN speaker-verification attacker, at increasing attacker knowledge levels.
- **Content**: character error rate (CER) of a Khmer speech recognizer. Khmer is written without spaces between words, so
  characters are counted rather than words. The recognizer's model card lists only the DDD Khmer speech dataset as
  training data, and DDD is never used for CER here.
- **Naturalness**: UTMOS (predicted quality score). **Intonation**: correlation of pitch contours (ρF0).

## Important limits

- **This is a research demo, not a production privacy tool.** No method shown here guarantees anonymity, and stronger
  attackers than the ones tested here may exist.
- Results come from a limited set of speakers (see the *Speakers* column in the leaderboard) and read speech.
- The similarity score shown under each clip is one model's opinion on one clip. It is an illustration, not a privacy guarantee.
