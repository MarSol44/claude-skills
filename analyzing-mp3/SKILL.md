---
name: analyzing-mp3
description: Play, analyze, transcribe, identify sounds, and classify English accents in MP3 (and other ffmpeg-readable) audio files — real signal analysis, real speech-to-text, real sound classification (521 AudioSet categories), and real accent classification (16 English-speaking regions), not placeholder output. Use when the user wants to listen to audio, inspect its format/codec, measure loudness/clipping/silence, know what was actually said in a voice clip, know what a sound actually is (animal, vehicle, alarm, music, environment, ...), identify an English speaker's regional accent, or get tempo/brightness/dynamics descriptors for music.
---

# Analyzing / understanding MP3 audio files

A CLI at `mp3_tool.py` (in this skill's folder) wraps `ffmpeg`/`ffprobe`, `numpy`,
`faster-whisper`, and Google's YAMNet (via `tensorflow`/`tensorflow-hub`) to
actually decode, play, measure, transcribe, and classify audio — every number,
every transcribed word, and every sound label comes from really processing the
file, never a canned/placeholder response.

Requires on this machine (already installed): `ffmpeg`/`ffprobe` on PATH,
`numpy`, `faster-whisper` (Whisper "small" model cached), `tensorflow` +
`tensorflow-hub` (YAMNet downloads/caches from tfhub.dev on first `classify` run),
`torch`/`torchaudio`/`speechbrain`/`transformers` (accent model caches from
Hugging Face on first `accent` run).

Invoke with the project's `python`:

```
python "<skill_dir>/mp3_tool.py" <command> <path> [options]
```

## Commands

- `info <path>` — format, codec, duration, bitrate, sample rate, channels (via ffprobe). Quick sanity check.
- `analyze <path> [--chunk-sec N] [--silence-threshold N] [--no-timeline] [--no-waveform] [--waveform-width N]` —
  decodes the full file to PCM and reports: peak/RMS amplitude and dBFS, std dev,
  % clipped samples, % silent samples, zero-crossing rate, a per-chunk loudness
  timeline, an ASCII waveform, and a `notes` list flagging likely problems
  (clipping, quiet mix, mostly-silent file).
- `transcribe <path> [--model tiny|base|small|medium|large-v3] [--language CODE] [--no-vad]` —
  **real speech-to-text** via local faster-whisper (default model: `small`,
  auto-detects language). Use when the user wants to know what was *said*:
  voice memos, calls, lectures, narration, sung lyrics. Empty `segments` (not
  an invented transcript) when there's no speech.
- `classify <path> [--top N] [--no-timeline]` — **real sound identification**
  via Google's YAMNet (521 AudioSet classes: speech, animals, vehicles,
  tools, alarms, music genres/instruments, nature, home sounds, etc). Returns
  `top_labels` (overall) and an `event_timeline` of merged runs (e.g. "Music"
  0.0–5.1s, "Silence" 5.1–5.6s) so you can say *when* something happened, not
  just that it did. Use for "what is this sound", "what's making that noise",
  "is there a dog barking in this clip". Scores are confidences in [0,1], not
  certainties — treat anything under ~0.3 as "maybe", and say so.
- `describe <path>` — heuristic DSP descriptors for music/non-speech audio:
  tempo (BPM, autocorrelation-based, `null` if there's no clear rhythmic
  pulse), spectral centroid/rolloff (brightness), crest factor (dynamic
  range). Explicitly **not** a classifier (that's `classify`) — pure signal
  math, labelled as such in the `method` field. Good alongside `classify` for
  music: `classify` says *what genre/instrument it sounds like*, `describe`
  gives the *measurements* behind a tempo/brightness claim.
- `accent <path> [--top N]` — **real English accent classification** (16
  English-speaking regions: us, england, australia, india, canada, bermuda,
  scotland, african, ireland, newzealand, wales, malaysia, philippines,
  singapore, hongkong, southatlantic) via a SpeechBrain wav2vec2-XLSR model
  fine-tuned on CommonAccent. Verified against synthesized US English speech
  (correctly returned `us`, score 1.0). **English speech only** — do not run
  on non-English audio, the label will be meaningless. There is currently no
  working Spanish (or other-language) accent model wired up here: the public
  Spanish CommonAccent repo (`Jzuluaga/accent-id-commonaccent_xlsr-es-spanish`)
  ships a `hyperparams.yaml` that doesn't match its own `model.ckpt` (missing
  a 2-layer hidden block the checkpoint was trained with, confirmed against
  the authors' training recipe on GitHub) — loading it "succeeds" but the
  final classification layer silently gets random, untrained weights, so any
  prediction from it would be meaningless. Don't attempt to load that model
  or present its output as a real classification; say accent ID is
  English-only for now if asked about Spanish.
- `play <path> [--start SEC] [--duration SEC]` — actually plays the audio
  through the system's default output device via `ffplay` (no video window).
  Real playback for the human to listen to, not understanding by Claude.

## What this does and doesn't give Claude

- `transcribe` gives Claude the actual words spoken — real understanding of
  speech content, via a real transcript (not audio perception).
- `classify` gives Claude a real, trained model's judgment of what a sound
  is, with a confidence score and timing — the closest thing here to Claude
  "hearing" a sound's identity. It can still be wrong or vague (e.g. confusing
  a synthesizer alarm with "Music"); report the label *and* its score, and
  say "sounds like" for anything below ~0.3-0.4 confidence rather than
  asserting it as fact.
- `describe` gives Claude real acoustic measurements, not semantic
  understanding (tempo/brightness numbers, not "this is reggae").
- `accent` gives Claude a real trained classifier's judgment of an English
  speaker's regional accent, with a confidence score. Same caveat as
  `classify`: report label + score, hedge low-confidence results, and never
  use it on non-English speech or claim Spanish/other-language accent support.
- `play` is for the *user's* ears, not Claude's — it returns no information.
- Claude never directly perceives raw audio here; everything is mediated by
  real measurement, a real trained classifier, or a real transcript. Don't
  claim otherwise to the user.

## Usage notes

- `play` blocks for its duration; `transcribe`, `classify`, and `accent` take
  time to load their model (whisper / TensorFlow+YAMNet / torch+speechbrain)
  plus inference -- `accent` in particular is ~20s even warm (cached), ~80s
  cold on first run. Use the Bash tool's `run_in_background` for long playback
  or when stacking several of these in one request.
- Tell the user before starting playback so audio doesn't start unexpectedly.
- Routing: "what's wrong with this audio" → `analyze`. "What did they say" →
  `transcribe`. "What is this sound / is that a dog barking" → `classify`.
  "What accent is this" (English only) → `accent`. "What does this music
  sound like (tempo/brightness)" → `describe`.
- All commands decode real sample data every run; an empty or corrupt file
  fails loudly (ffmpeg/ffprobe error, non-zero exit) rather than returning
  placeholder output.
- Works on any format ffmpeg can decode (wav, m4a, flac, ogg, ...), not just mp3.
- Not built in: identifying a *specific* song/artist/track (would need audio
  fingerprinting against a database, e.g. AcoustID — needs the user's own
  free API key from acoustid.org). `classify` identifies sound *categories*
  (e.g. "Music", "Guitar", "Dog"), not song titles.
