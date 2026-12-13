---
name: analyzing-mp3
description: Play, analyze, transcribe, and describe MP3 (and other ffmpeg-readable) audio files — real signal analysis and real speech-to-text, not placeholder output. Use when the user wants to listen to audio, inspect its format/codec, measure loudness/clipping/silence, know what was actually said in a voice clip, or get tempo/brightness/dynamics descriptors for music. Covers both speech and non-speech content.
---

# Analyzing / understanding MP3 audio files

A CLI at `mp3_tool.py` (in this skill's folder) wraps `ffmpeg`/`ffprobe`, `numpy`,
and `faster-whisper` to actually decode, play, measure, and transcribe audio —
every number and every transcribed word comes from really processing the file,
never a canned/placeholder response.

Requires on this machine (already installed): `ffmpeg`/`ffprobe` on PATH,
`numpy`, `faster-whisper` (local Whisper "small" model already cached).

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
  auto-detects language). Use this whenever the user wants to know what was
  *said* in a clip: voice memos, calls, lectures, narration, sung lyrics. If
  there's no speech, `segments` comes back empty and it tells you to use
  `describe` instead — it never invents a transcript.
- `describe <path>` — heuristic DSP descriptors for music/non-speech audio:
  tempo (BPM, autocorrelation-based, `null` if there's no clear rhythmic
  pulse), spectral centroid/rolloff (brightness), crest factor (dynamic
  range), with a `notes` list of plain-language hints. Explicitly **not** a
  trained genre/mood/instrument classifier — it's signal math, labelled as
  such in the `method` field. Don't claim it identifies a song, genre, or
  emotion as fact; phrase findings as "sounds like X based on Y measurement."
- `play <path> [--start SEC] [--duration SEC]` — actually plays the audio
  through the system's default output device via `ffplay` (no video window).
  Real playback for the human to listen to, not understanding by Claude.

## What this does and doesn't give Claude

- `transcribe` gives Claude the actual words spoken — genuine understanding of
  speech content, because it reads a real transcript, not audio perception.
- `describe` gives Claude real acoustic measurements about music/sound, not
  semantic understanding (it can't name a song or genre, only describe tempo/
  brightness/dynamics).
- `play` is for the *user's* ears, not Claude's — it doesn't give Claude any
  information back.
- There is no step where Claude directly perceives audio; everything is
  mediated by real measurement or real transcription. Don't claim otherwise to
  the user.

## Usage notes

- `play` and `transcribe` can take a while (playback blocks for its duration;
  whisper model load + inference takes a few seconds on CPU). Use the Bash
  tool's `run_in_background` for long playback.
- Tell the user before starting playback so audio doesn't start unexpectedly.
- For "what's wrong with this audio" → `analyze`. For "what did they say" →
  `transcribe`. For "what does this sound like" (music) → `describe`.
- All commands decode real sample data every run; an empty or corrupt file
  fails loudly (ffmpeg/ffprobe error, non-zero exit) rather than returning
  placeholder output.
- Works on any format ffmpeg can decode (wav, m4a, flac, ogg, ...), not just mp3.
- Not built in: identifying a specific song/artist (would need audio
  fingerprinting against a database, e.g. AcoustID — needs the user's own free
  API key from acoustid.org) and true ML-based genre/mood/instrument
  classification (would need a trained model or a cloud audio-understanding
  API). Say so if asked, rather than guessing from `describe`'s heuristics as
  if it were classification.
