---
name: analyzing-mp3
description: Play back and do real PCM-level analysis of MP3 (and other ffmpeg-readable) audio files — not transcription. Use when the user wants to listen to an audio file, inspect its format/codec, measure loudness/clipping/silence, see a waveform, or diagnose audio quality issues. Do not use for speech-to-text transcription.
---

# Analyzing MP3 / audio files

A CLI at `mp3_tool.py` (in this skill's folder) wraps `ffmpeg`/`ffprobe` and `numpy`
to actually decode and play audio, not just read tags or transcribe speech.
Requires `ffmpeg` and `ffprobe` on PATH (already present on this machine) and
`numpy` (already installed).

Invoke with the project's `python`:

```
python "<skill_dir>/mp3_tool.py" <command> <path> [options]
```

## Commands

- `info <path>` — format, codec, duration, bitrate, sample rate, channels (via ffprobe). Use this first for a quick sanity check.
- `analyze <path> [--chunk-sec N] [--silence-threshold N] [--no-timeline] [--no-waveform] [--waveform-width N]` —
  decodes the full file to PCM and reports: peak/RMS amplitude and dBFS, std dev,
  % clipped samples, % silent samples, zero-crossing rate, a per-chunk loudness
  timeline (default 1s buckets — good for spotting dropouts, dead air, sudden
  loud sections), an ASCII waveform render, and a `notes` list flagging likely
  problems (clipping, overly quiet mix, mostly-silent file, near-DC/tone content).
- `play <path> [--start SEC] [--duration SEC]` — actually plays the audio through
  the system's default output device via `ffplay` (no video window). This is a
  real playback, not a simulation — use it when the user wants to *hear*
  something, e.g. "play this clip", "listen to the chorus", "does this sound
  distorted to you".

## Usage notes

- `play` blocks for the full duration requested. For anything longer than a
  few seconds, prefer the Bash tool's `run_in_background` so the turn doesn't
  stall, or bound it with `--duration`.
- Tell the user before starting playback so audio doesn't start unexpectedly.
- For "analyze this audio" / "why does this sound off" requests, run `analyze`
  first and read the `notes` field — it's the fastest path to a diagnosis
  (clipping → reduce gain/add limiting; mostly silent → check the pipeline that
  generated it; low RMS dBFS → normalize/boost).
- This tool decodes real sample data every time; it never fabricates results,
  so an empty or corrupt file will fail loudly (0 samples / ffmpeg error)
  rather than returning placeholder output.
- Works on any format ffmpeg can decode (wav, m4a, flac, ogg, ...), not just mp3.
