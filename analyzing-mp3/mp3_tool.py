#!/usr/bin/env python3
"""CLI for inspecting, analyzing, and playing back MP3 (and other ffmpeg-readable) audio files."""

import argparse
import json
import math
import shutil
import subprocess
import sys


def require_ffmpeg():
    missing = [exe for exe in ("ffmpeg", "ffprobe") if shutil.which(exe) is None]
    if missing:
        sys.exit(f"Missing required tool(s): {', '.join(missing)}. Install ffmpeg and ensure it's on PATH.")


def probe(path):
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        sys.exit(f"ffprobe failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout)
    streams = [s for s in data.get("streams", []) if s.get("codec_type") == "audio"]
    if not streams:
        sys.exit("No audio stream found in file.")
    return data["format"], streams[0]


def cmd_info(args):
    require_ffmpeg()
    fmt, stream = probe(args.path)
    info = {
        "path": args.path,
        "format": fmt.get("format_long_name"),
        "duration_sec": round(float(fmt.get("duration", 0)), 3),
        "bitrate_kbps": round(int(fmt.get("bit_rate", 0)) / 1000, 1) if fmt.get("bit_rate") else None,
        "codec": stream.get("codec_long_name"),
        "sample_rate": int(stream.get("sample_rate", 0)),
        "channels": stream.get("channels"),
        "channel_layout": stream.get("channel_layout"),
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


def decode_pcm(path, sample_rate, channels):
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "s16le",
         "-ar", str(sample_rate), "-ac", str(channels), "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        sys.exit(f"ffmpeg decode failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def decode_mono_float(path, sample_rate):
    """Decode to mono float32 in [-1, 1] at the given sample rate, for feeding ML models directly
    (bypasses any library's own av/ffmpeg-binding decoder, which may be version-mismatched)."""
    import numpy as np
    raw = decode_pcm(path, sample_rate, 1)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return pcm


def dbfs(value, full_scale=32768.0):
    """dBFS for a given linear amplitude, or None for silence (avoids -inf, which json.dumps
    would render as the non-standard token `-Infinity`)."""
    if value <= 0:
        return None
    return round(20 * math.log10(value / full_scale), 1)


def ascii_waveform(mono, width=80, height=11):
    import numpy as np
    n = len(mono)
    if n == 0:
        return "(no samples)"
    bucket = max(1, n // width)
    peaks = [
        float(np.max(np.abs(mono[i:i + bucket]))) if i < n else 0.0
        for i in range(0, n, bucket)
    ][:width]
    max_peak = max(peaks) or 1.0
    rows = []
    mid = height // 2
    for row in range(height):
        line = []
        for p in peaks:
            level = p / max_peak
            bars = round(level * mid)
            if abs(row - mid) <= bars:
                line.append("#")
            else:
                line.append(" ")
        rows.append("".join(line))
    return "\n".join(rows)


def cmd_analyze(args):
    require_ffmpeg()
    import numpy as np

    fmt, stream = probe(args.path)
    sample_rate = int(stream.get("sample_rate", 44100))
    channels = int(stream.get("channels", 1))
    duration = float(fmt.get("duration", 0))

    raw = decode_pcm(args.path, sample_rate, channels)
    samples = np.frombuffer(raw, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels)
        mono = samples.mean(axis=1)
    else:
        mono = samples.astype(np.float64)

    n = len(mono)
    if n == 0:
        sys.exit("Decoded 0 samples; file may be empty or corrupt.")

    abs_mono = np.abs(mono)
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    peak = float(abs_mono.max())
    clip_threshold = 32760
    clipped_pct = float(np.mean(abs_mono >= clip_threshold) * 100)
    silence_threshold = args.silence_threshold
    silent_pct = float(np.mean(abs_mono < silence_threshold) * 100)
    zero_crossings = int(np.sum(np.diff(np.sign(mono)) != 0))
    zcr_per_1000 = zero_crossings / n * 1000

    chunk_len = int(sample_rate * args.chunk_sec)
    timeline = []
    for start in range(0, n, chunk_len):
        chunk = mono[start:start + chunk_len]
        if len(chunk) == 0:
            continue
        c_rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
        timeline.append({
            "t_sec": round(start / sample_rate, 2),
            "rms_dbfs": dbfs(c_rms),
            "peak_dbfs": dbfs(float(np.abs(chunk).max())),
        })

    result = {
        "path": args.path,
        "duration_sec": round(duration, 3),
        "sample_rate": sample_rate,
        "channels": channels,
        "samples_analyzed": n,
        "peak_amplitude": peak,
        "peak_dbfs": dbfs(peak),
        "rms_amplitude": round(rms, 1),
        "rms_dbfs": dbfs(rms),
        "std_dev": round(float(np.std(mono)), 1),
        "clipped_pct": round(clipped_pct, 3),
        "silent_pct": round(silent_pct, 2),
        "zero_crossing_rate_per_1000": round(zcr_per_1000, 1),
        "notes": [],
    }

    if clipped_pct > 0.01:
        result["notes"].append(f"Possible clipping: {clipped_pct:.2f}% of samples near full scale.")
    if silent_pct > 50:
        result["notes"].append(f"Mostly silent: {silent_pct:.1f}% of samples below threshold.")
    if rms > 0 and dbfs(rms) < -40:
        result["notes"].append("Overall level is quiet (RMS below -40 dBFS); check gain/normalization.")
    if zcr_per_1000 < 5:
        result["notes"].append("Very low zero-crossing rate; audio may be near-DC, a tone, or silence.")

    if not args.no_timeline:
        result["loudness_timeline"] = timeline

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if not args.no_waveform:
        print("\nWaveform (peak amplitude per time bucket):")
        print(ascii_waveform(mono, width=args.waveform_width))


def cmd_transcribe(args):
    require_ffmpeg()
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        sys.exit("faster-whisper is not installed. Run: python -m pip install faster-whisper")

    WHISPER_SR = 16000
    audio = decode_mono_float(args.path, WHISPER_SR)
    if len(audio) == 0:
        sys.exit("Decoded 0 samples; file may be empty or corrupt.")

    model = WhisperModel(args.model, device="cpu", compute_type="int8")
    segments, info = model.transcribe(
        audio,
        language=args.language,
        vad_filter=not args.no_vad,
    )
    segments = list(segments)

    result = {
        "path": args.path,
        "model": args.model,
        "detected_language": info.language,
        "language_probability": round(info.language_probability, 3),
        "duration_sec": round(len(audio) / WHISPER_SR, 2),
        "segments": [
            {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
            for s in segments
        ],
    }
    result["text"] = " ".join(s["text"] for s in result["segments"]).strip()

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if not result["segments"]:
        print("\n(No speech detected. If this is music or a sound effect, use the `describe` command instead.)", file=sys.stderr)


def cmd_describe(args):
    require_ffmpeg()
    import numpy as np

    fmt, stream = probe(args.path)
    sample_rate = int(stream.get("sample_rate", 44100))
    duration = float(fmt.get("duration", 0))

    raw = decode_pcm(args.path, sample_rate, 1)
    mono = np.frombuffer(raw, dtype=np.int16).astype(np.float64)
    n = len(mono)
    if n == 0:
        sys.exit("Decoded 0 samples; file may be empty or corrupt.")

    # --- Tempo (BPM) via autocorrelation of an onset-strength envelope ---
    # Short-time energy envelope, then half-wave-rectified first difference as onset strength.
    hop = max(1, sample_rate // 100)  # ~10ms frames
    n_frames = n // hop
    frames = mono[:n_frames * hop].reshape(n_frames, hop)
    envelope = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    onset = np.diff(envelope)
    onset[onset < 0] = 0

    frame_rate = sample_rate / hop  # frames per second
    min_bpm, max_bpm = 40, 220
    min_lag = int(frame_rate * 60 / max_bpm)
    max_lag = int(frame_rate * 60 / min_bpm)
    tempo_bpm = None
    tempo_confidence = None
    if len(onset) > max_lag and onset.std() > 0:
        onset_centered = onset - onset.mean()
        autocorr = np.correlate(onset_centered, onset_centered, mode="full")[len(onset_centered) - 1:]
        search = autocorr[min_lag:max_lag + 1]
        if len(search) and search.max() > 0:
            best_lag = min_lag + int(np.argmax(search))
            confidence = float(search.max() / (autocorr[0] + 1e-9))
            tempo_confidence = round(confidence, 3)
            if confidence >= 0.25:  # below this, it's noise (e.g. speech cadence), not a real beat
                tempo_bpm = round(60.0 * frame_rate / best_lag, 1)

    # --- Spectral brightness: centroid & rolloff on the averaged magnitude spectrum ---
    win_len = min(n, 1 << 15)
    step = max(1, win_len // 2)
    window = np.hanning(win_len)
    mags = []
    for start in range(0, max(1, n - win_len + 1), step):
        seg = mono[start:start + win_len]
        if len(seg) < win_len:
            break
        spec = np.abs(np.fft.rfft(seg * window))
        mags.append(spec)
    freqs = np.fft.rfftfreq(win_len, d=1.0 / sample_rate)
    centroid_hz = rolloff85_hz = None
    if mags:
        avg_mag = np.mean(mags, axis=0)
        total = avg_mag.sum()
        if total > 0:
            centroid_hz = round(float(np.sum(freqs * avg_mag) / total), 1)
            cum = np.cumsum(avg_mag) / total
            idx = int(np.searchsorted(cum, 0.85))
            rolloff85_hz = round(float(freqs[min(idx, len(freqs) - 1)]), 1)

    abs_mono = np.abs(mono)
    peak = float(abs_mono.max())
    rms = float(np.sqrt(np.mean(mono ** 2)))
    crest_factor_db = round(dbfs(peak) - dbfs(rms), 1) if peak > 0 and rms > 0 else None

    notes = []
    if tempo_bpm:
        notes.append(f"Estimated tempo ~{tempo_bpm} BPM (autocorrelation-based; confidence {tempo_confidence}).")
    else:
        notes.append("No clear rhythmic pulse detected (ambient/speech/atonal, or too short a clip).")
    if centroid_hz:
        brightness = "bright/treble-heavy" if centroid_hz > 3000 else "warm/bass-heavy" if centroid_hz < 800 else "balanced"
        notes.append(f"Spectral centroid ~{centroid_hz} Hz -> sounds {brightness}.")
    if crest_factor_db is not None:
        dynamics = "wide dynamic range (punchy/uncompressed)" if crest_factor_db > 12 else "heavily compressed/limited" if crest_factor_db < 6 else "moderate dynamic range"
        notes.append(f"Crest factor {crest_factor_db} dB -> {dynamics}.")

    result = {
        "path": args.path,
        "duration_sec": round(duration, 3),
        "tempo_bpm": tempo_bpm,
        "tempo_confidence": tempo_confidence,
        "spectral_centroid_hz": centroid_hz,
        "spectral_rolloff_85pct_hz": rolloff85_hz,
        "peak_dbfs": dbfs(peak),
        "rms_dbfs": dbfs(rms),
        "crest_factor_db": crest_factor_db,
        "method": "Pure DSP/signal-processing heuristics (autocorrelation tempo, FFT spectral stats). "
                  "Not a trained genre/mood/instrument classifier -- treat 'notes' as descriptive hints, not facts.",
        "notes": notes,
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


_YAMNET_SR = 16000
_yamnet_cache = {}


def load_yamnet():
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import warnings
    warnings.filterwarnings("ignore")
    import logging
    logging.getLogger("tensorflow").setLevel(logging.ERROR)

    if "model" not in _yamnet_cache:
        try:
            import tensorflow as tf
            import tensorflow_hub as hub
        except ImportError:
            sys.exit(
                "tensorflow / tensorflow-hub are not installed. "
                "Run: python -m pip install tensorflow tensorflow-hub"
            )
        tf.get_logger().setLevel("ERROR")
        model = hub.load("https://tfhub.dev/google/yamnet/1")
        class_map_path = model.class_map_path().numpy().decode("utf-8")
        import csv
        with open(class_map_path, encoding="utf-8") as f:
            classes = [row[2] for row in csv.reader(f)][1:]
        _yamnet_cache["model"] = model
        _yamnet_cache["classes"] = classes
    return _yamnet_cache["model"], _yamnet_cache["classes"]


def cmd_classify(args):
    require_ffmpeg()
    import numpy as np

    waveform = decode_mono_float(args.path, _YAMNET_SR)
    if len(waveform) == 0:
        sys.exit("Decoded 0 samples; file may be empty or corrupt.")

    model, classes = load_yamnet()
    scores, embeddings, spectrogram = model(waveform)
    scores = scores.numpy()  # shape: (num_frames, 521), ~1 frame per 0.48s

    mean_scores = scores.mean(axis=0)
    top_idx = np.argsort(mean_scores)[::-1][: args.top]
    top_labels = [{"label": classes[i], "score": round(float(mean_scores[i]), 3)} for i in top_idx]

    # Per-frame top-1 label, run-length encoded into a compact timeline of sound events over time.
    hop_sec = len(waveform) / _YAMNET_SR / max(1, len(scores))
    frame_top1 = scores.argmax(axis=1)
    timeline = []
    if len(frame_top1):
        run_label = frame_top1[0]
        run_start = 0
        for i in range(1, len(frame_top1) + 1):
            if i == len(frame_top1) or frame_top1[i] != run_label:
                timeline.append({
                    "start_sec": round(run_start * hop_sec, 2),
                    "end_sec": round(i * hop_sec, 2),
                    "label": classes[run_label],
                    "score": round(float(scores[run_start:i, run_label].mean()), 3),
                })
                if i < len(frame_top1):
                    run_label = frame_top1[i]
                    run_start = i

    result = {
        "path": args.path,
        "duration_sec": round(len(waveform) / _YAMNET_SR, 2),
        "model": "YAMNet (Google, AudioSet, 521 classes) via TF-Hub",
        "top_labels": top_labels,
        "notes": [
            "Scores are classifier confidences in [0, 1], not certainties -- treat low scores (<0.3) "
            "as 'maybe' rather than a confirmed identification.",
        ],
    }
    if not args.no_timeline:
        result["event_timeline"] = timeline
    print(json.dumps(result, indent=2, ensure_ascii=False))


_ACCENT_MODEL_SOURCE = "Jzuluaga/accent-id-commonaccent_xlsr-en-english"
_accent_classifier_cache = {}


def cmd_accent(args):
    """English-accent classification (16 English-speaking regions) via a SpeechBrain
    wav2vec2-XLSR model fine-tuned on CommonAccent. English speech only -- this model
    was trained to distinguish English accents, not to detect language or classify
    accents of other languages."""
    require_ffmpeg()
    try:
        from speechbrain.pretrained.interfaces import foreign_class
        import torch
    except ImportError:
        sys.exit(
            "torch / speechbrain are not installed. "
            "Run: python -m pip install torch torchaudio speechbrain transformers"
        )

    if "classifier" not in _accent_classifier_cache:
        _accent_classifier_cache["classifier"] = foreign_class(
            source=_ACCENT_MODEL_SOURCE,
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
        )
    classifier = _accent_classifier_cache["classifier"]

    # Decode via our own ffmpeg-based helper (not speechbrain/torchaudio's file loader --
    # it mishandles absolute Windows paths) and feed the waveform tensor directly.
    waveform = decode_mono_float(args.path, 16000)
    if len(waveform) == 0:
        sys.exit("Decoded 0 samples; file may be empty or corrupt.")
    wavs = torch.from_numpy(waveform).unsqueeze(0)
    wav_lens = torch.tensor([1.0])
    out_prob, score, index, text_lab = classifier.classify_batch(wavs, wav_lens)

    probs = out_prob.squeeze(0)
    top_n = min(args.top, probs.shape[0])
    top = torch.topk(probs, top_n)
    top_labels = [
        {"label": classifier.hparams.label_encoder.ind2lab[i], "score": round(float(p), 4)}
        for i, p in zip(top.indices.tolist(), top.values.tolist())
    ]

    result = {
        "path": args.path,
        "model": "CommonAccent XLSR English accent classifier (16 English-speaking regions) via SpeechBrain",
        "scope": "English speech only -- running this on non-English audio produces a meaningless label.",
        "top_labels": top_labels,
        "notes": [
            "Scores are softmax confidences in [0, 1]; treat anything below ~0.5 as uncertain, "
            "and a near-even spread across top labels as 'can't tell' rather than picking the top one as fact.",
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


def cmd_play(args):
    require_ffmpeg()
    cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
    if args.start is not None:
        cmd += ["-ss", str(args.start)]
    if args.duration is not None:
        cmd += ["-t", str(args.duration)]
    cmd.append(args.path)
    proc = subprocess.run(cmd)
    if proc.returncode != 0:
        sys.exit(f"ffplay exited with code {proc.returncode}")
    print("Playback finished.")


def main():
    # On Windows, stdout otherwise defaults to the console's legacy codepage (e.g. cp1252), which
    # silently mis-encodes non-ASCII text (accents, non-Latin scripts) instead of writing valid UTF-8.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Inspect, analyze, and play audio files (MP3, WAV, etc.)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show format/codec metadata via ffprobe")
    p_info.add_argument("path")
    p_info.set_defaults(func=cmd_info)

    p_analyze = sub.add_parser("analyze", help="Decode and compute PCM-level statistics")
    p_analyze.add_argument("path")
    p_analyze.add_argument("--chunk-sec", type=float, default=1.0, help="Loudness timeline chunk size in seconds")
    p_analyze.add_argument("--silence-threshold", type=int, default=100, help="Int16 amplitude below which a sample counts as silent")
    p_analyze.add_argument("--no-timeline", action="store_true", help="Omit the per-chunk loudness timeline")
    p_analyze.add_argument("--no-waveform", action="store_true", help="Omit the ASCII waveform render")
    p_analyze.add_argument("--waveform-width", type=int, default=80)
    p_analyze.set_defaults(func=cmd_analyze)

    p_play = sub.add_parser("play", help="Play the audio file through the system's default output device")
    p_play.add_argument("path")
    p_play.add_argument("--start", type=float, default=None, help="Start offset in seconds")
    p_play.add_argument("--duration", type=float, default=None, help="Limit playback to this many seconds")
    p_play.set_defaults(func=cmd_play)

    p_transcribe = sub.add_parser("transcribe", help="Real speech-to-text via local faster-whisper (what was actually said)")
    p_transcribe.add_argument("path")
    p_transcribe.add_argument("--model", default="small", help="Whisper model size: tiny/base/small/medium/large-v3 (default: small)")
    p_transcribe.add_argument("--language", default=None, help="Force a language code (e.g. 'es'); default auto-detects")
    p_transcribe.add_argument("--no-vad", action="store_true", help="Disable voice-activity filtering")
    p_transcribe.set_defaults(func=cmd_transcribe)

    p_describe = sub.add_parser("describe", help="Heuristic DSP descriptors for music/non-speech audio: tempo, brightness, dynamics")
    p_describe.add_argument("path")
    p_describe.set_defaults(func=cmd_describe)

    p_classify = sub.add_parser("classify", help="Identify what the sound actually is (521 AudioSet classes via Google's YAMNet)")
    p_classify.add_argument("path")
    p_classify.add_argument("--top", type=int, default=5, help="Number of top labels to return")
    p_classify.add_argument("--no-timeline", action="store_true", help="Omit the per-segment event timeline")
    p_classify.set_defaults(func=cmd_classify)

    p_accent = sub.add_parser("accent", help="Classify an English speaker's accent (16 English-speaking regions)")
    p_accent.add_argument("path")
    p_accent.add_argument("--top", type=int, default=5, help="Number of top labels to return")
    p_accent.set_defaults(func=cmd_accent)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
