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

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
