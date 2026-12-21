#!/usr/bin/env python3
"""Make the audio signal of a video stronger: louder, clearer, no clipping.

Chain applied to the audio (the picture is copied untouched):
  1. high-pass filter  - removes low rumble that wastes headroom
  2. compressor        - lifts quiet parts closer to the loud parts
  3. loudnorm (2-pass) - raises overall loudness to the target LUFS
                         while keeping true peaks below the ceiling

Usage:
  python3 boost_signal.py input.mp4                 # writes input_boosted.mp4
  python3 boost_signal.py input.mp4 -o out.mp4 --target -12
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def ffmpeg(args):
    result = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", *args],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        sys.exit(f"ffmpeg failed:\n{result.stderr[-2000:]}")
    return result.stderr


def has_audio(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index", "-of", "csv=p=0", str(path)],
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip())


def loudness(path, filters="anull", target=-14.0, peak=-1.0, lra=11.0):
    """Measure loudness of `path` after `filters`, using loudnorm's analysis."""
    chain = f"{filters},loudnorm=I={target}:TP={peak}:LRA={lra}:print_format=json"
    log = ffmpeg(["-i", str(path), "-vn", "-af", chain, "-f", "null", "-"])
    match = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", log, re.S)
    if not match:
        sys.exit("Could not read loudness measurement from ffmpeg.")
    return json.loads(match.group(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path, help="video (or audio) file to boost")
    parser.add_argument("-o", "--output", type=Path,
                        help="output file (default: <input>_boosted.<ext>)")
    parser.add_argument("--target", type=float, default=-14.0,
                        help="loudness target in LUFS; higher = louder "
                             "(default -14, the YouTube/Spotify level; max -5)")
    parser.add_argument("--peak", type=float, default=-1.0,
                        help="true-peak ceiling in dBTP (default -1.0)")
    parser.add_argument("--no-compress", action="store_true",
                        help="skip the compressor (keeps natural dynamics)")
    parser.add_argument("--highpass", type=float, default=80.0,
                        help="high-pass cutoff in Hz, 0 to disable (default 80)")
    args = parser.parse_args()

    src = args.input
    if not src.is_file():
        sys.exit(f"Input not found: {src}")
    if not has_audio(src):
        sys.exit(f"{src} has no audio track to boost.")
    if not -70 <= args.target <= -5:
        sys.exit("--target must be between -70 and -5 LUFS.")
    out = args.output or src.with_name(f"{src.stem}_boosted{src.suffix}")

    pre = []
    if args.highpass > 0:
        pre.append(f"highpass=f={args.highpass}")
    if not args.no_compress:
        pre.append("acompressor=threshold=-24dB:ratio=3:attack=5:release=150:knee=6")
    pre_chain = ",".join(pre) or "anull"
    lra = 7.0 if not args.no_compress else 11.0

    print(f"Measuring {src.name} ...")
    before = loudness(src, target=args.target, peak=args.peak, lra=lra)
    m = loudness(src, pre_chain, args.target, args.peak, lra)

    norm = (
        f"loudnorm=I={args.target}:TP={args.peak}:LRA={lra}"
        f":measured_I={m['input_i']}:measured_TP={m['input_tp']}"
        f":measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}"
        f":offset={m['target_offset']}:linear=true"
    )
    print("Boosting ...")
    ffmpeg([
        "-y", "-i", str(src),
        "-map", "0:v?", "-map", "0:a:0",
        "-af", f"{pre_chain},{norm}",
        "-c:v", "copy",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
        "-movflags", "+faststart",
        str(out),
    ])

    after = loudness(out, target=args.target, peak=args.peak, lra=lra)
    gain = float(after["input_i"]) - float(before["input_i"])
    print(f"\nDone -> {out}")
    print(f"  Loudness : {before['input_i']:>6} LUFS  ->  {after['input_i']:>6} LUFS"
          f"  ({gain:+.1f} dB)")
    print(f"  True peak: {before['input_tp']:>6} dBTP  ->  {after['input_tp']:>6} dBTP")


if __name__ == "__main__":
    main()
