"""Build the submission video from the slides and voice recordings.

The slides are docs/writeup/slides.typ (one page per block of docs/writeup/video_script.md). The voice is recorded
by the author; this script only cuts it under the slides. It never generates speech.

  python scripts/make_video.py --preview            silent video with the planned timings, to check the pictures
  python scripts/make_video.py                      video/audio/1.* … 6.*  ->  video/aiaf-invariants.mp4
  python scripts/make_video.py --single take.m4a    one recording of the whole script; the 5 longest pauses are
                                                    taken as the slide changes (leave 2 seconds between blocks)

Each clip is trimmed of silence at both ends, levelled, and given a short pause before and after. The script prints
the length of each block and the total, and says so if the total is over 3 minutes.
Needs typst and ffmpeg on PATH. Everything under video/ is ignored by git.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO = ROOT / "video"
BUILD = VIDEO / "build"
BLOCKS = 6
PLANNED = [15, 35, 50, 40, 25, 15]  # seconds per block in the script
LIMIT = 180.0
MARGIN = 2.0  # the submission form rejects anything over 3:00, so aim a little under
HEAD, TAIL = 0.35, 0.45  # pause before and after each clip, seconds
TRIM = "silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05"
VOICE = f"highpass=f=70,{TRIM},areverse,{TRIM},areverse,loudnorm=I=-16:TP=-1.5:LRA=11"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if proc.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd[:6])} …\n{proc.stderr[-1500:]}")
    return proc


def duration(path: Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]).stdout
    return float(out.strip())


def render_slides() -> list[Path]:
    BUILD.mkdir(parents=True, exist_ok=True)
    for old in BUILD.glob("slide-*.png"):
        old.unlink()
    run(["typst", "compile", "--root", str(ROOT), "--format", "png", "--ppi", "192",
         str(ROOT / "docs/writeup/slides.typ"), str(BUILD / "slide-{p}.png")])
    slides = sorted(BUILD.glob("slide-*.png"), key=lambda p: int(p.stem.split("-")[1]))
    if len(slides) != BLOCKS:
        sys.exit(f"expected {BLOCKS} slides, got {len(slides)}")
    return slides


def split_single(take: Path) -> list[Path]:
    """Cut one long recording at its 5 longest pauses."""
    log = run(["ffmpeg", "-hide_banner", "-i", str(take), "-af", "silencedetect=noise=-38dB:d=0.7",
               "-f", "null", "-"]).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", log)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", log)]
    total = duration(take)
    pauses = [(e - s, s, e) for s, e in zip(starts, ends) if s > 1.0 and e < total - 1.0]
    if len(pauses) < BLOCKS - 1:
        sys.exit(f"found only {len(pauses)} pauses of 0.7 s or more; need {BLOCKS - 1}. Record block by block instead.")
    cuts = sorted((s + e) / 2 for _, s, e in sorted(pauses, reverse=True)[: BLOCKS - 1])
    edges = [0.0, *cuts, total]
    clips = []
    for i in range(BLOCKS):
        out = BUILD / f"cut-{i + 1}.wav"
        run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{edges[i]:.3f}", "-to", f"{edges[i + 1]:.3f}",
             "-i", str(take), "-ac", "1", "-ar", "48000", str(out)])
        clips.append(out)
    print("slide changes at:", ", ".join(f"{c:.1f}s" for c in cuts))
    return clips


def find_clips() -> list[Path]:
    clips = []
    for i in range(1, BLOCKS + 1):
        found = [p for p in sorted((VIDEO / "audio").glob(f"{i}.*")) if p.suffix.lower() != ".txt"]
        if len(found) != 1:
            sys.exit(f"need exactly one recording named {i}.<ext> in {VIDEO / 'audio'}, found {len(found)}")
        clips.append(found[0])
    return clips


def segment(i: int, slide: Path, clip: Path | None, seconds: float | None) -> Path:
    out = BUILD / f"seg-{i}.mp4"
    video = "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2:color=0xfcfcfa,format=yuv420p[v]"
    base = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-loop", "1", "-framerate", "30", "-i", str(slide)]
    enc = ["-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-tune", "stillimage",
           "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-shortest", str(out)]
    if clip is None:
        audio = f"[1:a]atrim=duration={seconds}[a]"
        run([*base, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo", "-filter_complex", f"{video};{audio}", *enc])
    else:
        audio = f"[1:a]{VOICE},adelay={int(HEAD * 1000)}:all=1,apad=pad_dur={TAIL}[a]"
        run([*base, "-i", str(clip), "-filter_complex", f"{video};{audio}", *enc])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preview", action="store_true", help="silent video with the planned timings")
    ap.add_argument("--single", help="one recording of the whole script, cut at its longest pauses")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slides = render_slides()
    if args.preview:
        clips: list[Path | None] = [None] * BLOCKS
    elif args.single:
        clips = list(split_single(Path(args.single).expanduser()))
    else:
        clips = list(find_clips())

    segs = [segment(i + 1, slides[i], clips[i], PLANNED[i]) for i in range(BLOCKS)]
    listing = BUILD / "segments.txt"
    listing.write_text("".join(f"file '{s}'\n" for s in segs), encoding="utf-8")
    name = "preview-silent.mp4" if args.preview else "aiaf-invariants.mp4"
    out = Path(args.out).expanduser() if args.out else VIDEO / name
    run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
         "-c", "copy", "-movflags", "+faststart", str(out)])

    lengths = [duration(s) for s in segs]
    for i, (sec, plan) in enumerate(zip(lengths, PLANNED), 1):
        print(f"  block {i}: {sec:5.1f} s   (planned {plan} s)")
    total = duration(out)
    print(f"total {int(total // 60)}:{total % 60:04.1f}  ->  {out}")
    if total > LIMIT - MARGIN:
        print(f"Too long: the form accepts 3:00 or less and this is {total - (LIMIT - MARGIN):.1f} s over the {LIMIT - MARGIN:.0f} s target. "
              "Re-record the longest block faster, or shorten block 6.")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
