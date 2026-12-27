"""Module 4: OpenCV Procedural FX + FFmpeg HarfBuzz Manjari Subtitles + Final Concat."""

import os
import subprocess
import textwrap
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

W, H, FPS = 1344, 768, 24


def _ensure_font():
    font_file = "/usr/share/fonts/truetype/malayalam/Manjari-Regular.ttf"
    if not os.path.exists(font_file):
        subprocess.run(
            ["bash", "-c", "apt-get -qq update && apt-get -qq install -y fonts-smc-manjari fonts-noto-core > /dev/null 2>&1"],
            check=False,
        )


def _audio_duration(wav_path: Path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", str(wav_path),
    ]).decode().strip()
    return max(1.0, float(out or 1.0))


def _ass_time(sec: float) -> str:
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _write_ass(text: str, dur: float, ass_path: Path):
    wrapped = "\\N".join(textwrap.wrap(text.strip(), width=42))
    content = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,Manjari,36,&H00FFFFFF,&H0000FFFF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,2.6,1.5,2,60,60,42,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,{_ass_time(0.05)},{_ass_time(max(0.2, dur - 0.05))},Sub,,0,0,0,,{wrapped}
"""
    ass_path.write_text(content, encoding="utf-8")


def _ease_io(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def _render_fx_video(img_path: Path, dur: float, camera: str, atmosphere: str, out_mp4: Path, seed: int):
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Missing image: {img_path}")
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LANCZOS4)

    n_frames = max(FPS, int(round(dur * FPS)))
    rng = np.random.default_rng(seed)
    n_p = 36 if atmosphere in ("dust_sunbeams", "dark_glow", "energy_glow", "tear_shimmer", "rain_drops") else 0
    px = rng.uniform(0, W, n_p)
    py = rng.uniform(0, H, n_p)
    pr = rng.uniform(1.5, 4.0, n_p)
    ps = rng.uniform(12.0, 28.0, n_p)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(out_mp4), fourcc, FPS, (W, H))

    for i in range(n_frames):
        t = _ease_io(i / max(1, n_frames - 1))
        if camera == "zoom_in":
            sc, dx, dy = 1.0 + 0.08 * t, 0.0, 0.0
        elif camera == "zoom_out":
            sc, dx, dy = 1.08 - 0.08 * t, 0.0, 0.0
        elif camera == "pan_left":
            sc, dx, dy = 1.08, (0.5 - t) * 0.06 * W, 0.0
        elif camera == "pan_right":
            sc, dx, dy = 1.08, (t - 0.5) * 0.06 * W, 0.0
        else:
            sc, dx, dy = 1.04, 0.0, 0.0

        cw, ch = int(W / sc), int(H / sc)
        cx = int(np.clip((W - cw) / 2 + dx, 0, W - cw))
        cy = int(np.clip((H - ch) / 2 + dy, 0, H - ch))
        frame = cv2.resize(img[cy : cy + ch, cx : cx + cw], (W, H), interpolation=cv2.INTER_LINEAR)

        if n_p > 0:
            overlay = frame.copy()
            sec = i / FPS
            for k in range(n_p):
                if atmosphere == "rain_drops":
                    rx = int((px[k] - sec * 80) % W)
                    ry = int((py[k] + sec * 380) % H)
                    cv2.line(overlay, (rx, ry), (rx - 4, ry + 18), (220, 230, 245), 1, cv2.LINE_AA)
                else:
                    cx_p = int((px[k] + np.sin(sec * 0.8 + k) * 14) % W)
                    cy_p = int((py[k] - sec * ps[k] * 0.4) % H)
                    color = (255, 240, 170) if atmosphere == "dust_sunbeams" else (255, 235, 110) if atmosphere == "energy_glow" else (235, 210, 180)
                    cv2.circle(overlay, (cx_p, cy_p), int(pr[k]), color, -1, cv2.LINE_AA)
            alpha = 0.22 if atmosphere != "rain_drops" else 0.30
            frame = cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0)

        vw.write(frame)
    vw.release()


def run_composer(shots: list[dict], out_dir: str | Path, shot_filter: Optional[set[int]] = None, force: bool = False):
    _ensure_font()
    out_dir = Path(out_dir)
    img_dir = out_dir / "03_scenes_master"
    aud_dir = out_dir / "01_audio_final"
    clip_dir = out_dir / "04_clips_master"
    clip_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/engine_compose")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    concat_lines = []
    for s in shots:
        sid = s["id"]
        img_p = img_dir / f"shot_{sid:02d}.png"
        aud_p = aud_dir / f"shot_{sid:02d}.wav"
        clip_p = clip_dir / f"clip_{sid:02d}.mp4"
        if not img_p.exists() or not aud_p.exists():
            if not shot_filter or sid in shot_filter:
                print(f"⚠️ Skipping S{sid:02d} (missing image or audio)")
            continue

        should_build = force or (not clip_p.exists()) or (shot_filter and sid in shot_filter)
        if should_build:
            dur = _audio_duration(aud_p) + 0.25
            raw_v = tmp_dir / f"raw_{sid:02d}.mp4"
            ass_p = tmp_dir / f"sub_{sid:02d}.ass"
            _render_fx_video(img_p, dur, s.get("camera", "zoom_in"), s.get("atmosphere", "none"), raw_v, seed=sid * 31)
            _write_ass(s.get("subtitle_text", ""), dur, ass_p)
            subprocess.run([
                "ffmpeg", "-y", "-i", str(raw_v), "-i", str(aud_p),
                "-vf", f"ass={ass_p}",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k", "-shortest", str(clip_p),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"🎬 Built clip S{sid:02d} ({dur:.1f}s)")

        concat_lines.append(f"file '{clip_p}'")

    concat_txt = out_dir / "_concat_full.txt"
    concat_txt.write_text("\n".join(concat_lines), encoding="utf-8")
    final_mp4 = out_dir / "final_full_movie.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy", str(final_mp4),
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"\n🎉 FINAL MOVIE READY: {final_mp4}")
