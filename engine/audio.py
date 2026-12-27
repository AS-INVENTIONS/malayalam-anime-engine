"""Module 2: Mozhi-TTS v4.1 Native Malayalam Audio + Role-Based DSP + Halal Foley SFX."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

SFX_SR = 44100


def ensure_sfx_bank(sfx_dir: Path):
    """Synthesize 100% Halal no-music natural Foley SFX once."""
    sfx_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)

    def save(name: str, arr: np.ndarray, gain: float = 0.85):
        p = sfx_dir / f"{name}.wav"
        if p.exists():
            return
        pk = float(np.max(np.abs(arr)))
        if pk > 0:
            arr = (arr / pk) * gain
        sf.write(str(p), arr.astype(np.float32), SFX_SR)

    tw = np.linspace(0, 12.0, SFX_SR * 12, endpoint=False)
    w = np.convolve(rng.standard_normal(len(tw)), np.ones(90) / 90.0, mode="same")
    w *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.3 * tw)
    save("wind", w, 0.35)

    tr = np.linspace(0, 12.0, SFX_SR * 12, endpoint=False)
    rain = np.convolve(rng.standard_normal(len(tr)), np.ones(12) / 12.0, mode="same")
    rain *= 0.75 + 0.25 * np.sin(2 * np.pi * 0.5 * tr)
    save("rain", rain, 0.30)

    td = np.linspace(0, 1.8, int(SFX_SR * 1.8), endpoint=False)
    body = np.sin(2 * np.pi * (48 + 95 * np.exp(-14 * td)) * td) * np.exp(-5.5 * td)
    nd = rng.standard_normal(len(td))
    crack = (np.convolve(nd, np.ones(12) / 12.0, mode="same") - np.convolve(nd, np.ones(80) / 80.0, mode="same")) * np.exp(-22.0 * td)
    room = np.convolve(nd, np.ones(140) / 140.0, mode="same") * np.exp(-4.0 * td) * 0.45
    slam = np.zeros_like(td)
    off = int(0.08 * SFX_SR)
    slam[off:] = (0.95 * body + 0.85 * crack + room)[: len(td) - off]
    save("door_slam", slam, 0.95)

    tb = np.linspace(0, 3.0, SFX_SR * 3, endpoint=False)
    bulbs = np.zeros_like(tb)
    for st in (0.15, 0.45, 0.85):
        idx = int(st * SFX_SR)
        bulbs[idx : idx + 450] += np.exp(-np.linspace(0, 9, 450)) * rng.standard_normal(450) * 0.9
    hum = 0.08 * np.sin(2 * np.pi * 100 * tb) * (tb > 0.2)
    save("bulbs_on", bulbs + hum, 0.70)

    tf = np.linspace(0, 4.0, SFX_SR * 4, endpoint=False)
    steps = np.zeros_like(tf)
    for st in (0.25, 0.85, 1.45, 2.05, 2.65):
        idx = int(st * SFX_SR)
        nf = rng.standard_normal(4000)
        sh = (np.convolve(nf, np.ones(18) / 18.0, mode="same") - np.convolve(nf, np.ones(90) / 90.0, mode="same")) * np.exp(-np.linspace(0, 12, 4000))
        steps[idx : idx + 4000] += sh
    save("footsteps", steps, 0.75)

    ts = np.linspace(0, 3.5, int(SFX_SR * 3.5), endpoint=False)
    screw = np.zeros_like(ts)
    for st in (0.2, 0.6, 1.1, 1.5, 2.1, 2.6):
        idx = int(st * SFX_SR)
        tl = np.linspace(0, 0.09, int(SFX_SR * 0.09), endpoint=False)
        screw[idx : idx + len(tl)] += np.sin(2 * np.pi * 1950 * tl) * np.exp(-45 * tl) + 0.5 * rng.standard_normal(len(tl)) * np.exp(-60 * tl)
    save("screwdriver", screw, 0.65)


def ensure_mozhi_env(env_dir: Path = Path("/tmp/mozhi_env")) -> Path:
    py_bin = env_dir / "bin" / "python"
    if not py_bin.exists():
        print("⏳ Creating isolated Python 3.11 env for Mozhi-TTS...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        subprocess.run(["uv", "venv", "--python", "3.11", str(env_dir)], check=True)
        subprocess.run(
            ["uv", "pip", "install", "--python", str(py_bin), "-q", "-U", "git+https://huggingface.co/nuhmanpk/mozhi-tts"],
            check=True,
        )
    return py_bin


def _apply_aliases(text: str, aliases: Optional[dict]) -> str:
    if not aliases:
        return text
    for src, dst in aliases.items():
        text = text.replace(src, dst)
    return text


def _tag_emotion(voice: str, speaker: str, emotion: str, text: str) -> str:
    t = text.strip()
    if not t or t.startswith("["):
        return t
    if voice not in ("Arjun", "Thara"):
        return t
    e = str(emotion or "neutral").lower()
    if speaker == "narrator":
        return f"[sad] {t}" if ("sad" in e or "melanchol" in e) else t
    mapping = {
        "happy": "[happy]",
        "sad": "[sad]",
        "angry": "[angry]",
        "fearful": "[fearful]",
        "surprised": "[surprised]",
        "curious": "[question]",
        "whisper": "[whispers]",
    }
    tag = mapping.get(e, "")
    return f"{tag} {t}".strip() if tag else t


def _get_sr(wav_path: Path) -> int:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate", "-of", "default=noprint_wrappers=1:nokey=1",
        str(wav_path),
    ]).decode().strip()
    return int(out or 24000)


def run_audio(
    shots: list[dict],
    out_dir: str | Path,
    tts_aliases: Optional[dict] = None,
    shot_filter: Optional[set[int]] = None,
    force: bool = False,
):
    out_dir = Path(out_dir)
    sfx_dir = out_dir / "00_sfx"
    raw_dir = out_dir / "01_audio_acting_raw"
    act_dir = out_dir / "01_audio_acting"
    fin_dir = out_dir / "01_audio_final"
    for d in (sfx_dir, raw_dir, act_dir, fin_dir):
        d.mkdir(parents=True, exist_ok=True)

    ensure_sfx_bank(sfx_dir)

    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        try:
            from kaggle_secrets import UserSecretsClient
            hf_token = UserSecretsClient().get_secret("HF_TOKEN")
            os.environ["HF_TOKEN"] = hf_token
        except Exception:
            pass

    target_shots = [s for s in shots if not shot_filter or s["id"] in shot_filter]
    jobs = []
    for s in target_shots:
        raw_wav = raw_dir / f"shot_{s['id']:02d}.wav"
        if raw_wav.exists() and not force:
            continue
        vp = s.get("voice_profile", {"voice": "Arjun", "style": "narration", "pitch_ratio": 1.0, "tempo_ratio": 1.0})
        voice = vp["voice"]
        tts_txt = _apply_aliases(s["tts_text"], tts_aliases)
        tts_txt = _tag_emotion(voice, s["speaker"], s.get("emotion", "neutral"), tts_txt)
        jobs.append({
            "id": s["id"],
            "voice": voice,
            "style": vp.get("style"),
            "text": tts_txt,
            "out": str(raw_wav),
        })

    if jobs:
        if not hf_token:
            raise RuntimeError("HF_TOKEN missing (needed for Mozhi-TTS model download).")
        py_mozhi = ensure_mozhi_env()
        jobs_file = Path("/tmp/engine_mozhi_jobs.json")
        jobs_file.write_text(json.dumps(jobs, ensure_ascii=False), encoding="utf-8")

        runner = Path("/tmp/engine_run_mozhi.py")
        runner.write_text(r'''
import json, os
from huggingface_hub import login
login(token=os.environ["HF_TOKEN"])
import mozhi_tts

jobs = json.load(open("/tmp/engine_mozhi_jobs.json", encoding="utf-8"))
tts = mozhi_tts.load()
for i, j in enumerate(jobs, 1):
    print(f"[TTS {i}/{len(jobs)}] S{j['id']:02d} ({j['voice']}): {j['text']}")
    kwargs = {"voice": j["voice"]}
    if j.get("style"):
        kwargs["style"] = j["style"]
    try:
        audio, sr = tts(j["text"], **kwargs)
    except TypeError:
        audio, sr = tts(j["text"], voice=j["voice"])
    mozhi_tts.save(audio, sr, j["out"])
print("MOZHI_ENGINE_DONE")
''', encoding="utf-8")

        print(f"🎙️ Generating {len(jobs)} clips via Mozhi-TTS v4.1...")
        res = subprocess.run([str(py_mozhi), str(runner)], env=os.environ.copy(), capture_output=True, text=True)
        print(res.stdout)
        if res.returncode != 0:
            raise RuntimeError(f"Mozhi-TTS failed:\n{res.stderr[-1500:]}")
    else:
        print("✅ All raw TTS clips already cached!")

    print("🎚️ Mastering voices (-16 LUFS) & mixing Foley SFX...")
    for s in target_shots:
        sid = s["id"]
        raw_wav = raw_dir / f"shot_{sid:02d}.wav"
        act_wav = act_dir / f"shot_{sid:02d}.wav"
        fin_wav = fin_dir / f"shot_{sid:02d}.wav"
        if not raw_wav.exists():
            continue

        sr = _get_sr(raw_wav)
        vp = s.get("voice_profile", {})
        pr = float(vp.get("pitch_ratio", 1.0))
        tr = float(vp.get("tempo_ratio", 1.0))

        if abs(pr - 1.0) > 1e-3:
            eq = "highpass=f=90,treble=g=2:f=4500" if pr > 1.0 else "highpass=f=70,bass=g=3:f=130,treble=g=1.5:f=5000"
            af = f"asetrate={sr}*{pr},aresample={sr},atempo={tr},{eq},loudnorm=I=-16:TP=-1.5:LRA=11"
        else:
            af = "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"

        subprocess.run(
            ["ffmpeg", "-y", "-i", str(raw_wav), "-ar", str(sr), "-ac", "1", "-af", af, str(act_wav)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

        sfx_name = s.get("sfx", "none")
        sfx_path = sfx_dir / f"{sfx_name}.wav"
        if sfx_name != "none" and sfx_path.exists():
            vol = "0.28" if sfx_name in ("wind", "rain") else "0.55"
            subprocess.run([
                "ffmpeg", "-y", "-i", str(act_wav), "-stream_loop", "-1", "-i", str(sfx_path),
                "-filter_complex", f"[1:a]volume={vol},aresample={sr}[sfx];[0:a][sfx]amix=inputs=2:duration=first:normalize=0[aout]",
                "-map", "[aout]", "-ac", "1", "-ar", str(sr), str(fin_wav),
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            shutil.copy2(act_wav, fin_wav)

    print(f"✅ Audio Engine complete -> {fin_dir}")
