"""One-command CLI orchestrator for the Malayalam Anime Engine (V2)."""

import argparse
import json
from pathlib import Path

from engine.audio import run_audio
from engine.composer import run_composer
from engine.director import assign_voice_profiles, run_director
from engine.visuals import run_visuals


def main():
    ap = argparse.ArgumentParser(description="Malayalam Anime Engine V2")
    ap.add_argument("--story", required=True, help="Path to plain Malayalam story .txt")
    ap.add_argument("--episode", required=True, help="Episode ID (output subfolder name)")
    ap.add_argument("--config", default=None, help="Optional per-episode JSON config (tts_aliases, voice_overrides)")
    ap.add_argument("--out-root", default="/kaggle/working", help="Output root directory")
    ap.add_argument("--only", default="director,audio,visuals,compose", help="Comma-separated stages")
    ap.add_argument("--shots", default=None, help="Comma-separated shot IDs to re-render, e.g. 5,14,17")
    ap.add_argument("--target-shots", default="40-60", help="Target shot range for Director")
    ap.add_argument("--critic-loops", type=int, default=2, help="Actor-Critic review rounds")
    ap.add_argument("--steps", type=int, default=28, help="Animagine inference steps")
    ap.add_argument("--cfg", type=float, default=6.5, help="Animagine CFG guidance scale")
    ap.add_argument("--force", action="store_true", help="Ignore checkpoints & rebuild selected stages")
    ap.add_argument("--ask-user", action="store_true", help="Ask interactive Malayalam clarification Q&A before generating shots")
    args = ap.parse_args()

    out_dir = Path(args.out_root) / args.episode
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = {x.strip().lower() for x in args.only.split(",") if x.strip()}
    shot_filter = {int(x) for x in args.shots.split(",") if x.strip()} if args.shots else None

    ep_cfg = {}
    if args.config and Path(args.config).exists():
        ep_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    story_text = Path(args.story).read_text(encoding="utf-8").strip()

    if "director" in stages:
        bible, shots = run_director(
            story_text=story_text,
            out_dir=out_dir,
            target_shots=args.target_shots,
            critic_loops=args.critic_loops,
            force=args.force,
            voice_overrides=ep_cfg.get("voice_overrides"),
            ask_user=args.ask_user,
        )
    else:
        bible = json.loads((out_dir / "story_bible.json").read_text(encoding="utf-8"))
        shots = assign_voice_profiles(
            json.loads((out_dir / "full_story_ai.json").read_text(encoding="utf-8")),
            bible,
            ep_cfg.get("voice_overrides"),
        )

    if "audio" in stages:
        run_audio(
            shots=shots,
            out_dir=out_dir,
            tts_aliases=ep_cfg.get("tts_aliases"),
            shot_filter=shot_filter,
            force=args.force,
        )

    if "visuals" in stages:
        run_visuals(
            bible=bible,
            shots=shots,
            out_dir=out_dir,
            shot_filter=shot_filter,
            force=args.force,
            steps=args.steps,
            cfg=args.cfg,
        )

    if "compose" in stages:
        run_composer(
            shots=shots,
            out_dir=out_dir,
            shot_filter=shot_filter,
            force=args.force,
        )


if __name__ == "__main__":
    main()
