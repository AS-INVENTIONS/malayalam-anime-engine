"""Module 3: Dual-GPU Animagine XL 4.0 with sd_embed (Zero 77-Token Truncation!) + Halal Guardrail."""

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from PIL import Image, ImageDraw

STYLE_END = "cinematic lighting, detailed anime background, makoto shinkai style, masterpiece, high score, absurdres"

BASE_NEG = (
    "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, "
    "watermark, text, 3d, photorealistic, nsfw, revealing, skin-tight, "
    "leotard, swimsuit, bare legs, cleavage, underwear, collage"
)


def _ensure_sd_embed():
    try:
        import sd_embed  # noqa: F401
    except ImportError:
        print("⏳ Installing sd_embed (official SDXL unlimited-token support)...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/xhinker/sd_embed.git@main"],
            check=True,
        )


def _dedup_tags(tag_str: str) -> str:
    seen, out = set(), []
    for t in (x.strip() for x in tag_str.split(",")):
        if not t:
            continue
        k = t.lower()
        if k not in seen:
            seen.add(k)
            out.append(t)
    return ", ".join(out)


def build_jobs(bible: dict, shots: list[dict], img_dir: Path, shot_filter: Optional[set[int]] = None, force: bool = False) -> list[dict]:
    chars = {c["token"].strip(): c for c in bible.get("characters", [])}
    locs = {l["location_id"].strip(): l for l in bible.get("locations", [])}

    jobs = []
    for s in shots:
        sid = s["id"]
        out_p = img_dir / f"shot_{sid:02d}.png"
        if shot_filter and sid not in shot_filter:
            continue
        if out_p.exists() and not force:
            continue

        raw_p = s["visual_prompt"]
        is_photo = bool(re.search(r"\b(photograph|photo|portrait depicting)\b", raw_p, re.I))
        outfit_ov = str(s.get("outfit_override", "")).strip()
        vis_tokens = s.get("visible_characters", [])

        # Keep action/facing tags upfront; expand identity + outfit cleanly
        p = raw_p
        clone_neg = []
        for tok, c in chars.items():
            if tok in p:
                repl_parts = [c["identity_tags"]]
                if not is_photo:
                    if outfit_ov and len(vis_tokens) == 1:
                        repl_parts.append(outfit_ov)
                    else:
                        repl_parts.append(c["default_outfit"])
                p = p.replace(tok, ", ".join(x for x in repl_parts if x))

        p = re.sub(r"\{[A-Z0-9_]+\}", "", p)

        # Reinforce spatial facing if model omitted explicit tag
        facing = s.get("subject_facing", "none")
        if facing == "facing_away_from_camera" and "from behind" not in p.lower():
            p = f"from behind, {p}"

        if len(vis_tokens) == 1 and not is_photo:
            c0 = chars.get(vis_tokens[0], {})
            if c0.get("gender") == "female":
                clone_neg.append("2girls, multiple girls, clone")
            elif c0.get("gender") == "male":
                clone_neg.append("2boys, multiple boys, clone")

        loc = locs.get(s.get("location_id", ""), {})
        setting_tag = ""
        neg_setting = []
        if loc.get("setting_type") == "outdoors":
            setting_tag = "outdoors"
            neg_setting.append("indoors, hallway, corridor")
        elif loc.get("setting_type") == "indoors":
            setting_tag = "indoors"

        cs = s.get("camera_side", "neutral")
        if cs == "through_opening_from_inside" and "through" not in p.lower():
            p = f"{p}, framed through open window"
        elif cs == "through_opening_from_outside" and "through" not in p.lower():
            p = f"{p}, viewed from outside through opening"

        pos_str = _dedup_tags(f"{p}, {setting_tag}, {STYLE_END}")
        neg_base = BASE_NEG.replace(", text", "") if re.search(r"\b(labeled|letters|stenciled|sign)\b", raw_p, re.I) else BASE_NEG
        neg_str = _dedup_tags(f"{neg_base}, {', '.join(clone_neg)}, {', '.join(neg_setting)}, {s.get('negative_extra', '')}")

        seed = int(s.get("location_seed", 10101)) + sid * 13
        jobs.append({
            "id": sid,
            "out": str(out_p),
            "pos": pos_str,
            "neg": neg_str,
            "seed": seed,
        })
    return jobs


def make_storyboard(shots: list[dict], img_dir: Path, out_path: Path, cols: int = 3, tw: int = 390, th: int = 223):
    rendered = [s for s in shots if (img_dir / f"shot_{s['id']:02d}.png").exists()]
    rows = max(1, math.ceil(len(rendered) / cols))
    sheet = Image.new("RGB", (cols * tw, rows * th), (16, 16, 20))
    draw = ImageDraw.Draw(sheet)
    for idx, s in enumerate(rendered):
        p = img_dir / f"shot_{s['id']:02d}.png"
        im = Image.open(p).resize((tw, th), Image.Resampling.LANCZOS)
        x, y = (idx % cols) * tw, (idx // cols) * th
        sheet.paste(im, (x, y))
        label = f"S{s['id']:02d} | {s['location_id'][:14]} | {s['speaker']}({s.get('actor_voice','?')}) | {s.get('sfx','none')}"
        draw.rectangle([x, y, x + tw, y + 20], fill=(0, 0, 0))
        draw.text((x + 5, y + 4), label, fill=(255, 228, 100))
    sheet.save(out_path)
    print(f"🖼️ QA Storyboard saved: {out_path}", flush=True)


def run_visuals(
    bible: dict,
    shots: list[dict],
    out_dir: str | Path,
    shot_filter: Optional[set[int]] = None,
    force: bool = False,
    steps: int = 28,
    cfg: float = 6.5,
):
    import torch

    out_dir = Path(out_dir)
    img_dir = out_dir / "03_scenes_master"
    img_dir.mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(bible, shots, img_dir, shot_filter=shot_filter, force=force)
    if jobs:
        _ensure_sd_embed()
        jobs_file = out_dir / "_visual_jobs.json"
        jobs_file.write_text(json.dumps(jobs, ensure_ascii=False, indent=2), encoding="utf-8")

        worker = Path("/tmp/engine_animagine_worker.py")
        worker.write_text(r'''
import json, sys, time, torch
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler
from sd_embed.embedding_funcs import get_weighted_text_embeddings_sdxl

gpu_id   = int(sys.argv[1])
job_file = sys.argv[2]
mod_idx  = int(sys.argv[3])
n_gpus   = int(sys.argv[4])
steps    = int(sys.argv[5])
cfg      = float(sys.argv[6])

all_jobs = json.load(open(job_file, encoding="utf-8"))
my_jobs  = [j for i, j in enumerate(all_jobs) if i % n_gpus == mod_idx]
if not my_jobs:
    sys.exit(0)

pipe = StableDiffusionXLPipeline.from_pretrained(
    "cagliostrolab/animagine-xl-4.0",
    dtype=torch.float16,
    use_safetensors=True,
).to(f"cuda:{gpu_id}")
pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
pipe.vae.enable_tiling()

for i, j in enumerate(my_jobs, 1):
    t0 = time.time()
    gen = torch.Generator(device=f"cuda:{gpu_id}").manual_seed(int(j["seed"]))
    pos_emb, neg_emb, pooled_emb, neg_pooled_emb = get_weighted_text_embeddings_sdxl(
        pipe=pipe, prompt=j["pos"], neg_prompt=j["neg"]
    )
    img = pipe(
        prompt_embeds=pos_emb,
        negative_prompt_embeds=neg_emb,
        pooled_prompt_embeds=pooled_emb,
        negative_pooled_prompt_embeds=neg_pooled_emb,
        width=1344,
        height=768,
        guidance_scale=cfg,
        num_inference_steps=steps,
        generator=gen,
    ).images[0]
    img.save(j["out"])
    pt = len(pipe.tokenizer.encode(j["pos"]))
    nt = len(pipe.tokenizer.encode(j["neg"]))
    print(f"[GPU {gpu_id}] ({i}/{len(my_jobs)}) S{j['id']:02d} ({time.time()-t0:.1f}s) | ZERO-TRUNC tokens POS={pt} NEG={nt}", flush=True)
''', encoding="utf-8")

        n_gpus = max(1, min(2, torch.cuda.device_count()))
        print(f"🎨 Rendering {len(jobs)} shot(s) across {n_gpus} GPU(s) (Animagine XL 4.0 + sd_embed, CFG {cfg})...", flush=True)
        t0 = time.time()
        procs = [
            subprocess.Popen([sys.executable, str(worker), str(g), str(jobs_file), str(g), str(n_gpus), str(steps), str(cfg)])
            for g in range(n_gpus)
        ]
        codes = [p.wait() for p in procs]
        if not all(c == 0 for c in codes):
            raise RuntimeError(f"Animagine worker failed with codes: {codes}")
        print(f"✅ Visual rendering finished in {time.time()-t0:.1f}s", flush=True)
    else:
        print("✅ All scene images already cached!", flush=True)

    make_storyboard(shots, img_dir, out_dir / "storyboard_preview.png")
