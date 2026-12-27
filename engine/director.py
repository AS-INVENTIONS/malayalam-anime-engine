"""Module 1: Universal 4-Pass Actor-Critic AI Director (Fast Timeout + Per-Pass Checkpoints)."""

import hashlib
import json
import os
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel

PIPELINE_VERSION = "v2.4_fast_ckpt_director"

BAD_MODEL_TOKENS = (
    "tts", "live", "embed", "imagen", "image", "audio",
    "veo", "aqa", "learn", "nano-banana", "omni", "customtools",
    "transcribe", "computer-use", "decision", "robotics", "streaming", "lite",
)


def seed_from_location(loc_id: str) -> int:
    h = hashlib.md5(loc_id.strip().lower().encode("utf-8")).hexdigest()
    return (int(h[:6], 16) % 900000) + 10000


def _rank_model(name: str) -> tuple:
    n = name.lower()
    is_lite = 1 if "lite" in n else 0
    is_pro = 0 if "pro" in n else 1
    is_flash = 0 if "flash" in n else 1
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", n)
    ver = -(float(f"{m.group(1)}.{m.group(2) or 0}")) if m else 0
    return (is_lite, is_pro, ver, is_flash, name)


def get_gemini_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        try:
            from kaggle_secrets import UserSecretsClient
            key = UserSecretsClient().get_secret("GEMINI_API_KEY")
        except Exception:
            pass
    if not key:
        raise RuntimeError("GEMINI_API_KEY not found in env or Kaggle Secrets.")
    return key


class CharacterSpec(BaseModel):
    token: str
    name_lower: str
    gender: Literal["male", "female", "unknown"]
    age_group: Literal["child", "teen", "young_adult", "adult", "elder"]
    identity_tags: str
    default_outfit: str


class LocationSpec(BaseModel):
    location_id: str
    setting_type: Literal["indoors", "outdoors"]
    visual_anchor: str
    camera_side_rule: str


class StoryBible(BaseModel):
    characters: list[CharacterSpec]
    locations: list[LocationSpec]
    key_props: list[str]
    prop_state_timeline: str
    lighting_continuity: str


class Shot(BaseModel):
    id: int
    type: Literal["narration", "dialogue"]
    speaker: str
    emotion: Literal["neutral", "sad", "happy", "angry", "fearful", "surprised", "curious", "whisper"]
    location_id: str
    camera_side: Literal[
        "interior",
        "exterior",
        "through_opening_from_inside",
        "through_opening_from_outside",
        "neutral",
    ]
    visible_characters: list[str]
    outfit_override: str
    tts_text: str
    subtitle_text: str
    sfx: Literal["none", "wind", "door_slam", "bulbs_on", "footsteps", "screwdriver", "rain"]
    camera: Literal["zoom_in", "zoom_out", "pan_left", "pan_right"]
    atmosphere: Literal["dust_sunbeams", "dark_glow", "tear_shimmer", "energy_glow", "rain_drops", "none"]
    visual_prompt: str
    negative_extra: str


class Screenplay(BaseModel):
    shots: list[Shot]


class ShotIssue(BaseModel):
    shot_id: int
    severity: Literal["high", "medium", "low"]
    defect_type: str
    what_sdxl_would_draw_wrong: str
    exact_fix_instruction: str


class CritiqueReport(BaseModel):
    overall_score_out_of_10: int
    ready_to_render: bool
    issues: list[ShotIssue]


def assign_voice_profiles(shots: list[dict], bible: dict, voice_overrides: Optional[dict] = None) -> list[dict]:
    """Generic role/gender/age-based voice casting (zero story character hardcoding!)."""
    overrides = {k.lower(): v for k, v in (voice_overrides or {}).items()}
    char_meta = {c["name_lower"].strip().lower(): c for c in bible.get("characters", [])}

    for s in shots:
        spk = s["speaker"].strip().lower()
        if spk in overrides:
            vp = overrides[spk]
        elif spk == "narrator":
            vp = {"voice": "Arjun", "style": "narration", "pitch_ratio": 1.0, "tempo_ratio": 1.0}
        else:
            meta = char_meta.get(spk, {})
            gender = meta.get("gender", "unknown")
            age = meta.get("age_group", "adult")
            if gender == "female":
                vp = {"voice": "Thara", "style": None, "pitch_ratio": 1.0, "tempo_ratio": 1.0}
            elif gender == "male" and age in ("child", "teen"):
                vp = {"voice": "Arjun", "style": None, "pitch_ratio": 1.0905, "tempo_ratio": 0.9170}
            elif gender == "male":
                vp = {"voice": "Vishnu", "style": None, "pitch_ratio": 1.0, "tempo_ratio": 1.0}
            else:
                vp = {"voice": "Arjun", "style": "narration", "pitch_ratio": 1.0, "tempo_ratio": 1.0}
        s["actor_voice"] = vp["voice"]
        s["voice_profile"] = vp
    return shots


def run_director(
    story_text: str,
    out_dir: str | Path,
    target_shots: str = "40-60",
    critic_loops: int = 2,
    force: bool = False,
    voice_overrides: Optional[dict] = None,
) -> tuple[dict, list[dict]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bible_path = out_dir / "story_bible.json"
    json_path = out_dir / "full_story_ai.json"
    hash_path = out_dir / "_story_hash.txt"
    ckpt_dir = out_dir / "_checkpoints"

    story_hash = hashlib.md5(f"{PIPELINE_VERSION}::{target_shots}::{story_text}".encode("utf-8")).hexdigest()
    if (not force) and json_path.exists() and bible_path.exists() and hash_path.exists():
        if hash_path.read_text(encoding="utf-8").strip() == story_hash:
            print(f"✅ Director Checkpoint Hit ({PIPELINE_VERSION}): {json_path}", flush=True)
            bible_obj = json.loads(bible_path.read_text(encoding="utf-8"))
            shots = assign_voice_profiles(json.loads(json_path.read_text(encoding="utf-8")), bible_obj, voice_overrides)
            return bible_obj, shots

    # Manage per-pass checkpoints (clear only if story/version changed or --force)
    ckpt_hash_p = ckpt_dir / "hash.txt"
    if force or (not ckpt_hash_p.exists()) or (ckpt_hash_p.read_text(encoding="utf-8").strip() != story_hash):
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_hash_p.write_text(story_hash, encoding="utf-8")

    # 45s strict HTTP timeout (milliseconds) + disable silent SDK retry hang!
    try:
        http_opts = types.HttpOptions(timeout=150_000, retry_options=types.HttpRetryOptions(attempts=1))
    except Exception:
        http_opts = types.HttpOptions(timeout=150_000)

    client = genai.Client(api_key=get_gemini_api_key(), http_options=http_opts)
    avail = [
        m.name.replace("models/", "")
        for m in client.models.list()
        if "gemini" in m.name.lower()
        and not any(tok in m.name.lower() for tok in BAD_MODEL_TOKENS)
    ]
    models = sorted(avail, key=_rank_model)
    dead_models: set[str] = set()
    print(f"🧠 Director Models (150s timeout): {models[:10]}", flush=True)

    def call_gemini(prompt_text: str, schema_class, temp: float = 0.2) -> tuple[str, str]:
        last_err = None
        for attempt in range(2):
            for mod in models:
                if mod in dead_models:
                    continue
                t0 = time.time()
                try:
                    print(f"   👉 Calling {mod}...", flush=True)
                    res = client.models.generate_content(
                        model=mod,
                        contents=prompt_text,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=schema_class,
                            temperature=temp,
                            max_output_tokens=65536,
                        ),
                    )
                    print(f"      ✓ {mod} replied in {time.time()-t0:.1f}s", flush=True)
                    return res.text, mod
                except Exception as e:
                    msg = str(e)
                    print(f"   ⚠️ {mod} failed after {time.time()-t0:.1f}s ({type(e).__name__}: {msg[:100]})", flush=True)
                    if "404" in msg or "429" in msg or "NOT_FOUND" in msg or "RESOURCE_EXHAUSTED" in msg:
                        dead_models.add(mod)
                    last_err = e
                    time.sleep(0.5)
            if attempt == 0:
                print("   ⏳ Retrying live models in 3s...", flush=True)
                time.sleep(3)
        raise RuntimeError(f"All Gemini models failed: {last_err}")

    # PASS 1 (Checkpointed!)
    p1_ckpt = ckpt_dir / "pass1_bible.json"
    if p1_ckpt.exists():
        print("\n⏩ Pass 1/4 loaded from checkpoint!", flush=True)
        bible_json = p1_ckpt.read_text(encoding="utf-8")
    else:
        print("\n🧠 Pass 1/4: Dynamic Story Bible...", flush=True)
        bible_json, _ = call_gemini(
            f"""Analyze this Malayalam story and produce a strict, reusable Visual Story Bible for 2D anime (Animagine XL 4.0).

RULES:
- characters: Every character with uppercase token (e.g. "{{HERO}}"), lowercase name_lower, gender, age_group.
  - CRITICAL: Put ONLY immutable traits (face, hair, eyes, build) in identity_tags (NO clothes!).
  - Put default clothes in default_outfit (swapped cleanly whenever clothes change!).
- locations: Separate camera viewpoints across physical barriers (e.g. indoors vs outdoors). Mark setting_type (indoors or outdoors) accurately — NEVER label an outdoor area as an indoor "corridor" or "hallway"! Keep visual_anchor architectural only. Document the 180-degree camera rule in camera_side_rule.
- key_props: Natural English descriptions (ZERO snake_case!).
- prop_state_timeline: Exact BEFORE -> AFTER states of changing objects/outfits.
- lighting_continuity: Lighting progression across the story.

STORY:
{story_text}""",
            StoryBible, temp=0.15,
        )
        p1_ckpt.write_text(bible_json, encoding="utf-8")
    bible_obj = json.loads(bible_json)
    print(f"✅ Pass 1 ready | Locations: {[l['location_id'] for l in bible_obj['locations']]}", flush=True)

    # PASS 2 (Checkpointed!)
    p2_ckpt = ckpt_dir / "pass2_draft.json"
    if p2_ckpt.exists():
        print("\n⏩ Pass 2/4 loaded from checkpoint!", flush=True)
        current_json = p2_ckpt.read_text(encoding="utf-8")
    else:
        print(f"\n🧠 Pass 2/4: Draft Screenplay (target {target_shots} shots)...", flush=True)
        current_json, _ = call_gemini(
            f"""You are a Senior Anime Film Director writing a production screenplay for Animagine XL 4.0.
Convert the ENTIRE Malayalam story into {target_shots} crisp, cinematic single-beat shots.

STORY BIBLE:
{bible_json}

UNIVERSAL RULES:
1. ZERO OMISSIONS: Cover every dialogue and narration beat accurately from start to finish.
2. INNER MONOLOGUE -> speaker="narrator", type="narration". Only use character name when spoken OUT LOUD.
3. SFX EXACT SYNC: Match sfx (door_slam, bulbs_on, footsteps, screwdriver, wind, rain) to the EXACT shot showing that action/sound.
4. CAMERA-SIDE / 180-DEGREE RULE: Follow camera_side_rule. When viewing a character on the opposite side of a window/door/opening from the protagonist's side, set camera_side="through_opening_from_inside" (or outside) and explicitly frame through the opening in visual_prompt!
5. OUTFIT CHANGES: Whenever a character changes clothes in a shot, set outfit_override to the new clothing tags (modest, full-coverage!). Leave outfit_override empty "" when wearing default_outfit.
6. STRICT ANIMAGINE XL 4.0 visual_prompt RULES:
   - Compact Danbooru/natural English tags, STRICTLY UNDER 24 WORDS (so after merging identity + outfit + style tags, total stays <= 75 CLIP tokens!).
   - NO snake_case identifiers, NO pan left/zoom in camera-motion words, NO negations (no, not, without, unlit), NO abstract unfilmable thoughts (realizing, recalling, thinking).
   - Start with subject count (1boy, 1girl, 1man, 1woman, still life) + exact token ({{CHAR}}) when visible.
   - Prefer ONE focused character per shot across barriers (prevents face bleed & clones).
   - negative_extra: simple concrete unwanted nouns, strictly under 14 words.
7. visible_characters must match exact tokens in visual_prompt.
8. tts_text & subtitle_text: natural clean Malayalam (no [narration] or [pause] tags).

STORY:
{story_text}""",
            Screenplay, temp=0.2,
        )
        p2_ckpt.write_text(current_json, encoding="utf-8")
    print(f"✅ Pass 2 ready ({len(json.loads(current_json)['shots'])} shots)!", flush=True)

    # PASS 3 & 4 (Checkpointed per round!)
    for round_idx in range(1, critic_loops + 1):
        fix_ckpt = ckpt_dir / f"pass4_fixed_r{round_idx}.json"
        if fix_ckpt.exists():
            print(f"\n⏩ Critic/Fixer Round {round_idx} loaded from checkpoint!", flush=True)
            current_json = fix_ckpt.read_text(encoding="utf-8")
            continue

        print(f"\n🔍 Critic Loop {round_idx}/{critic_loops}...", flush=True)
        critique_json, _ = call_gemini(
            f"""You are a Strict Anime QA Director & Animagine XL 4.0 Specialist.
Mentally render EVERY shot as an actual anime frame and catch real visual defects.

STORY BIBLE:
{bible_json}

STORY:
{story_text}

SCREENPLAY:
{current_json}

CHECK RUTHLESSLY:
1. Indoors vs outdoors mismatch (e.g. calling an outside scene a "corridor" or "hallway").
2. Camera-side / 180-degree rule breaks (viewing across a window/barrier consistently from the proper side).
3. visual_prompt > 24 words (causes silent CLIP 77-token truncation after merging identity + outfit + style!).
4. Any snake_case word, pan/zoom verb, unfilmable abstract thought, or negation (no, not, without, unlit, glassless).
5. Premature prop state change, wrong character wearing an item, or missing outfit_override during clothing changes.
6. Any suggestive/revealing clothing wording — enforce modest full-coverage outfits.
7. Ambiguous SDXL polysemy traps (plane for window opening, pointing spawning swords/rods, living character token inside a printed photo frame).
8. visible_characters mismatch, inner-monologue wrongly voiced by character, or misaligned SFX.
9. Overly long/sentence-style negative_extra (keep short concrete nouns, <14 words).

Set ready_to_render=true ONLY when zero high/medium issues remain.""",
            CritiqueReport, temp=0.1,
        )
        crit = json.loads(critique_json)
        hi_med = [i for i in crit["issues"] if i["severity"] in ("high", "medium")]
        print(f"   Score: {crit['overall_score_out_of_10']}/10 | Ready: {crit['ready_to_render']} | Issues: {len(crit['issues'])} (high/med: {len(hi_med)})", flush=True)
        for iss in crit["issues"][:10]:
            print(f"   [{iss['severity'].upper():6s}] S{iss['shot_id']:02d} ({iss['defect_type']}): {iss['what_sdxl_would_draw_wrong'][:120]}", flush=True)

        if crit["ready_to_render"] or not hi_med:
            print("✅ Critic approved!", flush=True)
            break

        print(f"🔧 Fixer Round {round_idx}...", flush=True)
        current_json, mf = call_gemini(
            f"""Fix ALL flagged issues in the QA Critique Report cleanly while keeping unflagged shots intact.
Preserve exact Malayalam story coverage, sequential IDs 1..N, <24 words visual_prompt, <14 words negative_extra, zero snake_case, zero negations, zero pan/zoom words!

STORY BIBLE:
{bible_json}

CRITIQUE:
{critique_json}

SCREENPLAY:
{current_json}""",
            Screenplay, temp=0.15,
        )
        fix_ckpt.write_text(current_json, encoding="utf-8")
        print(f"   ✅ Fixer done ({mf})", flush=True)

    shots = json.loads(current_json)["shots"]
    for idx, s in enumerate(shots, 1):
        s["id"] = idx
        s["speaker"] = s["speaker"].strip().lower()
        s["subtitle_text"] = s["subtitle_text"].replace("[narration]", "").replace("[pause]", "").strip()
        s["tts_text"] = s["tts_text"].replace("[narration]", "").replace("[pause]", ",").strip()
        s["location_seed"] = seed_from_location(s["location_id"])

    shots = assign_voice_profiles(shots, bible_obj, voice_overrides)

    bible_path.write_text(json.dumps(bible_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    json_path.write_text(json.dumps(shots, ensure_ascii=False, indent=2), encoding="utf-8")
    hash_path.write_text(story_hash, encoding="utf-8")

    print(f"\n🎉 Saved {len(shots)} shots -> {json_path}", flush=True)
    print("   Speakers :", dict(Counter(s["speaker"] for s in shots)), flush=True)
    print("   Locations:", dict(Counter(s["location_id"] for s in shots)), flush=True)
    print("   SFX hits :", [f"S{s['id']:02d}:{s['sfx']}" for s in shots if s["sfx"] != "none"], flush=True)
    return bible_obj, shots
