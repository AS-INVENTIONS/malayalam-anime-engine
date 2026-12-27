"""Module 1: Universal 4-Pass Actor-Critic AI Director (v2.6: 150s Timeout, No-Lite, Story-Driven Framing)."""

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

PIPELINE_VERSION = "v2.6_nolit_150s"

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
    is_pro = 0 if "pro" in n else 1
    is_flash = 0 if "flash" in n else 1
    m = re.search(r"gemini-(\d+)(?:\.(\d+))?", n)
    ver = -(float(f"{m.group(1)}.{m.group(2) or 0}")) if m else 0
    return (is_pro, ver, is_flash, name)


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
    cultural_setting: str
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
    char_meta = {c["name_lower"].strip("{} ").lower(): c for c in bible.get("characters", [])}

    for s in shots:
        spk = s["speaker"].strip("{} ").lower()
        s["speaker"] = spk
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

    ckpt_hash_p = ckpt_dir / "hash.txt"
    if force or (not ckpt_hash_p.exists()) or (ckpt_hash_p.read_text(encoding="utf-8").strip() != story_hash):
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_hash_p.write_text(story_hash, encoding="utf-8")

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
    print(f"🧠 Director Strong Models (150s timeout, No-Lite): {models[:10]}", flush=True)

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
        raise RuntimeError(f"All strong Gemini models failed: {last_err}")

    # PASS 1
    p1_ckpt = ckpt_dir / "pass1_bible.json"
    if p1_ckpt.exists():
        print("\n⏩ Pass 1/4 loaded from checkpoint!", flush=True)
        bible_json = p1_ckpt.read_text(encoding="utf-8")
    else:
        print("\n🧠 Pass 1/4: Dynamic Story Bible...", flush=True)
        bible_json, _ = call_gemini(
            f"""Analyze this Malayalam story and produce a strict, reusable Visual Story Bible for 2D anime (Animagine XL 4.0).

RULES:
- cultural_setting: Identify the realistic setting/culture (e.g. South Indian / Kerala village vs modern workshop/lab) so outfits and architecture match authentically (avoid Japanese kimonos unless the story is Japanese!).
- characters: Every character with uppercase token (e.g. "{{HERO}}"), plain lowercase name_lower WITHOUT curly braces (e.g. "hero", NOT "{{hero}}"), gender, age_group.
  - CRITICAL: Put ONLY immutable traits (face, hair, eyes, build) in identity_tags (NO clothes! <= 10 words).
  - Put culturally accurate, modest default clothes in default_outfit (<= 6 words).
- locations: Separate camera viewpoints across physical barriers (indoors vs outdoors). Mark setting_type (indoors or outdoors) accurately — NEVER label an outdoor area as an indoor "corridor" or "hallway"! Keep visual_anchor concise & architectural. Document the 180-degree camera rule in camera_side_rule.
- key_props: Natural English descriptions (ZERO snake_case!).
- prop_state_timeline: Exact BEFORE -> AFTER states of changing objects/outfits.
- lighting_continuity: Lighting progression across the story.

STORY:
{story_text}""",
            StoryBible, temp=0.15,
        )
        p1_ckpt.write_text(bible_json, encoding="utf-8")
    bible_obj = json.loads(bible_json)
    print(f"✅ Pass 1 ready | Setting: {bible_obj.get('cultural_setting')} | Locations: {[l['location_id'] for l in bible_obj['locations']]}", flush=True)

    # PASS 2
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
2. SPEAKER FORMAT: speaker MUST be plain lowercase "narrator" or character name_lower WITHOUT curly braces (e.g. "alan", NOT "{{alan}}"). INNER MONOLOGUE ("മനസ്സിൽ പറഞ്ഞുകൊണ്ട്" / silent thoughts) -> speaker="narrator", type="narration".
3. SFX CONTINUITY & SYNC: Match sfx to exact actions, AND keep ongoing ambient SFX (rain, wind) active across continuous scenes without abrupt mid-scene silent drops.
4. STORY-DRIVEN FRAMING (Shot Scale Follows Beat): Choose framing strictly from what the beat needs — wide shots for arrivals/weather/atmosphere, medium/cowboy shots whenever physical posture, gestures, or key props (cups, drawers, tools, handed items) are part of the beat, and reserve close-ups ONLY for intense facial emotion or small object details (never default to tight headshots on prop/action beats!).
5. CAMERA-SIDE / 180-DEGREE RULE: Follow camera_side_rule strictly. When viewing a character on the opposite side of a window/door/opening, set camera_side="through_opening_from_inside" (or outside) and explicitly frame through the opening in visual_prompt!
6. OUTFIT CHANGES: Set outfit_override ONLY when clothes actually change (clothing tags ONLY — NEVER put 1girl/1boy/{{TOKEN}} inside outfit_override! Modest full-coverage outfits only!). Leave outfit_override empty "" when wearing default_outfit.
7. PROP STATE DISCIPLINE: Follow prop_state_timeline strictly — never show an object glowing or worn BEFORE the exact story line where that happens!
8. STRICT ANIMAGINE XL 4.0 visual_prompt RULES:
   - Compact Danbooru tags, STRICTLY UNDER 24 WORDS (so after merging identity + outfit + style, total stays <= 75 CLIP tokens!).
   - Match mood/genre (use "gentle warm smile, calm, slice of life" on peaceful scenes).
   - NO snake_case identifiers, NO pan left/zoom in words, NO negations (no, not, without, unlit), NO abstract unfilmable thoughts.
   - Start with subject count (1boy, 1girl, 1man, 1woman, still life) + exact token ({{CHAR}}) when visible.
   - negative_extra: simple concrete unwanted nouns (<14 words).
9. visible_characters must match exact tokens in visual_prompt.
10. tts_text & subtitle_text: natural clean Malayalam (no [narration] or [pause] tags).

STORY:
{story_text}""",
            Screenplay, temp=0.2,
        )
        p2_ckpt.write_text(current_json, encoding="utf-8")
    print(f"✅ Pass 2 ready ({len(json.loads(current_json)['shots'])} shots)!", flush=True)

    # PASS 3 & 4
    for round_idx in range(1, critic_loops + 1):
        fix_ckpt = ckpt_dir / f"pass4_fixed_r{round_idx}.json"
        if fix_ckpt.exists():
            print(f"\n⏩ Critic/Fixer Round {round_idx} loaded from checkpoint!", flush=True)
            current_json = fix_ckpt.read_text(encoding="utf-8")
            continue

        print(f"\n🔍 Critic Loop {round_idx}/{critic_loops}...", flush=True)
        critique_json, _ = call_gemini(
            f"""You are a Strict Anime QA Director & Animagine XL 4.0 Specialist.
Mentally render EVERY shot as an actual anime frame and catch real visual, framing, mood, and audio defects.

STORY BIBLE:
{bible_json}

STORY:
{story_text}

SCREENPLAY:
{current_json}

CHECK RUTHLESSLY:
1. Wrong shot scale for the beat (e.g. a tight face close-up that crops out important actions, hand props, or setting described in the story line).
2. Mood/genre clash (e.g. fierce action lines/angry face during a gentle calm scene, or wrong cultural clothing).
3. Indoors vs outdoors mismatch (e.g. calling an outside scene a "corridor" or "hallway").
4. Camera-side / 180-degree rule breaks across openings/barriers.
5. visual_prompt > 24 words (causes silent CLIP 77-token truncation!).
6. Any snake_case word, pan/zoom verb, unfilmable abstract thought, or negation (no, not, without, unlit, glassless).
7. Premature prop state change, wrong character wearing an item, or malformed outfit_override containing 1girl/1boy/{{CHAR}}.
8. Any suggestive/revealing clothing wording — enforce modest full-coverage outfits.
9. Ambiguous SDXL polysemy traps (plane for window opening, pointing spawning swords/rods, living character token inside a printed photo frame).
10. visible_characters mismatch, inner-monologue wrongly voiced by character, speaker having curly braces, or ambient SFX dropping out mid-scene.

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
Preserve exact Malayalam story coverage, sequential IDs 1..N, plain lowercase speaker without braces, <24 words visual_prompt, <14 words negative_extra, zero snake_case, zero negations, zero pan/zoom words, and story-appropriate shot scale!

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
        s["speaker"] = s["speaker"].strip("{} ").lower()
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
