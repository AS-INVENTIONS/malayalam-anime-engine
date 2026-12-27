"""Module 1: Universal 4-Pass Actor-Critic AI Director (v2.7: Malayalam Q&A, Spatial Blocking, Short TTS Beats)."""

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

PIPELINE_VERSION = "v2.8_stream_think"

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


class ClarificationQuestion(BaseModel):
    id: int
    topic: str
    question_ml: str
    default_answer_ml: str


class ClarificationList(BaseModel):
    questions: list[ClarificationQuestion]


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
    camera_pov: Literal[
        "wide_establishing",
        "character_pov_looking_in",
        "reverse_angle_character_facing_cam",
        "over_shoulder",
        "profile_view",
        "detail_macro",
    ]
    subject_facing: Literal[
        "facing_camera",
        "facing_away_from_camera",
        "facing_left",
        "facing_right",
        "none",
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
    ask_user: bool = False,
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
        http_opts = types.HttpOptions(timeout=300_000, retry_options=types.HttpRetryOptions(attempts=1))
    except Exception:
        http_opts = types.HttpOptions(timeout=300_000)

    client = genai.Client(api_key=get_gemini_api_key(), http_options=http_opts)
    avail = [
        m.name.replace("models/", "")
        for m in client.models.list()
        if "gemini" in m.name.lower()
        and not any(tok in m.name.lower() for tok in BAD_MODEL_TOKENS)
    ]
    models = sorted(avail, key=_rank_model)
    dead_models: set[str] = set()
    print(f"🧠 Director Strong Models (300s stream-think, No-Lite): {models[:10]}", flush=True)

    def call_gemini(prompt_text: str, schema_class, temp: float = 0.2) -> tuple[str, str]:
        last_err = None
        for attempt in range(2):
            for mod in models:
                if mod in dead_models:
                    continue
                for use_think in (True, False):
                    t0 = time.time()
                    try:
                        print(f"   👉 Streaming {mod} (think={use_think})...", flush=True)
                        cfg_kwargs = dict(
                            response_mime_type="application/json",
                            response_schema=schema_class,
                            temperature=temp,
                            max_output_tokens=65536,
                        )
                        if use_think:
                            cfg_kwargs["thinking_config"] = types.ThinkingConfig(include_thoughts=True)

                        stream = client.models.generate_content_stream(
                            model=mod,
                            contents=prompt_text,
                            config=types.GenerateContentConfig(**cfg_kwargs),
                        )
                        thought_chars, ans_parts = 0, []
                        last_beat = t0
                        started_ans = False

                        for chunk in stream:
                            cands = getattr(chunk, "candidates", None) or []
                            if not cands or not getattr(cands[0], "content", None):
                                continue
                            for part in getattr(cands[0].content, "parts", None) or []:
                                pt = getattr(part, "text", None)
                                if not pt:
                                    continue
                                if getattr(part, "thought", False):
                                    thought_chars += len(pt)
                                    if time.time() - last_beat >= 3.0:
                                        snippet = pt.strip().replace("\n", " ")[:70]
                                        print(f"      💭 Thinking ({thought_chars} chars, {time.time()-t0:.0f}s): {snippet}...", flush=True)
                                        last_beat = time.time()
                                else:
                                    if not started_ans:
                                        print(f"      📝 Thought done ({thought_chars} chars in {time.time()-t0:.1f}s) -> streaming JSON...", flush=True)
                                        started_ans = True
                                        last_beat = time.time()
                                    ans_parts.append(pt)
                                    if time.time() - last_beat >= 4.0:
                                        cur_len = sum(len(x) for x in ans_parts)
                                        print(f"      ⏳ JSON streaming ({cur_len} chars, {time.time()-t0:.0f}s)...", flush=True)
                                        last_beat = time.time()

                        full_txt = "".join(ans_parts).strip()
                        json.loads(full_txt)  # verify valid complete JSON
                        print(f"      ✓ {mod} finished in {time.time()-t0:.1f}s (thought={thought_chars}c, json={len(full_txt)}c)", flush=True)
                        return full_txt, mod
                    except Exception as e:
                        msg = str(e)
                        if use_think and ("thinking" in msg.lower() or "400" in msg or "INVALID_ARGUMENT" in msg):
                            print(f"      ℹ️ {mod} doesn't support include_thoughts, retrying without...", flush=True)
                            continue
                        print(f"   ⚠️ {mod} failed after {time.time()-t0:.1f}s ({type(e).__name__}: {msg[:100]})", flush=True)
                        if "404" in msg or "429" in msg or "NOT_FOUND" in msg or "RESOURCE_EXHAUSTED" in msg:
                            dead_models.add(mod)
                        last_err = e
                        time.sleep(0.5)
                        break
            if attempt == 0:
                print("   ⏳ Retrying live models in 3s...", flush=True)
                time.sleep(3)
        raise RuntimeError(f"All strong Gemini models failed: {last_err}")

    # PASS 1: Story Bible
    p1_ckpt = ckpt_dir / "pass1_bible.json"
    if p1_ckpt.exists():
        print("\n⏩ Pass 1 loaded from checkpoint!", flush=True)
        bible_json = p1_ckpt.read_text(encoding="utf-8")
    else:
        print("\n🧠 Pass 1: Dynamic Story Bible...", flush=True)
        bible_json, _ = call_gemini(
            f"""Analyze this Malayalam story and produce a strict, reusable Visual Story Bible for 2D anime (Animagine XL 4.0).

RULES:
- cultural_setting: Identify the realistic setting/culture (e.g. South Indian / Kerala household or village) so outfits and architecture match authentically.
- characters: Every character with uppercase token (e.g. "{{HERO}}"), plain lowercase name_lower WITHOUT braces, gender, age_group.
  - identity_tags: ONLY immutable traits (face, hair, eyes, build <= 8 words, NO clothes!).
  - default_outfit: Culturally accurate, modest clothes (<= 6 words).
- locations: Separate indoors vs outdoors viewpoints clearly. Keep visual_anchor concise & architectural. Document 180-degree blocking in camera_side_rule.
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

    # PASS 1.5: Interactive Malayalam Q&A Clarification Module
    ans_ckpt = ckpt_dir / "pass1_5_decisions.json"
    decisions_text = ""
    if ans_ckpt.exists():
        print("\n⏩ Director Clarification Answers loaded from checkpoint!", flush=True)
        decisions_text = ans_ckpt.read_text(encoding="utf-8")
    elif ask_user:
        print("\n🤔 Pass 1.5: Checking story ambiguities to ask Director (Malayalam)...", flush=True)
        q_json, _ = call_gemini(
            f"""You are an AI Film Director preparing to block and visualize this Malayalam story.
Identify ONLY 3 to 5 genuinely ambiguous visual/spatial/prop/outfit details where guessing wrong could ruin continuity (for example: whether a character stands outside looking INTO a doorway from behind vs inside, exact look of a special object BEFORE vs AFTER activation, how worn gear combines with modest everyday clothes, lighting state when doors shut).
Write each question clearly in simple conversational Malayalam (`question_ml`), plus a smart `default_answer_ml`.

STORY BIBLE:
{bible_json}

STORY:
{story_text}""",
            ClarificationList, temp=0.2,
        )
        q_list = json.loads(q_json).get("questions", [])
        qa_pairs = []
        if q_list:
            print("\n" + "=" * 72, flush=True)
            print("🎬 DIRECTOR Q&A (ഉത്തരം മലയാളത്തിലോ Manglish-ലോ നൽകാം; Enter അടിച്ചാൽ Default എടുക്കും):", flush=True)
            print("=" * 72, flush=True)
            for q in q_list:
                print(f"\n❓ Q{q['id']} [{q['topic']}]: {q['question_ml']}", flush=True)
                print(f"   💡 Default: {q['default_answer_ml']}", flush=True)
                ans = input("👉 നിങ്ങളുടെ ഉത്തരം: ").strip()
                final_ans = ans if ans else q["default_answer_ml"]
                qa_pairs.append({"topic": q["topic"], "question": q["question_ml"], "decision": final_ans})
            decisions_text = json.dumps(qa_pairs, ensure_ascii=False, indent=2)
            ans_ckpt.write_text(decisions_text, encoding="utf-8")
            bible_obj["director_decisions"] = qa_pairs
            p1_ckpt.write_text(json.dumps(bible_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            print("\n✅ നിങ്ങളുടെ തീരുമാനങ്ങൾ Story Bible-ൽ Lock ചെയ്തു!\n", flush=True)

    decisions_block = f"\nHUMAN DIRECTOR DECISIONS (MUST OBEY STRICTLY):\n{decisions_text}\n" if decisions_text else ""

    # PASS 2: Draft Screenplay
    p2_ckpt = ckpt_dir / "pass2_draft.json"
    if p2_ckpt.exists():
        print("\n⏩ Pass 2 loaded from checkpoint!", flush=True)
        current_json = p2_ckpt.read_text(encoding="utf-8")
    else:
        print("⏸️ Cooling down 10s (rate-limit safety)...", flush=True); time.sleep(10)
        print(f"\n🧠 Pass 2: Draft Screenplay (target {target_shots} shots)...", flush=True)
        current_json, _ = call_gemini(
            f"""You are a Senior Anime Film Director writing a production screenplay for Animagine XL 4.0.
Convert the ENTIRE Malayalam story into {target_shots} crisp, cinematic shots.

STORY BIBLE:
{bible_json}
{decisions_block}

UNIVERSAL RULES:
1. ZERO OMISSIONS & SHORT AUDIO BEATS: Cover every sentence from start to finish, keeping MAX 1 to 2 SHORT Malayalam sentences per shot in tts_text/subtitle_text! NEVER jam 3-4 sentences into one shot (long paragraphs make TTS sound choppy/robotic and freeze visuals too long!).
2. SPEAKER FORMAT: Plain lowercase "narrator" or character name_lower WITHOUT braces. Inner silent thoughts ("മനസ്സിൽ പറഞ്ഞുകൊണ്ട്") -> speaker="narrator", type="narration".
3. SPATIAL BLOCKING & CAMERA POV (CRITICAL!):
   - Always set camera_pov and subject_facing faithfully to physical blocking!
   - When a character gazes into a newly opened doorway or room -> subject_facing="facing_away_from_camera" (from behind looking inward!), followed on the next beat by character_pov_looking_in!
   - When a door slams shut behind a character -> reverse_angle_character_facing_cam, subject_facing="facing_camera", heavy closed door directly behind them!
   - Put camera_pov and facing direction FIRST in visual_prompt (e.g., "from behind, looking into open doorway" or "closed metal door behind, startled face looking forward").
4. STORY-DRIVEN FRAMING: Wide shots for arrivals/environments, medium shots whenever gestures or hand/table props matter, close-ups ONLY for emotional peaks or small object details.
5. OUTFIT CHANGES: Set outfit_override ONLY when clothes change — and replace conflicting clothes cleanly (e.g., modest full-coverage glowing suit alone, NOT "suit over churidar" which cancels the suit!).
6. PROP STATE & POLYSEMY SAFETY: Strictly follow prop_state_timeline! NEVER write genre buzzwords like "stealth suit" when an object is still an unlit folded dark cloth bundle (SDXL turns "stealth suit" into someone WEARING a bodysuit!).
7. ANIMAGINE XL 4.0 visual_prompt RULES:
   - Order: [subject count, camera angle/facing, primary action & prop, {{CHAR}}, background/lighting]. Keep action/prop near the START!
   - Compact Danbooru tags, <= 26 words, ZERO snake_case, ZERO pan/zoom motion words, ZERO negations (no, not, without, unlit).
   - negative_extra: concrete unwanted nouns (<14 words).
8. visible_characters must match exact tokens in visual_prompt.
9. SFX CONTINUITY: Keep ongoing ambient SFX (rain, wind) continuous across scene beats; align door_slam, bulbs_on, screwdriver cleanly.

STORY:
{story_text}""",
            Screenplay, temp=0.2,
        )
        p2_ckpt.write_text(current_json, encoding="utf-8")
    print(f"✅ Pass 2 ready ({len(json.loads(current_json)['shots'])} shots)!", flush=True)

    # PASS 3 & 4: Critic & Fixer
    for round_idx in range(1, critic_loops + 1):
        fix_ckpt = ckpt_dir / f"pass4_fixed_r{round_idx}.json"
        if fix_ckpt.exists():
            print(f"\n⏩ Critic/Fixer Round {round_idx} loaded from checkpoint!", flush=True)
            current_json = fix_ckpt.read_text(encoding="utf-8")
            continue

        print("⏸️ Cooling down 10s (rate-limit safety)...", flush=True); time.sleep(10)
        print(f"\n🔍 Critic Loop {round_idx}/{critic_loops}...", flush=True)
        critique_json, _ = call_gemini(
            f"""You are a Strict Anime QA Director & Animagine XL 4.0 Specialist.
Audit EVERY shot against Story Bible, Human Director Decisions, Spatial Blocking, and Audio Pacing.

STORY BIBLE:
{bible_json}
{decisions_block}
STORY:
{story_text}

SCREENPLAY:
{current_json}

CHECK RUTHLESSLY:
1. SPATIAL FACING & POV ERRORS: Does subject_facing / visual_prompt make the character face the WRONG direction (e.g. facing camera with open door behind instead of from behind looking INTO open doorway; or missing closed door behind when door slams)?
2. LONG CHOPPY TTS BEATS: Any shot with >2 sentences or >22 words in tts_text (causes robotic TTS & desync — split it!).
3. CONFLICTING OUTFITS / BUZZWORD TRAPS: Calling an unlit folded cloth "stealth suit" (forces worn suit on character!), or mixing "suit over churidar" in outfit_override.
4. Wrong shot scale cropping out key props/drawers/photos/tools, or indoors/outdoors mismatch.
5. Any snake_case word, pan/zoom verb, unfilmable abstract thought, or negation (no, not, without, unlit).
6. Premature lighting/glow before bulbs/gear activate, suggestive/revealing outfits, curly-braced speakers, or inner monologue voiced by character.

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

        print("⏸️ Cooling down 10s (rate-limit safety)...", flush=True); time.sleep(10)
        print(f"🔧 Fixer Round {round_idx}...", flush=True)
        current_json, mf = call_gemini(
            f"""Fix ALL flagged issues in the QA Critique Report cleanly while keeping unflagged shots intact.
Preserve exact Malayalam story coverage, sequential IDs 1..N, max 1-2 short sentences per tts_text, exact subject_facing & camera_pov, plain lowercase speaker without braces, action/prop near start of visual_prompt, zero snake_case, zero negations, zero pan/zoom words!

STORY BIBLE:
{bible_json}
{decisions_block}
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
