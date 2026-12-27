# Malayalam Anime Engine (V2)

End-to-end automated 2D cinematic anime short film engine for Malayalam stories (built for Kaggle T4 x2 GPUs).

## Pipeline
1. Director (engine/director.py): 4-pass Actor-Critic Gemini Director -> story_bible.json + full_story_ai.json
2. Audio (engine/audio.py): Mozhi-TTS v4.1 (isolated Python 3.11 env) + role-based DSP (youth_male +1.5st, -16 LUFS) + 100% Halal procedural Foley SFX
3. Visuals (engine/visuals.py): Dual-GPU animagine-xl-4.0 with identity/outfit separation, camera-side anchoring, strict <= 75 CLIP tokens (POS & NEG), Halal modesty core, and QA storyboard grid
4. Composer (engine/composer.py): OpenCV procedural dust/glow/camera ease FX + FFmpeg libass HarfBuzz (Manjari) Malayalam subtitles + SFX mixer (amix=normalize=0)

## Quick Start (Kaggle)

    git clone https://github.com/AS-INVENTIONS/malayalam-anime-engine.git
    cd malayalam-anime-engine
    python run_engine.py --story stories/ep01_alan.txt --episode ep01_alan --config config/ep01_alan.json --target-shots 45-60

## Partial Re-Render

    python run_engine.py --story stories/ep01_alan.txt --episode ep01_alan --config config/ep01_alan.json --only visuals,compose --shots 5,14,17

## Zero-Overfitting Test

    python run_engine.py --story stories/test_generalization.txt --episode test_gen --only director --target-shots 6-10
