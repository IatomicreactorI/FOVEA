# FOVEA: Forensic Open-generator Video Evidence Acquisition

A training-free neuro-symbolic multi-agent framework for AI-generated video detection, built on **LangGraph**. FOVEA coordinates Vision-Language Models (VLMs) with classical computer vision algorithms to perform forensic reasoning, producing a verdict alongside a grounded evidence chain.

---

## Architecture Overview

```text
Input Video
    |
[Evidence Extraction & Caching]  -- FFmpeg frame extraction + metadata
    |
[Human Eyes Agent]  -- 3 key frames x 4 dimensions early-exit screening
    |  (spatial / watermark / physics / style)
    |  Any dimension score >= 0.8 AND confidence >= 0.8 -> FAKE early-exit
    |
[Planner Agent]  -- VLM content-conditioned routing, selects downstream analysts
    |
[5 Specialist Analysts]  -- Parallel execution, neuro-symbolic protocol
    |  Style    -> FFT spectral analysis
    |  Physics  -> Optical flow / Geometry stability / NSG-Lite
    |  Spatial  -> ELA / Patch / Boundary / Edge / Multi-face / Blur
    |  Temporal -> Local Phase Coherence / Feature point tracking
    |  Watermark -> Pure VLM text/logo recognition
    |
[Judge Agent]  -- Three-stage decision cascade
    |  Stage 1: Strong-evidence override (score >= 0.85 AND confidence >= 0.6)
    |  Stage 2: Confidence-filtered majority vote (score >= 0.5, need >= 2 AND strict majority)
    |  Stage 3: Disagreement-penalized weighted fusion (lambda = 0.15)
    |
[Verdict + Evidence Chain]
```

### Confidence Calibration

Each analyst outputs three sub-confidences with weakest-link calibration:

- **clarity**: Evidence clarity
- **agree**: VLM-CV agreement
- **quality**: Video quality (occlusion / blur / compression)

`confidence = min(clarity, agree, quality)`

---

## Quick Start

### 1. System Dependencies

Requires **FFmpeg / ffprobe**:

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y ffmpeg

# Windows (scoop)
scoop install ffmpeg
```

### 2. Python Environment

Recommended **Python 3.11+** (minimum 3.10).

```bash
cd Viagent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

### 3. Environment Variables

Copy the example and fill in your API key (**never commit real keys**):

```bash
cp env.example .env
```

| Variable | Description |
| --- | --- |
| `DB_PATH` | SQLite path, default `DB/database.db` |
| LLM API Key | Set the key matching your `llm.provider` |

The `llm.provider` field in `src/config/config.yaml` determines which key is needed:

| `llm.provider` | Environment Variable | Description |
| --- | --- | --- |
| `openai` | `OPENAI_API_KEY` | OpenAI direct |
| `deepseek` | `DEEPSEEK_API_KEY` | DeepSeek |
| `kimi` | `KIMI_API_KEY` | Moonshot |
| `yizhan` | `YIZHAN_API_KEY` | Yi-Zhan proxy (default) |
| `alibaba` | `QWEN_API_KEY` | Qwen / DashScope |
| `aihubmix` | `AIHUBMIX_API_KEY` | AIHubMix |

### 4. Prepare Video Data

Place videos under the `data/` directory (recursive scan):

```text
data/
  Real/          # Authentic videos
    msrvtt_001.mp4
  Fake/          # AI-generated videos
    Sora/
      sora_001.mp4
    WildScrape/
      wild_001.mp4
```

Custom paths:

```bash
export DATA_ROOT=/path/to/your_videos
export CACHE_ROOT=/path/to/cache
```

### 5. Convert (Frame Extraction, Required)

Evidence extraction must be done before analysis:

```bash
python src/convert.py --label all
python src/convert.py --label all --limit 5   # test run
```

### 6. Analyze

```bash
# Single video
python src/main.py --label Real/your_video.mp4

# An entire category
python src/main.py --label Real

# All videos
python src/main.py --label all

# Specify config (filename under src/config/)
python src/main.py --label all --config cd.yaml

# JSON output
python src/main.py --label Real/your_video.mp4 --json
```

### 7. Statistics

```bash
python src/statistics.py
python src/statistics.py --config cd.yaml
python src/statistics.py --list-experiments
```

---

## Configuration

All configs are in `src/config/`:

| File | VLM Model | Purpose |
| --- | --- | --- |
| `config.yaml` | Claude Sonnet 4.6 | Default dev config |
| `cd.yaml` | Claude Opus 4.6 | Main experiments (paper Table 1-2) |
| `gt.yaml` | GPT-5.2 | Comparison / ablation |
| `gm.yaml` | Gemini 3.1 Pro | Comparison |

### Key Parameters

```yaml
# Multi-agent workflow
human_eyes_enabled: true        # Human Eyes early-exit screening
planner_mode: true              # Planner content-conditioned routing
enable_skills: true             # CV sub-skills (false = VLM-only)
workflow_analysts:              # Active analyst agents
  - style
  - physics
  - spatial
  - temporal
  - watermark

# Judge three-stage cascade
judge_dynamic:
  enabled: true
  tau_ovr: 0.85                 # Strong override score threshold
  gamma_ovr: 0.6                # Strong override confidence threshold
  gamma: 0.6                    # Majority vote confidence filter
  lambda_penalty: 0.15          # Disagreement penalty coefficient

# LLM
llm:
  provider: yizhan
  model: claude-opus-4-6
  temperature: 0                # Deterministic inference
  max_images: 40                # Max frames per LLM call
```

---

## Project Structure

```text
src/
  main.py                 # CLI entry point
  convert.py              # Batch video conversion
  statistics.py           # Experiment statistics
  pipeline/
    analyze.py            # Analysis entry point
    evidence.py           # Evidence extraction & caching
  agents/
    human_eyes.py          # 4-dimension early-exit screening
    planner.py             # Content-conditioned routing
    judge.py               # Three-stage decision fusion
    analysts/
      style.py             # Style / source-type analysis
      physics.py           # Physical plausibility analysis
      spatial.py           # Spatial artifact detection
      temporal.py          # Temporal consistency analysis
      watermark.py         # Watermark / tool-mark detection
    routing/               # VLM sub-skill routing
  skill/                   # CV sub-skill implementations
    style/fft_analysis.py
    physics/optical_flow.py
    physics/geometry_stability_check.py
    physics/nsg_lite_video_analyzer.py
    spatial/ela.py, patch_anomaly.py, ...
    temporal/local_phase_coherence.py, feature_stability_check.py
  graph/
    workflow.py            # LangGraph workflow orchestration
    schema.py              # Data structure definitions
  llm/
    inference.py           # LLM calls (structured output)
    prompt.py              # All agent prompts
    client.py              # Multi-provider adapter
  config/                  # Experiment config YAMLs
  database/                # SQLite persistence
  util/                    # Utility functions
```

---

## Frame Sampling Strategy

| Video Duration | Sampling Rate |
| --- | --- |
| <= 60 seconds | 4 fps |
| > 60 seconds | 2 fps |

Human Eyes uses 3 key frames (first, middle, last). Analysts use all uniformly sampled frames, capped at 40 frames per LLM call.

---

## FAQ

**Q: "Evidence cache not found" error?**
Run the conversion step first (`python src/convert.py --label all`) and ensure `CACHE_ROOT` is consistent.

**Q: "API Key not found" error?**
Verify `.env` matches the `llm.provider` in your config. Run commands from the project root so `.env` is loaded.

**Q: Videos are skipped during batch runs?**
Completed analyses under the same `experiment_name` are skipped. Use a different config file or clear experiment data to rerun.

**Q: How to run ablation experiments?**
Remove analysts from the `workflow_analysts` list, or set `enable_skills: false` to disable CV sub-skills (VLM-only mode).

---

## License

[TBD]
