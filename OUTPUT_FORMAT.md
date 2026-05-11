# Output Format

## Overview

Each analysis run returns a JSON result with the following structure:

```json
{
  "run_id": "abc12345",
  "case": { ... },
  "artifacts": { ... },
  "results": { ... },
  "verdict": { ... }
}
```

---

## 1. Case

```json
{
  "case_id": "UmVhbC92aWRlb18xLm1wNA",
  "video_path": "/path/to/data/Real/video_1.mp4",
  "label": "real",
  "source": "file"
}
```

- `case_id`: Base64-encoded relative path from data root.
- `label`: Ground-truth label if known (`"real"`, `"fake"`, or `null`).

---

## 2. Artifacts

```json
{
  "meta": {
    "width": 1920,
    "height": 1080,
    "duration_sec": 5.5,
    "codec": "h264",
    "frame_rate": 30.0,
    "bitrate": 5000000,
    "video_id": "...",
    "rel_path": "Real/video_1.mp4",
    "file_name": "video_1.mp4",
    "label": "real",
    "generator": null,
    "sha256": "abc123...",
    "frame_timestamps_sec": [0.0, 0.25, 0.50, ...]
  },
  "frame_count": 22
}
```

Frame count depends on duration: 4 fps for videos <= 60s, 2 fps for longer videos.

---

## 3. Results (Per-Agent)

Each active analyst returns an `AgentResult`:

```json
{
  "style": {
    "agent": "style",
    "status": "ok",
    "score_fake": 0.15,
    "confidence": 0.85,
    "evidence": [
      {
        "agent": "style",
        "type": "fft_frequency_analysis",
        "detail": "Natural frequency falloff consistent with camera capture",
        "score": 0.1
      }
    ],
    "error": null
  },
  "physics": {
    "agent": "physics",
    "status": "ok",
    "score_fake": 0.20,
    "confidence": 0.70,
    "evidence": [ ... ],
    "error": null
  },
  "spatial": { ... },
  "temporal": { ... },
  "watermark": { ... }
}
```

### Agent Descriptions

| Agent | Role | CV Sub-skills |
| --- | --- | --- |
| `style` | CG/animation vs real detection | FFT spectral analysis |
| `physics` | Physical plausibility | Optical flow, geometry stability, NSG-Lite |
| `spatial` | Frame-level spatial artifacts | ELA, patch, boundary, edge, multi-face, blur |
| `temporal` | Frame-to-frame consistency | Local phase coherence, feature point tracking |
| `watermark` | AI tool marks and logos | None (pure VLM) |

### Confidence Calibration

Each analyst's `confidence` is the weakest-link of three sub-confidences:

```text
confidence = min(confidence_clarity, confidence_agree, confidence_quality)
```

### score_fake Scale

| Range | Interpretation |
| --- | --- |
| 0.0 - 0.3 | Likely real |
| 0.3 - 0.7 | Uncertain |
| 0.7 - 1.0 | Likely fake |

---

## 4. Verdict

```json
{
  "label": "real",
  "score_fake": 0.18,
  "confidence": 0.72,
  "rationale": "Majority vote: 4/5 confident analysts vote real",
  "evidence": [ ... ]
}
```

### Judge Decision Cascade

The Judge applies a three-stage deterministic cascade:

**Stage 1 -- Strong-Evidence Override**

If any analyst has `score_fake >= 0.85` AND `confidence >= 0.6`, the verdict is immediately **FAKE**.

**Stage 2 -- Confidence-Filtered Majority Vote**

Filter analysts with `confidence >= 0.6`. Each votes fake if `score_fake >= 0.5`, otherwise real. Requires >= 2 agreeing voters forming a strict majority.

**Stage 3 -- Disagreement-Penalized Weighted Fusion**

If no majority emerges:

```text
s_w     = sum(c_a * s_a) / sum(c_a)           (confidence-weighted average)
sigma_w = sqrt(sum(c_a * (s_a - s_w)^2) / sum(c_a))  (weighted std dev)
s_final = clip(s_w - 0.15 * sigma_w, 0, 1)    (disagreement penalty)
c_final = c_bar * (1 - sigma_w)               (penalized confidence)

if s_final >= 0.5: FAKE, else: REAL
```

### Human Eyes Early-Exit

Before the main pipeline, the Human Eyes agent screens 3 key frames across 4 dimensions (spatial, watermark, physics, style). If any dimension scores >= 0.8 with confidence >= 0.8, the video is classified FAKE immediately without entering the analyst pipeline.

---

## Configuration

Thresholds can be adjusted in `src/config/*.yaml`:

```yaml
judge_dynamic:
  tau_ovr: 0.85          # Strong override score threshold
  gamma_ovr: 0.6         # Strong override confidence threshold
  gamma: 0.6             # Majority vote confidence filter
  lambda_penalty: 0.15   # Disagreement penalty coefficient
```
