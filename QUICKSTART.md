# Quick Start: FOVEA Video Forensics

## Analyze Your Own Videos

### Step 1: Place Video Files

**Option A: Use the data directory (recommended)**

```bash
cp /path/to/your/video.mp4 data/Real/your_video.mp4
# or
cp /path/to/your/video.mp4 data/Fake/your_video.mp4
# or any subdirectory
cp /path/to/your/video.mp4 data/my_category/your_video.mp4
```

**Option B: Use an absolute path**

```bash
python -m src.main /path/to/your/video.mp4
```

### Step 2: Convert (Required First)

```bash
python src/convert.py --label all
# or limit for testing
python src/convert.py --label all --limit 5
```

This extracts frames and metadata into `cache/evidence/`. Frame sampling:

- Videos <= 60s: 4 fps
- Videos > 60s: 2 fps

### Step 3: Run Analysis

```bash
python src/main.py --label Real/your_video.mp4
# or JSON output
python src/main.py --label Real/your_video.mp4 --json
```

The system will:

- Run Human Eyes early-exit screening (3 key frames, 4 dimensions)
- Route to relevant analysts via Planner
- Execute Style / Physics / Spatial / Temporal / Watermark analysts in parallel
- Fuse evidence through the Judge's three-stage cascade
- Output a verdict with grounded evidence chain

---

## Batch Analysis

```bash
# All videos
python src/main.py --label all

# Specific category
python src/main.py --label Fake

# With a specific config
python src/main.py --label all --config cd.yaml

# Statistics after batch run
python src/statistics.py
```

---

## Environment Setup

**System dependency**: FFmpeg

```bash
# macOS
brew install ffmpeg
# Ubuntu
sudo apt-get install -y ffmpeg
```

**Python** (>= 3.10, recommended 3.11+):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**API Key**: Copy `env.example` to `.env` and set the key matching your `llm.provider` in `src/config/config.yaml`.

---

## Troubleshooting

- **Module not found**: Run commands from the project root directory.
- **FFmpeg error**: Verify with `ffmpeg -version`.
- **Evidence cache not found**: Run `python src/convert.py --label all` first.
- **API Key missing**: Check `.env` matches your config's `llm.provider`.
