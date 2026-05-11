# FOVEA: Forensic Open-generator Video Evidence Acquisition

基于 **LangGraph** 的训练无关神经符号多智能体视频真伪检测框架。通过协调 VLM（视觉语言模型）与经典计算机视觉算法，对 AI 生成视频进行取证推理，输出判定及证据链。

---

## 架构概览

```
Input Video
    |
[Evidence Extraction & Caching]  -- FFmpeg 抽帧 + 元数据
    |
[Human Eyes Agent]  -- 3 关键帧 x 4 维度早退筛查
    |  (spatial / watermark / physics / style)
    |  任一维度 score >= 0.8 且 confidence >= 0.8 -> 直接判 FAKE
    |
[Planner Agent]  -- VLM 内容感知路由，选择下游分析师
    |
[5 Specialist Analysts]  -- 并行执行，神经符号协议
    |  Style    -> FFT 频域分析
    |  Physics  -> 光流 / 几何稳定性 / NSG-Lite
    |  Spatial  -> ELA / Patch / 边界 / 边缘 / 多人脸 / 模糊
    |  Temporal -> 局部相位相干 / 特征点追踪
    |  Watermark -> 纯 VLM 文字/Logo 识别
    |
[Judge Agent]  -- 三阶段决策级联
    |  Stage 1: 强证据覆盖 (score >= 0.85 且 confidence >= 0.6)
    |  Stage 2: 置信度过滤多数投票 (score >= 0.5, 需 >= 2 票 + 严格多数)
    |  Stage 3: 分歧惩罚加权融合 (lambda = 0.15)
    |
[Verdict + Evidence Chain]
```

### 置信度校准

每个分析师输出三重子置信度，取最弱环校准：
- **clarity**: 证据清晰度
- **agree**: VLM-CV 一致性
- **quality**: 视频质量（遮挡/模糊/压缩）

`confidence = min(clarity, agree, quality)`

---

## 快速开始

### 1. 系统依赖

需要 **FFmpeg / ffprobe**：

```bash
# macOS
brew install ffmpeg

# Ubuntu / Debian
sudo apt-get update && sudo apt-get install -y ffmpeg

# Windows (scoop)
scoop install ffmpeg
```

### 2. Python 环境

推荐 **Python 3.11+**（至少 3.10）。

```bash
cd Viagent
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -U pip
pip install -r requirements.txt
```

### 3. 环境变量

复制示例并填入你的 API Key（**不要提交真实密钥**）：

```bash
cp env.example .env
```

| 变量 | 说明 |
|------|------|
| `DB_PATH` | SQLite 路径，默认 `DB/database.db` |
| LLM API Key | 根据 `llm.provider` 配置对应密钥 |

`src/config/config.yaml` 中的 `llm.provider` 决定需要哪个密钥：

| `llm.provider` | 环境变量 | 说明 |
|----------------|----------|------|
| `openai` | `OPENAI_API_KEY` | OpenAI 直连 |
| `deepseek` | `DEEPSEEK_API_KEY` | DeepSeek |
| `kimi` | `KIMI_API_KEY` | Moonshot |
| `yizhan` | `YIZHAN_API_KEY` | Yi-Zhan 代理（默认） |
| `alibaba` | `QWEN_API_KEY` | 通义千问 |
| `aihubmix` | `AIHUBMIX_API_KEY` | AIHubMix |

### 4. 准备视频数据

将视频放入 `data/` 目录（会递归扫描）：

```
data/
  Real/          # 真实视频
    msrvtt_001.mp4
  Fake/          # AI 生成视频
    Sora/
      sora_001.mp4
    WildScrape/
      wild_001.mp4
```

自定义路径：

```bash
export DATA_ROOT=/path/to/your_videos
export CACHE_ROOT=/path/to/cache
```

### 5. 转换（抽帧，必需）

分析前必须先完成证据抽取：

```bash
python src/convert.py --label all
python src/convert.py --label all --limit 5   # 测试
```

### 6. 分析

```bash
# 单个视频
python src/main.py --label Real/your_video.mp4

# 某一类目录
python src/main.py --label Real

# 全部
python src/main.py --label all

# 指定配置（对应 src/config/ 下的 yaml）
python src/main.py --label all --config cd.yaml

# JSON 输出
python src/main.py --label Real/your_video.mp4 --json
```

### 7. 统计

```bash
python src/statistics.py
python src/statistics.py --config cd.yaml
python src/statistics.py --list-experiments
```

---

## 配置文件

所有配置在 `src/config/` 目录下：

| 文件 | VLM 模型 | 用途 |
|------|---------|------|
| `config.yaml` | Claude Sonnet 4.6 | 默认开发配置 |
| `cd.yaml` | Claude Opus 4.6 | 主实验（论文 Table 1-2） |
| `gt.yaml` | GPT-5.2 | 对比实验 / 消融 |
| `gm.yaml` | Gemini 3.1 Pro | 对比实验 |

### 关键参数

```yaml
# 多智能体工作流
human_eyes_enabled: true        # Human Eyes 早退筛查
planner_mode: true              # Planner 内容路由
enable_skills: true             # CV 子技能（false = 纯 VLM）
workflow_analysts:              # 参与分析的智能体
  - style
  - physics
  - spatial
  - temporal
  - watermark

# Judge 三阶段决策
judge_dynamic:
  enabled: true
  tau_ovr: 0.85                 # 强覆盖分数阈值
  gamma_ovr: 0.6                # 强覆盖置信度阈值
  gamma: 0.6                    # 多数投票置信度过滤
  lambda_penalty: 0.15          # 分歧惩罚系数

# LLM
llm:
  provider: yizhan
  model: claude-opus-4-6
  temperature: 0                # 确定性推理
  max_images: 40                # 单次调用最大帧数
```

---

## 项目结构

```
src/
  main.py                 # CLI 入口
  convert.py              # 批量视频转换
  statistics.py           # 实验统计
  pipeline/
    analyze.py            # 分析入口
    evidence.py           # 证据抽取与缓存
  agents/
    human_eyes.py          # 4 维度早退筛查
    planner.py             # 内容感知路由
    judge.py               # 三阶段决策融合
    analysts/
      style.py             # 风格/源类型分析
      physics.py           # 物理合理性分析
      spatial.py           # 空间伪造检测
      temporal.py          # 时间一致性分析
      watermark.py         # 水印/工具标记检测
    routing/               # VLM 子技能路由
  skill/                   # CV 子技能实现
    style/fft_analysis.py
    physics/optical_flow.py
    physics/geometry_stability_check.py
    physics/nsg_lite_video_analyzer.py
    spatial/ela.py, patch_anomaly.py, ...
    temporal/local_phase_coherence.py, feature_stability_check.py
  graph/
    workflow.py            # LangGraph 工作流编排
    schema.py              # 数据结构定义
  llm/
    inference.py           # LLM 调用（结构化输出）
    prompt.py              # 全部 Agent Prompt
    client.py              # 多 Provider 适配
  config/                  # 实验配置 YAML
  database/                # SQLite 持久化
  util/                    # 工具函数
```

---

## 帧采样策略

| 视频时长 | 采样率 |
|---------|--------|
| <= 60 秒 | 4 fps |
| > 60 秒 | 2 fps |

Human Eyes 使用 3 关键帧（首帧、中间帧、末帧）。分析师使用全部均匀采样帧，单次 LLM 调用上限 40 帧。

---

## 常见问题

**Q: 提示 Evidence cache not found？**
先完成转换步骤（`python src/convert.py --label all`），确认 `CACHE_ROOT` 一致。

**Q: 提示缺少 API Key？**
检查 `.env` 是否与 `config.yaml` 中 `llm.provider` 匹配，在项目根目录运行以加载 `.env`。

**Q: 批量运行时被跳过？**
同一 `experiment_name` 下已完成的分析会跳过。换配置文件或清理实验数据后重跑。

**Q: 消融实验怎么做？**
修改 `workflow_analysts` 列表移除对应分析师，或设置 `enable_skills: false` 关闭 CV 子技能。

---

## 许可证

[待补充]
