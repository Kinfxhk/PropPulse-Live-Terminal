<div align="center">

# PropPulse Live Terminal

Local multi-stream trading desk monitor for YouTube, Twitch, Kick, and X livestreams.  
本機多路交易直播監控終端（支援 YouTube、Twitch、Kick、X 及自訂串流）

[![Release](https://img.shields.io/github/v/release/Kinfxhk/PropPulse-Live-Terminal?style=flat-square&color=10b981)](https://github.com/Kinfxhk/PropPulse-Live-Terminal/releases)
[![Platforms](https://img.shields.io/badge/platform-macOS%20%7C%20Linux%20%7C%20Windows-0ea5e9?style=flat-square)](#quick-start--快速啟動)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.12-3b82f6?style=flat-square)](#prerequisites--環境需求)
[![Frontend](https://img.shields.io/badge/frontend-React%2018%20%2B%20TypeScript%20%2B%20Vite-6366f1?style=flat-square)](#quick-start--快速啟動)
[![License: MIT](https://img.shields.io/badge/license-MIT-f59e0b?style=flat-square)](LICENSE)

[Architecture & Engineering](#architecture--engineering-principles--架構與技術正確做法) ·
[Benchmarks](#verified-performance-benchmarks--實測效能與優化對比) ·
[Resource & Hardware Sizing](#per-stream-resources--hardware-requirements--單台資源消耗與-12-路硬體配置) ·
[Features](#key-features--核心功能) ·
[Quick Start](#quick-start--快速啟動)

</div>

PropPulse is a local web terminal built for active traders, prop-firm desk watchers, and market researchers who follow several trading livestreams at the same time. Rather than juggling muted browser tabs, it puts up to 12 streams in a single window on your own machine—keeping video playback smooth while transcribing host speech, reading on-screen positions and P&L, and summarizing cross-desk discussion.

適合同時收看多個交易直播台的交易員與盤房觀察者：在單一本機介面內同時監看最多 12 路直播，將即時畫面、語音轉錄、圖表倉位讀數與跨台摘要集中呈現，毋須在多個分頁之間反覆切換。

### At a Glance · 核心用途

- **Multi-stream video wall**: Runs up to 12 process-isolated feeds (YouTube, Twitch, Kick, X video livestreams, or custom URLs) through a zero-reencode fMP4 pipeline so video playback stays smooth independently of AI tasks, with live-edge sync and 0.5× zero-disk instant replay.
- **Multi-asset symbol tracking**: Covers futures, US ETFs/stocks/options, HK and global equities, forex/CFDs, and crypto via a built-in symbol registry and a hot-reloadable custom watchlist.
- **Speech transcription & chart OCR**: Pairs selectable Whisper ASR (`faster-whisper` or Apple Silicon `mlx-whisper`) with 14-platform screen/DOM OCR and per-tile ASR/OCR switches (plus configurable memory caps, including Unlimited RAM mode).
- **Observational telemetry with conflict flags**: Surfaces face, pose, and voice-prosody cues alongside a 3×–5× Face Scope for human review, marking speech-vs-screen discrepancies or occluded webcams with `！` instead of guessing.
- **Local or cloud desk Q&A and call log**: Summarizes recent transcripts and visible positions using LM Studio, Ollama, llama.cpp, cloud APIs, local CLIs, or a built-in offline digest, and tracks directional calls against live quotes.

> [!NOTE]
> **Open-Source Privacy Default · 開源去敏原則：** `data/traders_catalog.json` ships **completely empty** with zero pre-populated streamer links. All gallery screenshots below use the built-in offline synthetic Demo streams (`Demo Trader #1–#6`) and empty-catalog onboarding — zero third-party channels, faces, or brand promotion.

![PropPulse Live Terminal — macOS Dark Multi-Stream Wall & AI Desk Copilot](docs/screenshots/01_wall_dark_ai_chat.png)

---

## Interface Gallery · 介面一覽（去敏模擬畫面）

| Native Themes & Real-Time Signals (`macOS Light`) | Local AI Engine Hub & Live Model Warmup (`Proton Gray`) |
|---|---|
| ![macOS Light Theme & Real-Time AI Signals Dock](docs/screenshots/02_wall_light_signals.png) | ![Proton Gray Theme & Local AI Engine Auto-Discovery with Model Warmup](docs/screenshots/03_proton_gray_ai_engine.png) |

| Bilingual `EN / 中文` Observed Log & "I Told You" Oracle | Zero-Config Onboarding · `.txt` / Paste Bulk Import & Backup |
|---|---|
| ![English UI — Observed Trades & Prediction Oracle Modal](docs/screenshots/04_english_scorecard_oracle.png) | ![Empty-Catalog Onboarding — Plain-Text / Multi-Line Paste Import & Full Backup](docs/screenshots/05_import_backup_onboarding.png) |

---

## Architecture & Engineering Principles · 架構與技術正確做法

PropPulse is engineered around one non-negotiable priority: **live video playback (`P0`) must never wait on AI inference (`P1`–`P3`)**.

```mermaid
flowchart LR
    SRC["Livestream Source (YouTube / Twitch / Kick / X)"] --> DEMUX["PyAV Single-Connection Demuxer (Isolated OS Process)"]

    DEMUX -->|"P0 · Zero-Reencode Copy"| Q1["Stage-1 Atomic GOP/IDR Queue (Pinned ftyp+moov)"]
    Q1 --> Q2["Stage-2 Orchestrator fMP4 Hub (GOP Cache + IDR Resync)"]
    Q2 -->|"Binary WebSocket"| Q3["Stage-3 Browser MSE Queue (HW Video Decode 60fps)"]

    DEMUX -.->|"P1 · Async AAC Tap"| ASR["Silero VAD + Shared Whisper ASR (faster-whisper / MLX · Per-Tile On/Off)"]
    DEMUX -.->|"P1 · Async Frame Tap"| OCR["14-Platform RapidOCR + Chart Vision (2t cap · Max 3 Queue · Per-Tile On/Off)"]
    DEMUX -.->|"P2 · Drop-Oldest CV Slot"| CV["MediaPipe Face/Pose/Hand HUD (60fps Contours + 3x-5x Face Scope)"]

    ASR --> FUSE["All-Asset Registry + Fusion Engine & Strict '!' Protocol"]
    OCR --> FUSE
    CV --> FUSE
    FUSE -->|"P3 · Background"| AI["Binance/Yahoo Oracle + Session Log + Local/Cloud AI Copilot"]
```

### 5 Core Engineering Guarantees · 五大底層正確做法

| Area | What Naive Multi-Stream Tools Get Wrong | PropPulse V3.6 Engineering Practice |
|---|---|---|
| **1. Video-First P0 Pipeline** | Spawns 2–3 FFmpeg processes per channel (36 processes for 12 streams), re-encodes H.264 on CPU, and runs CV/audio decoding inline on the video loop. | **Single-connection PyAV zero-reencode copy (`pyav_copy`)** remuxes H.264/AAC packets directly into 250ms fMP4 fragments (`aac_adtstoasc` + `AudioSpecificConfig`), while H.264 decode, BGR conversion, AAC PCM decode, MediaPipe, OCR, and Whisper all run on decoupled async threads. Hardware H.264 fallback (`VideoToolbox` / `NVENC` / `VA-API`) engages only for split DASH or non-H.264 codecs. |
| **2. 3-Stage IDR-Aligned Overload Recovery** | Bounded queues drop raw byte chunks mid-box (`65/80` chunks backpressure collapses decoding from `180/180` to `5/180` frames) or emit orphan non-IDR P/B frames that freeze MSE. | **All 3 relay queues** (Worker `_AtomicFragmentQueue`, Orchestrator `ChannelFMP4Buffer`, Browser WS queue) pin `ftyp+moov` init segments, drain stale pre-init fragments on `moov` rollover, and evict **whole oldest GOPs** (or latch `awaiting_kf` on long GOPs) so recovery always resumes on a decodable **IDR keyframe** with **0 leading non-IDR orphans**. |
| **3. True Presented FPS & Hero-Protecting Shedding** | Divides W3C `totalVideoFrames / dt` (which *includes* dropped frames — reporting `30 fps` even when 6 frames dropped), sheds on fixed `<17 fps` thresholds (falsely penalizing native 15fps streams), or lets offscreen tiles / `0.5×` replay trigger shedding across other channels. | Computes **true presented FPS** `(dTotal - dDrop) / dt`, normalizes against authoritative demuxer `source_fps`, distinguishes **local CPU/GPU freeze** (`buffer >= 1.2s`) from **upstream network drought** (`buffer < 0.25s`, never sheds local AI), strictly isolates **`0.5×` replay, seeks (2.5s cooldown), pauses, hidden tabs, and offscreen tiles (`IntersectionObserver`)**, accumulates `stallCount` reliably across stalls, and sheds Compact/Medium tiers before touching **Hero**. |
| **4. Hot Per-Tile ASR / OCR Controls & Selectable ASR Engine** | Runs unbounded ONNX/Whisper threads across all 12 streams continuously, spiking host CPU >900% and starving the browser compositor. | Caps shared `RapidOCR` (`2` threads, `MAX_PENDING_OCR=3`) and CPU `faster-whisper` (`<=4` threads), lets users choose **Auto / `faster-whisper` / Apple Silicon `mlx-whisper`** (with clear fallback when unavailable), scales OCR cadence by Bento tier (`Hero 3.5s / Medium 6.0s / Compact 10.0s`), and lets users **toggle Whisper ASR and Screen OCR globally, by scope, or individually per tile** via hot worker `SET_MODULES` commands (zero stream restart; paused tiles skip AAC decode, VAD, and OCR entirely). |
| **5. Objective Telemetry & Strict `！` Guard** | Fabricates "lie detector" scores on occluded faces, side profiles, VTuber avatars, or polls (`POLL LONG 44%`). | Clearly frames brow/eye/lip contours, FACS Action Units (`AU4/AU12a/AU15/AU24/AU45`), and vocal F0 baseline deviation as **objective observational telemetry — not lie proof**. Automatically emits **`！`** when face yaw `>40°`, webcam is absent/avatar, or speech conflicts with screen OCR; rejects stream poll percentages and zero-valued OCR pills. |

---

## Verified Performance Benchmarks · 實測效能與優化對比

> [!IMPORTANT]
> **Simulated vs. Real Live Separation · 模擬與真直播明確區分：** Below are actual measured results on an Apple Silicon Mac (M-series, 16 cores) keeping **offline simulated soak tests** strictly separated from **real external YouTube + Twitch live tests**.

### A. 60s+ Local 12-Stream Mixed Soak (Simulated H.264/AAC Replay · `62.89s`)
Workload: **1× Hero `1080p60`** + **10× Medium/Compact `720p30`** + **1× Visible `720p15` Zero-Drop** (`analysis_mode=full`, Headless Chrome `1920×1400`, 8 visible + 4 offscreen tiles).

| Stream Group | Resolution / Source FPS | Presented FPS (62.89s) | Dropped Frames | P95 Frame Time | Stalls / Restarts | Shed Level |
|---|---|---:|---:|---:|---:|---:|
| **Hero (`1080p60`)** | `1920×1080 @ 60` (`vis=1`) | **60.0 fps** | **0.0%** (`0 / 3,774`) | **16.7 ms** | `0 / 0` | `0` |
| **6× Medium / Compact (`720p30`)** | `1280×720 @ 30` (`vis=1`) | **30.0 fps** | **0.0%** (`0 / 1,887`) | **33.4 ms** | `0 / 0` | `0` |
| **1× Native 15fps (`720p15`)** | `1280×720 @ 15` (`vis=1`) | **15.0 fps** | **0.0%** (`0 / 943`) | **66.7 ms** | `0 / 0` | **`0`** *(no false shed)* |
| **4× Offscreen Compact (`vis=0`)** | `1280×720 @ 30` (`vis=0`) | `0.0 fps` *(Chrome offscreen skip)* | `100%` *(ignored)* | — | `0 / 0` | **`0`** *(isolated)* |

- **12 Workers Combined CPU:** `92.9%` (`~7.7%` per stream) · Peak RSS `3.96 GB` (`~330 MB`/worker)
- **Chrome Renderer CPU:** `28.8%` · Peak RSS `1.30 GB`
- **`0.5×` Slow-Mo Replay Isolation Check:** Clicking `0.5×` on Hero kept `playback_shed_level = 0` across all sibling tiles.

### B. Real External Multi-Platform Live Benchmark (YouTube + Twitch 60fps/30fps · `pyav_copy`, `0` FFmpeg Fallback)

| Release / Mode | Orchestrator CPU (Avg / Peak) | Orchestrator RAM | Workers Total CPU | Chrome CPU | Hero `30fps` (YT) | Hero `60fps` (Twitch) |
|---|---:|---:|---:|---:|---:|---:|
| **Before V3.5 CPU Optimization** *(12 live, `all/all`)* | `625.1%` / `905.3%` | `3.15 GB` | `115.7%` | `39.0%` | `28.5 fps` · `3.8%` drop | `60.0 fps` · `0.1%` drop |
| **V3.5 Optimized (`all/all`)** *(8 live, tiered OCR + 2t/4t caps)* | **`237.0%` / `242.3%`** *(-62%)* | **`1.89 GB`** *(-40%)* | **`75.3%`** | **`27.9%`** | **`30.1 fps` · `0.0%` drop** | **`60.1 fps` · `0.0%` drop** |
| **V3.5 Hot Toggle (`hero_only` + 1 tile ASR)** *(8 live, 0 restarts)* | **`208.4%`** | **`1.89 GB`** | **`32.9%`** *(-56%)* | **`15.8%`** | **`31.9 fps` · `0.0%` drop** | **`59.1 fps` · `0.0%` drop** |

---

## Per-Stream Resources & Hardware Requirements · 單台資源消耗與 12 路硬體配置

### Per-Stream & Shared Component Footprint · 每個直播台與中樞大約資源消耗

> *CPU percentages use POSIX multi-core scale (`100%` = 1 full CPU core). Measured with `pyav_copy` zero-reencode on Apple Silicon; x86-64 Windows/Linux CPU usage is comparable with hardware H.264 decode enabled in Chrome/Edge.*

| Component / Mode | CPU Footprint | RAM Footprint | Network Bandwidth | Notes |
|---|---:|---:|---:|---|
| **1× Worker — Watch-Only / ASR+OCR Paused** | `~2–4%` *(0.03 core)* | `~120–160 MB` | `~2–5 Mbps` | Pure `pyav_copy` packet remux; skips AAC decode, VAD & OCR |
| **1× Worker — Full AI (`Face + Pose + VAD + OCR`)** | `~7–10%` *(0.09 core)* | `~310–350 MB` | `~2–6 Mbps` | MediaPipe VIDEO + Silero VAD + frame-diff OCR gate |
| **1× Worker — FFmpeg HW Fallback** *(if VP9/AV1/DASH)* | `+8–15%` *(or HW enc)* | `+80 MB` | `~3–6 Mbps` | Auto-uses `h264_videotoolbox` / `h264_nvenc` / `h264_vaapi` |
| **Shared Orchestrator (`Whisper base + RapidOCR`)** | `~120–250%` *(1.2–2.5 cores)* | `~1.5–2.2 GB` | Local loopback | Scales down sharply when using `hero_medium` / `hero_only` scope |
| **Browser Renderer (Chrome / Edge MSE)** | `~3–4%` per visible tile | `~110–140 MB` / tile | Local loopback | Hardware video decode keeps 12 streams under `~40%` total CPU |

### System Requirements: Minimum vs. 12-Stream Full Wall · 最低效能與 12 台全開配置要求

| Tier | Workload Target | CPU | Memory (RAM) | GPU / Accelerator | Network | Recommended Settings |
|---|---|---|---|---|---|---|
| **Minimum · 最低配置** | **1–4 streams** *(Full AI)*<br/>or **6 streams** *(Selective ASR/OCR)* | **4–6 cores**<br/>Apple M1 · Intel i5 (11th+) · Ryzen 5 5600+ | **16 GB**<br/>*(Memory Guard: `16 GB`)* | Any HW H.264 decode GPU *(Apple / Intel QuickSync / AMD / NVIDIA)* | **25 Mbps** down | `whisper_model: tiny/base`<br/>`asr_scope / ocr_scope: hero_only` |
| **Recommended · 甜品配置** | **6–8 streams** *(Mixed 60fps/30fps + Full AI)* | **8–10 cores**<br/>Apple M2/M3 Pro · Intel i7 (12th+) · Ryzen 7 | **16–24 GB**<br/>*(Memory Guard: `16/24 GB`)* | Integrated / Dedicated HW H.264 GPU *(optional CUDA for Whisper)* | **50 Mbps** down | `whisper_model: base`<br/>`ocr_scope: hero_medium` |
| **12-Stream Full Wall · 12 台全開** | **All 12 live simultaneously** *(Hero `1080p60` + 11× `720p30/60` + Full AI)* | **12–16 cores**<br/>Apple M3/M4 Pro/Max · Intel i7/i9 (13th+) · Ryzen 9 | **24–32 GB+**<br/>*(Memory Guard: `24/32 GB` or `Unlimited`; ~6.5–7.5 GB peak app tree)* | HW H.264 decode + optional **NVIDIA CUDA** or **Apple Silicon MLX** | **100 Mbps+** down *(12× 4–6 Mbps ≈ 50–75 Mbps peak)* | `analysis_mode: full`<br/>Pause `ASR`/`OCR` on chart-only or noisy tiles with 1 click |

> [!TIP]
> **Running 8–12 streams on a 16 GB laptop — or 64 GB+ workstation?** On 16 GB laptops, set **Settings → Whisper & OCR Scope** to **`Hero + Medium Only`** (or **`Default Off`**) to keep all 12 feeds live at 30–60 fps while cutting AI CPU by **>55%**. On high-memory machines, toggle **RAM Cap → Unlimited (`無限制`)** to disable cap-ratio CV shedding and use full high-tier CV FPS while still preserving host emergency RAM/swap protection and per-worker 600 MB GC / 950 MB leak restarts.

---

## Key Features · 核心功能

### 1. Video-First Multi-Platform Wall, Latency Sync & Replay
- **Up to 12 Process-Isolated Streams**: Each channel runs in its own OS process group (`start_new_session` / Windows `JobObject`) with per-worker RSS watchdog, 3-strike circuit breaker, and zero-orphan cleanup.
- **Global, Scoped & Per-Tile `ASR` / `OCR` Controls**: Toggle Whisper transcription and screen OCR from Settings (`All` / `Hero + Medium` / `Hero Only` / `Default Off`) or click the **`ASR`** / **`OCR`** badges directly on any tile (`Shift+Click` resets to global policy) without restarting video.
- **0.5× Zero-Disk Slow-Mo Replay & 1-Click Live-Edge Sync (`S`)**: Replay the last 6 seconds of any live stream at 0.5× directly from MSE memory buffer (zero disk writes, isolated from playback shedding), or snap all streams back to live edge with gentle `1.06×` catch-up (`>2.5s`) and safe `-1.2s` jump (`>8.5s`).
- **X.com (Twitter) Video Livestreams & YouTube Multi-Live Fallback**: Supports live X broadcasts (`x.com/i/broadcasts/...`) and live video posts (`x.com/<user>/status/...`) with shared Browser Cookie support, `was_live` stream-end detection, duplicate-URL protection, and clear rejection of audio-only X Spaces or bare profile links. Also automatically checks YouTube `@handle/streams` when `@handle/live` points to an upcoming premiere.

### 2. 60fps Micro-Expression HUD, 3×–5× Face Scope & Multi-Host Tracking
- **60fps Brow / Eye / Lip HUD + FACS Action Units**: Real-time MediaPipe contours, gaze vectors, blink rate, cheek flush delta, hand/wrist motion gestures (`CHIN REST`, `RECOIL`, `HANDS UP`), and FACS codes (`AU4`, `AU12a`, `AU15`, `AU24`, `AU45`).
- **3×–5× Face Scope & Vocal Prosody Telemetry**: Dedicated magnified face view paired with real-time vocal `F0` pitch-vs-baseline `%`, speech rate (`w/s`), quiet pauses, and verbal self-correction/restart counters.
- **Up to 4 Simultaneous Hosts (`sub_hosts[0..3]`) & 4-Tier Speaker Attribution**: Combines Audio-Visual Lip-Sync correlation, mouth activity, 22-D acoustic voiceprints (works even when switching to full-screen charts), and off-cam guest tagging.
- **VTuber / Static Avatar Auto-Detection (`<2 ms`)**: Prioritizes real human faces on hybrid streams and honestly disables facial micro-expression scoring on 2D avatars/logos, pivoting to voice prosody, speech-vs-OCR, and DOM clicks.

### 3. All-Asset Registry, "I Told You" Prediction Oracle & Strict `！` Conflict Protocol
- **All-Asset Trading Registry & Hot-Reloadable Watchlist**: Built-in 89-symbol catalog covering **Futures** (`NQ/MNQ`, `ES/MES`, `GC`, `CL`, `HSI`, `DAX`…), **US ETFs** (`SPY`, `QQQ`, `IWM`, `TQQQ`, `SMH`, `VIX`…), **US Stocks & Options** (`NVDA`, `TSLA`, `AAPL`, `PLTR`, `COIN`, `MSTR`…), **HK Stocks** (`0700.HK 騰訊`, `9988.HK 阿里`, `3690.HK 美團`, `1810.HK 小米`… with localized pill display), **Forex/CFDs** (`EURUSD`, `USDJPY`, `XAUUSD`…), and **Crypto Spot/Perps** (`BTC`, `ETH`, `SOL`, `HYPE`, `SUI`, `PEPE`…). Add up to **120 custom symbols** (including `.TW`/`.T`/`.SS`/`.SZ` global equities, custom FX pairs, or new tokens) in **Settings → Markets** to hot-reload NLP, OCR, per-channel Whisper prompts, and Oracle quotes with 3-tier anti-false-positive guards (`$TICKER` cashtags, English/Romance word shields, and complex option-seller isolation).
- **14-Platform Multi-Asset OCR + `<12 ms` Deterministic Chart Vision**: Supports **TopstepX, NinjaTrader, Tradovate, Quantower, TradingView, MetaTrader 4/5, Thinkorswim, Webull, Futu/Moomoo (富途牛牛), IBKR, Binance, Bybit, OKX, and Hyperliquid**, TradingView/broker exchange headers (`NVDA · 5 · NASDAQ`, `0700 · 15 · HKEX`, `BTCUSDT.P · 1 · BINANCE`), HSV pill color disambiguation, 2-of-3 debouncing, Entry/SL/TP/Timeframe extraction, and multi-currency PnL USD normalization (`$`, `€`, `£`, `R$`, `HK$`, `NT$`, `¥`, `USDT`/`USDC` — unsigned asset prices are never misread as P&L).
- **Strict `！` No-Guessing Protocol**: Contradictions between speech and screen OCR, occluded/side-profile faces (`>40°`), or uncalibrated baselines always emit **`！`** with inspectable evidence and 1-click manual override.
- **Multi-Source Forward Prediction Oracle (`+5m` / `+15m` / `+30m`)**: Fetches live quotes from **Binance** (crypto) and **Yahoo Finance v8** (futures, US/HK/global stocks, FX) with asset-class hit thresholds (`0.06%` FX, `0.08%` Futures/ETF, `0.20%` Equities, `0.35%` Crypto), grading directional calls as `HIT`, `MISS`, `FLAT`, or `PENDING / ！` and fact-checking *"I told you / 我早講過"* claims (`VERIFIED_ORACLE` / `FLIP_CAUGHT` / `UNVERIFIED_BRAG`).

### 4. Pluggable AI Engine Hub, Selectable ASR Engine & Native 3-Theme WebUI
- **Local & Cloud AI Desk Copilot (`AI 助手 / AI Chat`)**: 1-click auto-discovery + background warmup for **LM Studio**, **Ollama**, and **llama.cpp**; supports **OpenAI**, **Anthropic Claude**, **Google Gemini**, **OpenRouter**, Custom OpenAI-compatible APIs, and safe allowlisted local CLIs (`claude`, `codex`, `gemini`, `ollama`, `llama-cli`, `grok`), plus a zero-LLM Offline Digest fallback. API keys stay strictly local (`chmod 0600`) and masked in all responses.
- **Selectable ASR Engine, Extended Whisper Models & Unlimited RAM**: Choose between **Auto**, **`faster-whisper`** (cross-platform CPU int8 / CUDA), and **`mlx-whisper`** (Apple Silicon speed-first, with transparent fallback); pick from `tiny` / `base` / `small` (+ faster `.en` English-only models), **`medium`**, and **`large-v3-turbo`**; and configure RAM cap (`16/24/32 GB` or **`Unlimited`**).
- **Effortless Import & Portable Backup**: Paste multi-line YouTube / Twitch / Kick / X URLs, import `.txt` / `.csv` / `.json`, or export/restore full workspace backups (channels + market profiles + Watchlist + pin/ROI/ASR/OCR overrides + non-secret settings).
- **Auto-Detected Locale & 3 Native Themes**: Automatically detects your browser language (`EN` / `繁體中文`) and local timezone on first launch, strips stray CJK OCR hallucinations on English desks, and lets you hot-switch per-channel `EN / AUTO / ZH / YUE` or toggle `macOS Light`, `macOS Dark`, and `Proton Gray` mid-stream with zero video reconnect.

---

## Quick Start · 快速啟動

### Prerequisites · 環境需求
- **Python 3.10–3.12** (3.12 recommended)
- **`ffmpeg`** on system `PATH`:
  - macOS: `brew install ffmpeg`
  - Ubuntu / Debian: `sudo apt install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`
- **Node.js 20+** (Node 22+ recommended for frontend TypeScript unit tests & Vite build)

### Launch · 一鍵啟動

**macOS / Linux:**
```bash
chmod +x start.sh
./start.sh
```

**Windows:**
```bat
start.bat
```

Then open **`http://127.0.0.1:8765`** in Chrome, Edge, or Safari.

1. Click **EN / 中文** in the top-right toolbar to toggle language, and switch between **macOS Light / macOS Dark / Proton Gray**.
2. Add your own YouTube, Twitch, Kick, **X (`x.com/i/broadcasts/...` or live `status` posts)**, or custom stream URLs via the onboarding card, **Paste Multiple URLs**, or **Import `.txt` / `.json` Backup** (see [`data/channels.example.json`](data/channels.example.json)). For login-gated YouTube or X livestreams, enable **Browser Cookies** under **Settings → System**.
3. Open **Settings → Markets (商品篩選)** to filter by asset class (`Futures / US ETF / US Stocks / HK Stocks / Global / Forex / Crypto`) or add your own **Custom Watchlist** symbols (e.g. `RKLB`, `2330.TW`, `0001.HK`, `EURGBP`, `WIF`).
4. Click **`ASR`** or **`OCR`** on any tile (or open **Settings → System (效能延遲)**) to customize ASR engine (`faster-whisper` / `mlx-whisper`), Whisper model (`tiny`–`large-v3-turbo`), RAM cap (`16/24/32 GB` or `Unlimited`), and CPU usage on the fly.
5. Want to explore offline first? Click **Try 8-Channel Offline Demo**.

---

## Optional Configuration · 選配環境變數

| Variable | Default | Purpose |
|---|---|---|
| `PROPPULSE_PORT` | `8765` | Local HTTP/WebSocket port |
| `PROPPULSE_DATA_DIR` | `./data` | Custom directory for SQLite DB & `user_settings.json` |
| `PROPPULSE_OFFLINE` | `0` | Set `1` to disable all outbound platform/quote HTTP probes |
| `PROPPULSE_REPLAY_DIR` | *(unset)* | Whitelist an extra local directory for MP4 replay testing |
| `PROPPULSE_SLM_URL` | *(unset)* | Optional local OpenAI-compatible SLM endpoint (e.g. Ollama/MLX) for edge-case trade speech verification |

---

## Testing & Verification · 測試與基準驗證

```bash
# Backend unit, IDR/shedding, ASR/RAM, X.com & all-asset registry tests (60 tests, isolated temp DB, offline safe)
TMP_DIR=$(mktemp -d)
PROPPULSE_DATA_DIR="$TMP_DIR" PROPPULSE_OFFLINE=1 .venv/bin/python -m unittest \
  tests/test_proppulse_core.py tests/test_workspace.py tests/test_v3_review_regressions.py -v
rm -rf "$TMP_DIR"

# Frontend playback health, Stage-3 WS IDR & all-asset/X helper tests
node --experimental-strip-types frontend/tests/playbackHealth.test.mjs
node --experimental-strip-types frontend/tests/allAssetHelpers.test.mjs

# Frontend typecheck & production build
(cd frontend && npx tsc -b && npm run build)

# EVAL-01 multilingual NLP / multi-asset OCR / conflict fixture evaluation
.venv/bin/python scripts/eval_harness.py

# PERF-01 1 -> 4 -> 6 -> 9 -> 12 channel scaling & RAM benchmark
.venv/bin/python scripts/perf_bench.py
```

---

## Disclaimer · 免責聲明
PropPulse is an **observational monitoring and research tool**, not financial advice, not a lie detector, and not an audited brokerage record. Multimodal face/voice/OCR signals are objective observational indicators for human review only and should never be used as automated trading signals.

## License
MIT License — see [`LICENSE`](LICENSE).
