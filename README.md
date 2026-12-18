# PropPulse Live Terminal

**Cross-Platform (macOS / Linux / Windows) Multi-Stream Trading Desk Monitor — Bilingual (English & 繁體中文)**

Monitor up to **12 process-isolated trading livestreams simultaneously** (YouTube, Twitch, Kick, or custom URLs) with ultra-low-latency single-connection PyAV zero-reencode streaming, real-time multimodal tracking (face, multi-monitor gaze, body/hand action, Silero VAD + Whisper ASR, 6-platform screen OCR & deterministic Chart Vision), multi-host & VTuber/avatar auto-detection, **Local/Cloud AI Desk Copilot with live warmup status**, strict **`！` No-Guessing Conflict Protocol**, and the **"I Told You" Prediction Oracle** fact-checker.

> **Open-Source Privacy Default:** `data/traders_catalog.json` ships **completely empty** with zero pre-populated streamer links. All screenshots below use the built-in offline synthetic Demo streams (`Demo Trader #1–#6`) and empty-catalog onboarding — zero third-party channels, faces, or brand promotion.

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

## Key Features · 核心功能

### 1. Up to 12 Process-Isolated Streams & Memory Guard (16 / 24 / 32 GB)
- **Single-Connection PyAV Zero-Reencode Ingest (`pyav_copy`)**: Packet-level H.264/AAC → 250ms micro-fragment fMP4 remuxing with `aac_adtstoasc` + `AudioSpecificConfig` MSE compliance for live YouTube/Twitch HLS MPEG-TS streams, ISO-BMFF IDR GOP caching, and dynamic `avcC` MSE playback (<150ms join latency; automatic FFmpeg fallback for split DASH / HE-AAC / VP9 / AV1).
- **Per-Stream OS Process Isolation**: Every livestream runs inside its own OS process group (`start_new_session` / Windows `JobObject`) with per-worker RSS watchdog, 3-strike circuit breaker, and parallel zero-orphan shutdown. A single stream crash never brings down sibling streams or the UI.
- **1-Click Live-Edge Latency Sync (`S`)**: Measures upstream HLS `EXT-X-PROGRAM-DATE-TIME` lag + client MSE buffer lag separately (honestly reports unknown when upstream timestamps are absent) with gentle 1.06× catch-up (>2.5s) and safe `-1.2s` cushion live-edge jump (>8.5s).
- **Video-First 60fps Engine & 3-Stage IDR Overload Recovery**: Asynchronous H.264/AAC decode and CV pipelines decoupled from packet-level fMP4 muxing, with pinned `ftyp+moov` + GOP/IDR-aligned recovery across worker, orchestrator, and browser WebSocket queues, plus true presented FPS (`total - dropped`), source/buffer/visibility-aware shedding protecting Hero tiles, and hardware H.264 encoder auto-detection (`VideoToolbox` / `NVENC` / `VA-API`).
- **Global, Scoped & Per-Tile Whisper (ASR) / Screen OCR Controls**: Toggle Whisper transcription and screen OCR globally, by Bento tier scope (`All`, `Hero + Medium`, `Hero Only`, `Default Off`), or individually per tile with hot `SET_MODULES` updates (zero stream restart) + bounded OCR concurrency and tiered cadence (-62% orchestrator CPU).
- **60fps Brow/Eye/Lip Micro-HUD, 3×–5× Face Scope & 0.5× Zero-Disk Slow-Mo Replay**: Real-time MediaPipe brow/eye/lip contours, FACS Action Units (`AU4/AU12a/AU15/AU24/AU45`), 4-tier Audio-Visual Lip-Sync & Voiceprint speaker attribution, live Face-Cam magnifier with vocal F0 pitch-vs-baseline / disfluency telemetry, and 1-click 0.5× 6-second MSE buffer instant replay isolated from playback health shedding.

### 2. Multi-Host Simultaneous Tracking, PiP Auto-Discovery & VTuber Auto-Detection
- **Up to 4 Simultaneous Hosts per Stream (`sub_hosts[0..3]`)**: MediaPipe `RunningMode.VIDEO` (`num_faces=4`) paired with lazy-loaded corner PiP auto-discovery locks onto both studio webcams and small 16:9 corner PiP multi-host desks, with isolated personal baselines per host slot, mouth-motion Active Speaker Detection (`jawOpen` / MAR variance), and 4-cluster spectral voice attribution.
- **Automatic `cam_kind` Detection (`human_real` / `avatar_2d_vtuber` / `static_logo` / `no_cam`)**: Pure-OpenCV (<2ms, zero extra models) detection of 2D cartoon / Live2D VTuber avatars and static logos.
  - On hybrid streams (real human + 2D avatar), automatically prioritizes the real human face for micro-expression tracking.
  - On VTuber / static avatars, honestly **disables facial micro-expression scoring** (never fabricates fake cheek-flush/blink scores) and pivots cleanly to **100% real signals**: Voice Prosody (`F0` stress), Speech-vs-OCR conflict checks, mouse clicks / fill chimes, and DOM activity. Manual per-tile override is always available.

### 3. "I Told You" Prediction Oracle & Fact-Checker · 預言準確度與「我早講過」打假榜
- **Automatic Pre-Move Call Capture (EN + 中文)**: Captures explicit directional predictions & price targets from speech with exact timestamps and reference prices (free zero-key public market quotes for live streams; OCR/manual grading for offline/replay).
- **Forward Horizon Verification (`+5m` / `+15m` / `+30m`)**: Grades each call objectively as `HIT`, `MISS`, `FLAT`, or `PENDING / ！` with explicit denominators — strictly isolated by `live / replay / synthetic` source.
- **"I Told You" / 「我早講過」 Fact-Checking**: Whenever a streamer claims *"I told you / called it / 我早講過"*, cross-checks their last 60 minutes of timestamped calls:
  - **`VERIFIED_ORACLE`**: Matched prior pre-move call AND actual price moved in their favor.
  - **`FLIP_CAUGHT`**: Predicted the opposite direction earlier, then claimed victory after reversal.
  - **`UNVERIFIED_BRAG`**: Claimed victory with zero prior pre-move prediction recorded in the last 60 minutes.

### 4. Strict `！` No-Guessing Conflict Protocol, 100× Chart Vision & 6-Platform OCR
- **Supported Trading Platforms**: TopstepX, NinjaTrader (`2 L @ price`, `Realized:`/`Unrealized:`), Tradovate (`Open P/L`, `Total P/L`), Quantower, TradingView, MetaTrader 4/5 — with per-box HSV red/green pill disambiguation and 2-of-3 coherent-bundle temporal debouncing.
- **Deterministic Chart Vision Engine (`<12 ms`, 0 extra model RAM)**: Extracts **`entry_price`**, **`stop_loss`**, **`take_profit`**, **`chart_timeframe`** (`1m/5m/15m/1H/2000T`), **`chart_clock`**, and exact **`entry_time_utc`** on trade entry. Pure-OpenCV geometry detects TradingView / TopstepX stacked Green/Red Risk-Reward Boxes (direction + R:R ratio) and right price-axis colored pills + horizontal position lines.
- **Optional Multimodal Vision-LLM (`VLM`) Boost**: Auto-triggers (with cooldown) only on `ORDER_CLICK` / `！` conflict when enabled — keeping idle overhead at 0 — plus a 1-click **`AI 識圖 / VLM`** button inside every tile.
- **Never Guesses on Contradictions**: Verbal vs. screen OCR mismatch, ambiguous contract/PnL, side-profile >40°, or uncalibrated baselines always emit an explicit **`！`** badge with inspectable evidence and 1-click live manual override.
- **Multi-Instrument Top Distribution Bar**: Supports futures (`NQ/MNQ`, `ES/MES`, `YM/MYM`, `RTY/M2K`, `GC/MGC`, `CL/MCL`, `SI`, `6E/6B/6J`), FX (`EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`), indices (`US100`, `US500`, `US30`, `GER40`), and crypto (`BTC`, `ETH`, `SOL`). Separates active held positions from verbal bias, with `Equal / Weighted` and `By Channel / By Host` toggles.

### 5. Pluggable AI Engine Hub, Live Model Warmup & Live Desk AI Chat · 本機/雲端 AI 與即時交易室問答
- **Local Servers (1-Click Auto-Discovery + Background Warmup)**: **LM Studio** (`:1234/v1`), **Ollama** (`:11434`), and **llama.cpp `llama-server`** (`:8080/v1`) — detected automatically in **Settings → AI Engine**. Local models auto-preload in the background on startup/switch (and automatically unload previous Ollama weights on model switch), broadcasting live **`Warming Xs` / `Ready`** status with clock-skew-safe timers across the header, AI Chat dock, and Settings drawer.
- **Cloud & Custom APIs**: **OpenAI**, **Anthropic Claude**, **Google Gemini**, **OpenRouter**, and any **Custom OpenAI-Compatible API** (vLLM, DeepSeek, Groq, xAI). API keys are stored strictly locally in `user_settings.json` (`chmod 0600`), masked (`sk-••••1234`) in all API/WebSocket payloads, and redacted from error responses.
- **Safe Local CLI Adapters**: Connect installed local CLIs (**`claude`**, **`codex`**, **`gemini`**, **`ollama`**, **`llama-cli`**, **`grok`**) using a strict allowlist, `exec` + `stdin` piping (never `shell=True`), cancellation cleanup, and hard timeouts.
- **Live Desk AI Chat (`AI 助手 / AI Chat`)**: Never miss fast-moving commentary — ask *"What did this host just share?"*, compare active **Entry / SL / TP** across desks, or generate a **multi-channel summary** grounded strictly in the last `5 / 15 / 30 / 60 min` of timestamped transcripts, chart telemetry, and `！` conflict logs. Includes a zero-LLM **Offline Digest** fallback out of the box.

### 6. Effortless Bulk Import & Portable Backup · 一鍵匯入與備份還原
- **Plain-Text / Paste / JSON Bulk Import**: Paste multiple YouTube, Twitch, Kick, or custom URLs directly (one URL per line, or `Name | URL | Instrument | Language`, supporting `#` comments) or upload `.txt`, `.csv`, or `.json` files — platforms and channel names are auto-inferred and duplicates skipped.
- **Plain-Text List Export (`.txt`) & Full Workspace Backup (`.json`)**: Export a clean human-editable `.txt` channel list OR download a complete portable workspace backup (channels + pin/ROI overrides + settings; **plaintext API keys are strictly stripped** from backups, and local keys are preserved on restore).

### 7. Native Desktop-Grade WebUI (3 Themes + Bilingual EN / 繁體中文)
- **Three Built-In Themes**: `macOS Light`, `macOS Dark`, and `Proton Gray` — switch seamlessly mid-stream without remounting `<video>` or dropping audio.
- **Individual Mute / Solo + Unified Speech & Signal Dock**: Mute any or all tiles in the browser while Silero VAD + `faster-whisper` (`base` int8) keeps transcribing every stream in the background; `1 / √N` automatic gain leveling prevents distortion when multiple streams are unmuted.
- **Session-Only Observed Log + CSV / JSON Export**: Strictly tracks only what is observed while the tool is open; live, replay, and demo data are strictly isolated.

---

## Quick Start · 快速啟動

### Prerequisites · 環境需求
- **Python 3.10–3.12** (3.12 recommended)
- **`ffmpeg`** on system `PATH`:
  - macOS: `brew install ffmpeg`
  - Ubuntu / Debian: `sudo apt install ffmpeg`
  - Windows: `winget install Gyan.FFmpeg`
- **Node.js 18+** (for building the React + TypeScript frontend)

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

1. Click **EN / 中文** in the top-right toolbar to toggle language, and select **macOS Light / macOS Dark / Proton Gray**.
2. Add your own YouTube, Twitch, Kick, or custom stream URLs via the onboarding card, **Paste Multiple URLs**, or **Import `.txt` / `.json` Backup** (see [`data/channels.example.json`](data/channels.example.json)).
3. Want to explore offline first? Click **Try 8-Channel Offline Demo**.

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
# Unit, workspace contract & V3.1 audit regression tests (isolated temp DB, offline safe)
TMP_DIR=$(mktemp -d)
PROPPULSE_DATA_DIR="$TMP_DIR" PROPPULSE_OFFLINE=1 .venv/bin/python -m unittest tests/test_proppulse_core.py tests/test_workspace.py tests/test_v3_review_regressions.py -v
rm -rf "$TMP_DIR"

# EVAL-01 multilingual NLP / 6-platform OCR / conflict fixture evaluation
.venv/bin/python scripts/eval_harness.py

# 9-stage end-to-end live pipeline, V3 AI & crash-isolation test
.venv/bin/python tests/test_e2e_live.py

# PERF-01 1 -> 4 -> 6 -> 9 -> 12 channel scaling & RAM benchmark
.venv/bin/python scripts/perf_bench.py
```

---

## Disclaimer · 免責聲明
PropPulse is an **observational monitoring and research tool**, not financial advice and not an audited brokerage record. Multimodal face/voice/OCR signals are probabilistic indicators for human review only and should never be used as automated trading signals.

## License
MIT License — see [`LICENSE`](LICENSE).
