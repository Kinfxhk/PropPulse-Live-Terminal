# PropPulse Live Terminal

**Cross-Platform (macOS / Linux / Windows) Multi-Stream Trading Desk Monitor — Bilingual (English & 繁體中文)**

Monitor up to **12 process-isolated trading livestreams simultaneously** (YouTube, Twitch, Kick, or custom URLs) with ultra-low-latency single-connection PyAV zero-reencode streaming, real-time multimodal tracking (face, multi-monitor gaze, body/hand action, Silero VAD + Whisper ASR, 6-platform screen OCR), multi-host & VTuber/avatar auto-detection, strict **`！` No-Guessing Conflict Protocol**, and the **"I Told You" Prediction Oracle** fact-checker.

> **Open-Source Privacy Default:** `data/traders_catalog.json` ships **completely empty** with zero pre-populated streamer links. Add your own YouTube / Twitch / Kick / custom URLs directly in the WebUI or bulk-import JSON (see [`data/channels.example.json`](data/channels.example.json)).

---

## Key Features · 核心功能

### 1. Up to 12 Process-Isolated Streams & Memory Guard (16 / 24 / 32 GB)
- **Single-Connection PyAV Zero-Reencode Ingest (`pyav_copy`)**: Packet-level H.264/AAC → 250ms micro-fragment fMP4 remuxing with ISO-BMFF IDR GOP caching and dynamic `avcC` MSE playback (<150ms join latency, eliminates 4–8s long-GOP stalls; automatic FFmpeg fallback for split DASH / VP9 / AV1).
- **Per-Stream OS Process Isolation**: Every livestream runs inside its own OS process group (`start_new_session` / Windows `JobObject`) with per-worker RSS watchdog, 3-strike circuit breaker, and parallel zero-orphan shutdown. A single stream crash never brings down sibling streams or the UI.
- **1-Click Live-Edge Latency Sync (`S`)**: Measures upstream HLS `EXT-X-PROGRAM-DATE-TIME` lag + client MSE buffer lag separately (honestly reports unknown when upstream timestamps are absent) with soft 1.25× catch-up and instant buffer jump.

### 2. Multi-Host Simultaneous Tracking & VTuber / Cartoon Auto-Detection
- **Up to 4 Simultaneous Hosts per Stream (`sub_hosts[0..3]`)**: MediaPipe `RunningMode.VIDEO` (`num_faces=4`) maintains isolated personal baselines per host slot, combines mouth-motion Active Speaker Detection (`jawOpen` / MAR variance) with 4-cluster spectral voice attribution, and parses multi-host top banners (e.g. `HostA Short 4 /ES | HostB No Position | HostC Short 4 /MYM`).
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
- **Supported Trading Platforms**: TopstepX, NinjaTrader (`2 L @ price`, `Realized:`/`Unrealized:`), Tradovate (`Open P/L`, `Total P/L`), Quantower, TradingView, MetaTrader 4/5 — with per-box HSV red/green pill disambiguation and 2-of-3 frame temporal debouncing.
- **Deterministic Chart Vision Engine (`<12 ms`, 0 extra model RAM)**: Extracts **`entry_price`**, **`stop_loss`**, **`take_profit`**, **`chart_timeframe`** (`1m/5m/15m/1H/2000T`), **`chart_clock`**, and exact **`entry_time_utc`** on trade entry. Pure-OpenCV geometry detects TradingView / TopstepX stacked Green/Red Risk-Reward Boxes (direction + R:R ratio) and right price-axis colored pills + horizontal position lines.
- **Optional Multimodal Vision-LLM (`VLM`) Boost**: Auto-triggers (with cooldown) only on `ORDER_CLICK` / `！` conflict when enabled — keeping idle overhead at 0 — plus a 1-click **`AI 識圖 / VLM`** button inside every tile.
- **Never Guesses on Contradictions**: Verbal vs. screen OCR mismatch, ambiguous contract/PnL, side-profile >40°, or uncalibrated baselines always emit an explicit **`！`** badge with inspectable evidence and 1-click live manual override.
- **Multi-Instrument Top Distribution Bar**: Supports futures (`NQ/MNQ`, `ES/MES`, `YM/MYM`, `RTY/M2K`, `GC/MGC`, `CL/MCL`, `SI`, `6E/6B/6J`), FX (`EURUSD`, `GBPUSD`, `USDJPY`, `XAUUSD`), indices (`US100`, `US500`, `US30`, `GER40`), and crypto (`BTC`, `ETH`, `SOL`). Separates active held positions from verbal bias, with `Equal / Weighted` and `By Channel / By Host` toggles.

### 5. Pluggable AI Engine Hub & Live Desk AI Chat · 本機/雲端 AI 與即時交易室問答
- **Local Servers (1-Click Auto-Discovery)**: **LM Studio** (`:1234/v1`), **Ollama** (`:11434`), and **llama.cpp `llama-server`** (`:8080/v1`) — detected automatically in **Settings → AI Engine**.
- **Cloud & Custom APIs**: **OpenAI**, **Anthropic Claude**, **Google Gemini**, **OpenRouter**, and any **Custom OpenAI-Compatible API** (vLLM, DeepSeek, Groq, xAI). API keys are stored strictly locally in `user_settings.json` (`chmod 0600`) and masked (`sk-••••1234`) in all API/WebSocket payloads.
- **Safe Local CLI Adapters**: Connect installed local CLIs (**`claude`**, **`codex`**, **`gemini`**, **`ollama`**, **`llama-cli`**, **`grok`**) using a strict allowlist, `exec` + `stdin` piping (never `shell=True`), and hard timeouts.
- **Live Desk AI Chat (`AI 助手 / AI Chat`)**: Never miss fast-moving commentary — ask *"What did this host just share?"*, compare active **Entry / SL / TP** across desks, or generate a **multi-channel summary** grounded strictly in the last `5 / 15 / 30 / 60 min` of timestamped transcripts, chart telemetry, and `！` conflict logs. Includes a zero-LLM **Offline Digest** fallback out of the box.

### 6. Native Desktop-Grade WebUI (3 Themes + Bilingual EN / 繁體中文)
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
2. Add your own YouTube, Twitch, Kick, or custom stream URLs via the onboarding card, or click **Import Channels JSON** using the schema in [`data/channels.example.json`](data/channels.example.json).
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
# Unit & workspace contract tests (isolated temp DB, offline safe)
TMP_DIR=$(mktemp -d)
PROPPULSE_DATA_DIR="$TMP_DIR" PROPPULSE_OFFLINE=1 .venv/bin/python -m unittest tests/test_proppulse_core.py tests/test_workspace.py -v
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
