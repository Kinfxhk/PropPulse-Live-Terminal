"""
Core Pydantic data models & the strict `！` No-Guessing / Conflict Protocol (Phase-1 Hardened).
Whenever signals conflict or evidence is insufficient, the system MUST emit `！`
with an explicit `conflict_reason` rather than guessing.
"""
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field, field_validator, model_validator

UNCERTAIN_MARK = "！"
ALLOWED_CHANNEL_LANGUAGES = {"en", "auto", "zh", "yue", "es", "pt"}


def normalize_channel_language(raw: str | None) -> str:
    s = str(raw or "en").strip().lower()
    if s in ("zh-tw", "zh-hk", "zh-hant", "zh-cn", "zh-hans", "chinese", "cmn"):
        return "zh"
    if s in ("cantonese", "zh-yue", "hk"):
        return "yue"
    if s in ("english", "en-us", "en-gb"):
        return "en"
    if s in ALLOWED_CHANNEL_LANGUAGES:
        return s
    return "en"


def detect_system_timezone() -> str:
    """Detect local host IANA timezone cleanly across macOS/Linux/Windows (fallback: America/New_York)."""
    candidates: list[str] = []
    env_tz = (os.environ.get("TZ") or "").strip().lstrip(":")
    if env_tz:
        candidates.append(env_tz)
    try:
        lt = Path("/etc/localtime")
        if lt.exists():
            resolved = str(lt.resolve())
            if "zoneinfo/" in resolved:
                candidates.append(resolved.split("zoneinfo/", 1)[1])
    except Exception:
        pass
    try:
        tzinfo = datetime.now().astimezone().tzinfo
        key = getattr(tzinfo, "key", None)
        if isinstance(key, str) and key:
            candidates.append(key)
    except Exception:
        pass
    for c in candidates:
        try:
            ZoneInfo(c)
            return c
        except Exception:
            continue
    return "America/New_York"


def detect_system_ui_language() -> Literal["zh", "en"]:
    """Default to English on international hosts and Traditional Chinese on Chinese hosts."""
    for env_key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = (os.environ.get(env_key) or "").strip().lower()
        if val:
            return "zh" if val.startswith("zh") else "en"
    return "en"

StatusLight = Literal["green", "yellow", "red", "grey", "conflict"]
TradeStatus = Literal["IN_TRADE", "WATCHING", "RED_DAY", "OFFLINE", "UNCERTAIN"]
DirectionValue = Literal["LONG", "SHORT", "FLAT", "！"]
ActionState = Literal["IDLE_CHAT", "PLAYING_MOUSE", "STALKING_ENTRY", "ORDER_CLICK", "！"]
CongruenceLevel = Literal["HIGH", "MEDIUM", "LOW", "！"]
SourceKind = Literal["live", "replay", "synthetic", "unknown"]
EvidenceSource = Literal["none", "verbal", "ocr", "matched", "conflict", "manual"]
AccountType = Literal["live", "funded", "eval", "sim", "replay", "unknown"]
LayoutMode = Literal["bento", "grid", "focus"]
ConsensusMode = Literal["equal", "smart"]
AnalysisMode = Literal["full", "audio_ocr", "watch_only"]
ModuleScope = Literal["all", "hero_medium", "hero_only", "off"]
CamKind = Literal["human_real", "avatar_2d_vtuber", "static_logo", "no_cam", "unknown"]
CamFilterMode = Literal["all", "human_only", "cam_or_vtuber"]
ConsensusGranularity = Literal["channel", "host"]
UILanguage = Literal["zh", "en"]
ASREngine = Literal["auto", "faster-whisper", "mlx-whisper"]
PlatformKind = Literal["youtube", "kick", "twitch", "x", "custom"]
AssetClass = Literal["auto", "futures", "us_etf", "us_stock", "hk_stock", "intl_equity", "forex_cfd", "crypto"]
MarketProfile = Literal["auto", "futures", "us_equity", "hk_equity", "intl_equity", "forex_cfd", "crypto"]
AIProviderKind = Literal[
    "disabled",
    "lmstudio",
    "ollama",
    "llamacpp",
    "openai",
    "anthropic",
    "gemini",
    "openrouter",
    "custom_api",
    "cli",
]
CLIToolKind = Literal["claude", "codex", "gemini", "ollama", "llama-cli", "grok"]


class AIProviderConfig(BaseModel):
    provider: AIProviderKind = "disabled"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    vision_model: str = ""
    cli_tool: CLIToolKind = "claude"
    cli_model_path: str = ""
    enable_vlm_chart_boost: bool = False
    vlm_cooldown_s: float = Field(default=15.0, ge=5.0, le=120.0)
    temperature: float = Field(default=0.2, ge=0.0, le=1.2)
    max_tokens: int = Field(default=700, ge=128, le=4096)

ALLOWED_WHISPER_MODELS = {"tiny", "tiny.en", "base", "base.en", "small", "small.en", "medium", "large-v3", "large-v3-turbo"}
ALLOWED_ASR_ENGINES = {"auto", "faster-whisper", "mlx-whisper"}
ALL_DEFAULT_PLATFORMS = ["youtube", "kick", "twitch", "x", "custom"]


class CustomSymbolEntry(BaseModel):
    symbol: str = Field(min_length=1, max_length=24)
    label: str = Field(default="", max_length=60)
    aliases: list[str] = Field(default_factory=list)
    asset_class: AssetClass = "auto"

    @model_validator(mode="after")
    def _normalize_entry(self) -> "CustomSymbolEntry":
        from backend.instrument_registry import VALID_ASSET_CLASSES, normalize_symbol_code

        canon, inferred = normalize_symbol_code(self.symbol)
        if not canon:
            raise ValueError("Invalid trading symbol")
        self.symbol = canon
        if self.asset_class == "auto" or self.asset_class not in VALID_ASSET_CLASSES:
            self.asset_class = inferred  # type: ignore[assignment]
        self.label = self.label.strip()[:60]
        cleaned_aliases: list[str] = []
        for a in self.aliases:
            tok = str(a or "").strip()[:48]
            if tok and tok not in cleaned_aliases:
                cleaned_aliases.append(tok)
        self.aliases = cleaned_aliases[:12]
        return self


class ConflictDetail(BaseModel):
    field: str
    reason: str
    sources: list[str] = Field(default_factory=list)


class UserSettings(BaseModel):
    ram_cap_gb: int = Field(default=16, ge=8, le=32)
    ram_unlimited: bool = False
    max_tiles: int = Field(default=12, ge=1, le=12)
    layout_mode: LayoutMode = "bento"
    consensus_mode: ConsensusMode = "equal"
    merge_micro_contracts: bool = True  # NQ+MNQ -> NQ
    analysis_mode: AnalysisMode = "full"
    enable_asr: bool = True
    enable_ocr: bool = True
    asr_scope: ModuleScope = "all"
    ocr_scope: ModuleScope = "all"
    global_overlay_enabled: bool = False  # Clean unobstructed chart video by default; 1-click toggle in header!
    three_d_hud_enabled: bool = False
    latency_warn_s: float = Field(default=4.0, ge=1.0, le=30.0)
    latency_alert_s: float = Field(default=7.0, ge=2.0, le=60.0)
    auto_soft_catchup: bool = True
    prefer_lowest_latency_mirror: bool = True
    red_overrides_green: bool = False  # False => green + red border if still in trade while red on day
    show_offline_tiles: bool = False
    cam_only: bool = False
    cam_filter_mode: CamFilterMode = "all"
    consensus_granularity: ConsensusGranularity = "host"
    locale_initialized: bool = False
    ui_language: UILanguage = Field(default_factory=detect_system_ui_language)
    target_timezone: str = Field(default_factory=detect_system_timezone)
    asr_engine: ASREngine = "auto"
    whisper_model: str = "base"
    cookies_from_browser: str | None = None
    filter_platforms: list[str] = Field(default_factory=lambda: list(ALL_DEFAULT_PLATFORMS))
    filter_languages: list[str] = Field(default_factory=list)
    filter_firms: list[str] = Field(default_factory=list)
    filter_asset_classes: list[str] = Field(default_factory=list)
    filter_instruments: list[str] = Field(default_factory=list)
    filter_lights: list[str] = Field(default_factory=list)
    custom_symbols: list[CustomSymbolEntry] = Field(default_factory=list)
    min_subscribers: int = Field(default=0, ge=0)
    ai: AIProviderConfig = Field(default_factory=AIProviderConfig)

    @field_validator("custom_symbols", mode="before")
    @classmethod
    def _coerce_custom_symbols(cls, v: Any) -> list[Any]:
        if not isinstance(v, list):
            return []
        out: list[Any] = []
        seen: set[str] = set()
        from backend.instrument_registry import normalize_symbol_code

        for item in v:
            if len(out) >= 120:
                break
            if isinstance(item, str):
                parts = [p.strip() for p in item.split(":")]
                raw_sym = parts[0]
                lbl = parts[1] if len(parts) >= 2 else ""
                als = [a.strip() for a in lbl.split(",") if a.strip()] if lbl else []
                canon, _ = normalize_symbol_code(raw_sym)
                if not canon or canon in seen:
                    continue
                seen.add(canon)
                out.append({"symbol": canon, "label": lbl, "aliases": als})
            elif isinstance(item, CustomSymbolEntry):
                if item.symbol not in seen:
                    seen.add(item.symbol)
                    out.append(item)
            elif isinstance(item, dict) and item.get("symbol"):
                canon, _ = normalize_symbol_code(str(item.get("symbol")))
                if not canon or canon in seen:
                    continue
                seen.add(canon)
                out.append({**item, "symbol": canon})
        return out

    @field_validator("target_timezone")
    @classmethod
    def _validate_tz(cls, v: str) -> str:
        try:
            ZoneInfo(v)
            return v
        except Exception:
            return detect_system_timezone()

    @field_validator("asr_engine", mode="before")
    @classmethod
    def _validate_asr_engine(cls, v: Any) -> str:
        s = str(v or "auto").strip().lower()
        return s if s in ALLOWED_ASR_ENGINES else "auto"

    @field_validator("whisper_model")
    @classmethod
    def _validate_whisper(cls, v: str) -> str:
        return v if v in ALLOWED_WHISPER_MODELS else "base"

    @model_validator(mode="after")
    def _validate_lag_bounds(self) -> "UserSettings":
        if self.latency_warn_s >= self.latency_alert_s:
            self.latency_alert_s = round(min(60.0, self.latency_warn_s + 2.0), 1)
        return self


class LatencyInfo(BaseModel):
    upstream_lag_s: float | None = None
    client_buffer_lag_s: float = 0.0
    total_lag_s: float | None = None  # Strictly None whenever upstream_lag_s is unknown!
    stream_wall_utc: str | None = None
    is_simulated_drift: bool = False
    state: Literal["live", "warn", "lagging", "unknown"] = "unknown"
    last_sync_utc: str | None = None


class CongruenceInfo(BaseModel):
    score: int | None = Field(default=None, ge=0, le=100)
    level: CongruenceLevel = "！"
    display_text: str = "！ 校準中"
    evidence_chips: list[str] = Field(default_factory=list)
    conflict_reason: str | None = None


class ActionInfo(BaseModel):
    state: ActionState = "！"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    display_text: str = "！ 待偵測"
    signals: list[str] = Field(default_factory=list)
    click_events_10s: int = 0
    cursor_in_dom: bool = False


class WorkerHealth(BaseModel):
    running: bool = False
    pid: int | None = None
    rss_mb: float = 0.0
    restarts: int = 0
    circuit_open: bool = False
    degraded_level: int = 0  # 0=full, 1=reduced_fps, 2=audio_ocr_only, 3=watch_only
    cv_fps: float = 0.0
    source_fps: float | None = None
    playback_fps: float | None = None
    dropped_pct: float | None = None
    frame_time_p95_ms: float | None = None
    stall_count: int = 0
    error: str | None = None


class SubHostState(BaseModel):
    slot_id: str
    label: str
    cam_kind: CamKind = "unknown"
    bbox: list[float] | None = None
    speaking: bool = False
    mouth_activity: float = 0.0
    lip_sync_score: float = 0.0
    speaker_source: str | None = None
    facs_aus: list[str] = Field(default_factory=list)
    face_detected: bool = False
    calibrated: bool = False
    head_euler_deg: list[float] | None = None
    gaze_vec: list[float] | None = None
    ear: float | None = None
    mar: float | None = None
    blink_rate_pm: float | None = None
    cheek_flush_delta: float | None = None
    lip_tension: float | None = None
    congruence_score: int | None = None
    congruence_level: CongruenceLevel = "！"
    instrument: str | None = None
    raw_contract: str | None = None
    direction: DirectionValue = "FLAT"
    position_size: str = "FLAT"
    entry_price: float | None = None
    pnl_text: str | None = None
    is_active_screen: bool = False
    last_quote: str | None = None


class OverlayTelemetry(BaseModel):
    pts_ms: int = 0
    frame_w: int = 480
    frame_h: int = 270
    webcam_roi: list[float] | None = None
    dom_roi: list[float] | None = None
    cam_kind: CamKind = "unknown"
    micro_expression_applicable: bool = True
    face_detected: bool = False
    face_bbox: list[float] | None = None
    face_points_2d: list[list[float]] = Field(default_factory=list)
    face_contours: dict[str, Any] = Field(default_factory=dict)
    eye_tilt_deg: float | None = None
    brow_raise: bool = False
    eye_wide: bool = False
    head_euler_deg: list[float] | None = None
    gaze_vec: list[float] | None = None
    ear: float | None = None
    mar: float | None = None
    blink_rate_pm: float | None = None
    cheek_flush_delta: float | None = None
    lip_tension: float | None = None
    brow_tension: float | None = None
    facs_aus: list[str] = Field(default_factory=list)
    head_nod: bool = False
    pose_points_2d: list[list[float]] = Field(default_factory=list)
    hand_bboxes: list[list[float]] = Field(default_factory=list)
    hand_points_2d: list[list[list[float]]] = Field(default_factory=list)
    motion_metrics: dict[str, Any] = Field(default_factory=dict)
    voice_f0_hz: float | None = None
    voice_baseline_f0_hz: float | None = None
    voice_pitch_delta_pct: float | None = None
    voice_dbfs: float | None = None
    voice_stress_pct: float | None = None
    quiet_pauses_30s: int = 0
    speech_rate_wps: float | None = None
    self_corrections_60s: int = 0
    restarts_60s: int = 0
    speaker_listening_mode: bool = False
    active_speaker_label: str | None = None
    ocr_snippet: str | None = None


class TileState(BaseModel):
    channel_id: str
    channel_name: str
    active_host_name: str
    active_host_id: str | None = None
    subscribers: int = 0
    size_tier: Literal["hero", "medium", "compact"] = "compact"
    pinned: bool = False
    muted_ui: bool = True
    overlay_enabled: bool = True
    is_live: bool = False
    is_upcoming: bool = False
    is_replay_test: bool = False
    source_kind: SourceKind = "unknown"
    active_platform: str | None = None
    platforms: list[str] = Field(default_factory=list)
    active_stream_url: str | None = None
    live_title: str | None = None
    viewer_count: int | None = None
    stream_start_utc: str | None = None
    uptime_s: int | None = None
    upcoming_countdown_s: int | None = None
    schedule_next_utc: str | None = None
    schedule_show: str | None = None
    schedule_next_local: str | None = None
    schedule_next_et: str | None = None
    language: str = "en"
    prop_firms: list[str] = Field(default_factory=list)

    # Core trading state (strict `！` on conflict/ambiguity)
    status: TradeStatus = "OFFLINE"
    status_light: StatusLight = "grey"
    direction: DirectionValue = "FLAT"
    direction_bias: DirectionValue = "FLAT"
    instrument: str = "—"
    asset_class: str = "auto"
    market_profile: MarketProfile = "auto"
    raw_contract: str | None = None
    position_size: str = "FLAT"
    entry_price: float | None = None
    entry_time_utc: str | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    chart_timeframe: str | None = None
    chart_clock: str | None = None
    chart_visual_bias: DirectionValue | None = None
    vlm_last_summary: str | None = None
    vlm_updated_utc: str | None = None
    positions: dict[str, dict[str, Any]] = Field(default_factory=dict)  # Multi-instrument concurrent positions
    evidence_source: EvidenceSource = "none"
    account_type: AccountType = "unknown"
    platform_detected: str = "unknown"
    ingest_engine: str = "init"
    ad_break: bool = False
    is_sim_or_replay: bool = False
    daily_pnl_text: str | None = None
    trade_realized_pnl_text: str | None = None
    day_realized_pnl_text: str | None = None
    unrealized_pnl_text: str | None = None
    in_trade_while_red: bool = False
    conflicts: list[ConflictDetail] = Field(default_factory=list)

    # Multimodal intelligence
    asr_override: bool | None = None  # None = follow global policy; True = force ON; False = force OFF
    ocr_override: bool | None = None
    asr_active: bool = True
    ocr_active: bool = True
    cam_kind: CamKind = "unknown"
    cam_kind_override: CamKind | None = None
    sub_hosts: list[SubHostState] = Field(default_factory=list)
    prediction_hit_rate: float | None = None
    prediction_hits: int = 0
    prediction_misses: int = 0
    i_told_you_verified: int = 0
    i_told_you_unverified: int = 0
    congruence: CongruenceInfo = Field(default_factory=CongruenceInfo)
    action: ActionInfo = Field(default_factory=ActionInfo)
    latency: LatencyInfo = Field(default_factory=LatencyInfo)
    worker: WorkerHealth = Field(default_factory=WorkerHealth)
    overlay: OverlayTelemetry = Field(default_factory=OverlayTelemetry)
    last_utterance: str | None = None
    last_utterance_utc: str | None = None
    last_updated_utc: str | None = None
    ocr_updated_utc: str | None = None


class CustomChannelCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    url: str = Field(min_length=4, max_length=600)
    platform: PlatformKind = "youtube"
    subscribers: int = Field(default=0, ge=0, le=50_000_000)
    language: str = "en"
    market_profile: MarketProfile = "auto"
    prop_firms: list[str] = Field(default_factory=list)
    default_instruments: list[str] = Field(default_factory=list)

    @field_validator("default_instruments", mode="before")
    @classmethod
    def _clean_default_instruments(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return []
        from backend.instrument_registry import STATIC_MICRO_TO_CANONICAL, normalize_symbol_code

        out: list[str] = []
        for raw in v:
            s = str(raw or "").strip()
            if not s or s in ("—", "！"):
                continue
            canon, _ = normalize_symbol_code(s)
            canon = STATIC_MICRO_TO_CANONICAL.get(canon, canon)
            if canon and canon not in out:
                out.append(canon)
        return out[:8]

    @field_validator("language")
    @classmethod
    def _validate_language(cls, v: str) -> str:
        return normalize_channel_language(v)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, v: str) -> str:
        s = v.strip()
        if not (s.startswith("https://") or s.startswith("http://")):
            raise ValueError("URL 必須以 https:// 或 http:// 開頭")
        return s


class ROIConfig(BaseModel):
    webcam_roi: list[float] | None = None
    dom_roi: list[float] | None = None
    clear_webcam_roi: bool = False
    clear_dom_roi: bool = False

    @field_validator("webcam_roi", "dom_roi")
    @classmethod
    def _validate_roi(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return None
        if len(v) != 4:
            raise ValueError("ROI 必須包含 4 個歸一化數值 [x, y, w, h]")
        x, y, w, h = [float(val) for val in v]
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.02 <= w <= 1.0 and 0.02 <= h <= 1.0):
            raise ValueError("ROI 座標超出有效範圍 [0..1]")
        return [round(x, 4), round(y, 4), round(min(1.0 - x, w), 4), round(min(1.0 - y, h), 4)]


class ManualTradeResolution(BaseModel):
    outcome: Literal["WIN", "LOSS", "BREAKEVEN", "！"]
    pnl_usd: float | None = None
    clear_pnl: bool = False
    note: str | None = None
    scope: Literal["session", "all"] = "session"
    source_filter: str = "live"


class ManualLiveOverride(BaseModel):
    direction: Literal["LONG", "SHORT", "FLAT"]
    instrument: str | None = None
    position_size: str | None = None
    clear_conflicts: bool = True
    note: str | None = None
