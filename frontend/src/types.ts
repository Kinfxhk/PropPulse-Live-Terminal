export type StatusLight = "green" | "yellow" | "red" | "grey" | "conflict";
export type TradeStatus = "IN_TRADE" | "WATCHING" | "RED_DAY" | "OFFLINE" | "UNCERTAIN";
export type DirectionValue = "LONG" | "SHORT" | "FLAT" | "！";
export type ActionState = "IDLE_CHAT" | "PLAYING_MOUSE" | "STALKING_ENTRY" | "ORDER_CLICK" | "！";
export type CongruenceLevel = "HIGH" | "MEDIUM" | "LOW" | "！";
export type SourceKind = "live" | "replay" | "synthetic" | "unknown";
export type EvidenceSource = "none" | "verbal" | "ocr" | "matched" | "conflict" | "manual";
export type AccountType = "live" | "funded" | "eval" | "sim" | "replay" | "unknown";
export type LayoutMode = "bento" | "grid" | "focus";
export type ConsensusMode = "equal" | "smart";
export type AnalysisMode = "full" | "audio_ocr" | "watch_only";
export type ModuleScope = "all" | "hero_medium" | "hero_only" | "off";
export type CamKind = "human_real" | "avatar_2d_vtuber" | "static_logo" | "no_cam" | "unknown";
export type CamFilterMode = "all" | "human_only" | "cam_or_vtuber";
export type ConsensusGranularity = "channel" | "host";
export type UILanguage = "zh" | "en";
export type ASREngine = "auto" | "faster-whisper" | "mlx-whisper";
export type PlatformKind = "youtube" | "kick" | "twitch" | "x" | "custom";
export type AssetClass =
  | "auto"
  | "futures"
  | "us_etf"
  | "us_stock"
  | "hk_stock"
  | "intl_equity"
  | "forex_cfd"
  | "crypto";
export type MarketProfile =
  | "auto"
  | "futures"
  | "us_equity"
  | "hk_equity"
  | "intl_equity"
  | "forex_cfd"
  | "crypto";
export type AIProviderKind =
  | "disabled"
  | "lmstudio"
  | "ollama"
  | "llamacpp"
  | "openai"
  | "anthropic"
  | "gemini"
  | "openrouter"
  | "custom_api"
  | "cli";
export type CLIToolKind = "claude" | "codex" | "gemini" | "ollama" | "llama-cli" | "grok";

export interface AIProviderConfig {
  provider: AIProviderKind;
  base_url: string;
  api_key: string;
  has_api_key?: boolean;
  model: string;
  vision_model: string;
  cli_tool: CLIToolKind;
  cli_model_path: string;
  enable_vlm_chart_boost: boolean;
  vlm_cooldown_s: number;
  temperature: number;
  max_tokens: number;
}

export interface AIDiscoveryResult {
  servers: Record<string, { online: boolean; base_url: string; models: string[]; status: string }>;
  clis: { tool: CLIToolKind; installed: boolean; binary_name: string; supports_vision: boolean }[];
  recommended: { provider: AIProviderKind; base_url?: string; model?: string; cli_tool?: CLIToolKind } | null;
  default_urls: Record<string, string>;
}

export interface AIChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp_utc: string;
  meta?: { provider?: string; model?: string; latency_ms?: number };
  offline_fallback?: boolean;
}

export interface CustomSymbolEntry {
  symbol: string;
  label: string;
  aliases: string[];
  asset_class: AssetClass;
}

export interface InstrumentCatalogItem {
  canonical: string;
  name: string;
  zh_name: string;
  asset_class: AssetClass;
  category: string;
  custom?: boolean;
}

export interface ConflictDetail {
  field: string;
  reason: string;
  sources: string[];
}

export interface UserSettings {
  ram_cap_gb: number;
  ram_unlimited?: boolean;
  max_tiles: number;
  layout_mode: LayoutMode;
  consensus_mode: ConsensusMode;
  merge_micro_contracts: boolean;
  analysis_mode: AnalysisMode;
  enable_asr?: boolean;
  enable_ocr?: boolean;
  asr_scope?: ModuleScope;
  ocr_scope?: ModuleScope;
  global_overlay_enabled: boolean;
  three_d_hud_enabled: boolean;
  latency_warn_s: number;
  latency_alert_s: number;
  auto_soft_catchup: boolean;
  prefer_lowest_latency_mirror: boolean;
  red_overrides_green: boolean;
  show_offline_tiles: boolean;
  cam_only: boolean;
  cam_filter_mode?: CamFilterMode;
  consensus_granularity?: ConsensusGranularity;
  locale_initialized?: boolean;
  ui_language?: UILanguage;
  target_timezone: string;
  asr_engine?: ASREngine;
  whisper_model: string;
  cookies_from_browser: string | null;
  filter_platforms: string[];
  filter_languages: string[];
  filter_firms: string[];
  filter_asset_classes?: string[];
  filter_instruments: string[];
  filter_lights: string[];
  custom_symbols?: CustomSymbolEntry[];
  min_subscribers: number;
  ai?: AIProviderConfig;
}

export interface LatencyInfo {
  upstream_lag_s: number | null;
  client_buffer_lag_s: number;
  total_lag_s: number | null;
  stream_wall_utc: string | null;
  is_simulated_drift?: boolean;
  state: "live" | "warn" | "lagging" | "unknown";
  last_sync_utc: string | null;
}

export interface CongruenceInfo {
  score: number | null;
  level: CongruenceLevel;
  display_text: string;
  evidence_chips: string[];
  conflict_reason: string | null;
}

export interface ActionInfo {
  state: ActionState;
  confidence: number;
  display_text: string;
  signals: string[];
  click_events_10s: number;
  cursor_in_dom: boolean;
}

export interface WorkerHealth {
  running: boolean;
  pid: number | null;
  rss_mb: number;
  restarts: number;
  circuit_open: boolean;
  degraded_level: number;
  cv_fps: number;
  source_fps?: number | null;
  playback_fps?: number | null;
  dropped_pct?: number | null;
  frame_time_p95_ms?: number | null;
  stall_count?: number;
  error: string | null;
}

export interface PlaybackMetrics {
  renderedFps: number;
  sourceFps?: number;
  droppedPct: number;
  frameTimeP95Ms: number;
  bufferSec: number;
  stallCount: number;
  visible?: boolean;
}

export interface SubHostState {
  slot_id: string;
  label: string;
  cam_kind: CamKind;
  bbox: number[] | null;
  speaking: boolean;
  mouth_activity: number;
  lip_sync_score?: number;
  speaker_source?: string | null;
  facs_aus?: string[];
  face_detected: boolean;
  calibrated: boolean;
  head_euler_deg: number[] | null;
  gaze_vec: number[] | null;
  ear: number | null;
  mar: number | null;
  blink_rate_pm: number | null;
  cheek_flush_delta: number | null;
  lip_tension: number | null;
  congruence_score: number | null;
  congruence_level: CongruenceLevel;
  instrument: string | null;
  raw_contract?: string | null;
  direction: DirectionValue;
  position_size: string;
  entry_price?: number | null;
  pnl_text?: string | null;
  is_active_screen?: boolean;
  last_quote: string | null;
}

export interface FaceContours {
  left_brow?: number[][];
  right_brow?: number[][];
  left_eye?: number[][];
  right_eye?: number[][];
  left_iris?: number[];
  right_iris?: number[];
  outer_lip?: number[][];
}

export interface OverlayTelemetry {
  pts_ms: number;
  frame_w: number;
  frame_h: number;
  webcam_roi: number[] | null;
  dom_roi: number[] | null;
  cam_kind?: CamKind;
  micro_expression_applicable?: boolean;
  face_detected: boolean;
  face_bbox: number[] | null;
  face_points_2d: number[][];
  face_contours?: FaceContours;
  eye_tilt_deg?: number | null;
  brow_raise?: boolean;
  eye_wide?: boolean;
  head_euler_deg: number[] | null;
  gaze_vec: number[] | null;
  ear: number | null;
  mar: number | null;
  blink_rate_pm: number | null;
  cheek_flush_delta: number | null;
  lip_tension: number | null;
  brow_tension: number | null;
  facs_aus?: string[];
  head_nod?: boolean;
  pose_points_2d: number[][];
  hand_bboxes: number[][];
  hand_points_2d?: number[][][];
  motion_metrics?: {
    lean_pct?: number;
    motion_energy?: number;
    wrist_speed?: number;
    recoil_back?: boolean;
    hands_up?: boolean;
    hand_gesture?: string | null;
  };
  voice_f0_hz: number | null;
  voice_baseline_f0_hz?: number | null;
  voice_pitch_delta_pct?: number | null;
  voice_dbfs?: number | null;
  voice_stress_pct: number | null;
  quiet_pauses_30s?: number;
  speech_rate_wps?: number | null;
  self_corrections_60s?: number;
  restarts_60s?: number;
  speaker_listening_mode?: boolean;
  active_speaker_label?: string | null;
  ocr_snippet: string | null;
}

export interface TileState {
  channel_id: string;
  channel_name: string;
  active_host_name: string;
  active_host_id: string | null;
  subscribers: number;
  size_tier: "hero" | "medium" | "compact";
  pinned: boolean;
  muted_ui: boolean;
  overlay_enabled: boolean;
  is_live: boolean;
  is_upcoming: boolean;
  is_replay_test: boolean;
  source_kind?: SourceKind;
  active_platform: string | null;
  platforms?: string[];
  active_stream_url: string | null;
  live_title: string | null;
  viewer_count: number | null;
  stream_start_utc: string | null;
  uptime_s: number | null;
  upcoming_countdown_s: number | null;
  schedule_next_local: string | null;
  schedule_next_et: string | null;
  language: string;
  prop_firms: string[];
  status: TradeStatus;
  status_light: StatusLight;
  direction: DirectionValue;
  direction_bias: DirectionValue;
  instrument: string;
  asset_class?: string;
  market_profile?: MarketProfile;
  raw_contract: string | null;
  position_size: string;
  entry_price?: number | null;
  entry_time_utc?: string | null;
  stop_loss?: number | null;
  take_profit?: number | null;
  chart_timeframe?: string | null;
  chart_clock?: string | null;
  chart_visual_bias?: DirectionValue | null;
  vlm_last_summary?: string | null;
  vlm_updated_utc?: string | null;
  positions?: Record<
    string,
    {
      direction: string;
      size: string;
      raw_contract?: string | null;
      entry_price?: number | null;
      stop_loss?: number | null;
      take_profit?: number | null;
      entry_time_utc?: string | null;
    }
  >;
  evidence_source?: EvidenceSource | string;
  account_type?: AccountType;
  platform_detected?: string;
  ingest_engine?: string;
  ad_break?: boolean;
  is_sim_or_replay?: boolean;
  daily_pnl_text: string | null;
  trade_realized_pnl_text?: string | null;
  day_realized_pnl_text?: string | null;
  unrealized_pnl_text?: string | null;
  in_trade_while_red: boolean;
  conflicts: ConflictDetail[];
  asr_override?: boolean | null;
  ocr_override?: boolean | null;
  asr_active?: boolean;
  ocr_active?: boolean;
  cam_kind?: CamKind;
  cam_kind_override?: CamKind | null;
  sub_hosts?: SubHostState[];
  prediction_hit_rate?: number | null;
  prediction_hits?: number;
  prediction_misses?: number;
  i_told_you_verified?: number;
  i_told_you_unverified?: number;
  congruence: CongruenceInfo;
  action: ActionInfo;
  latency: LatencyInfo;
  worker: WorkerHealth;
  overlay: OverlayTelemetry;
  last_utterance: string | null;
  last_utterance_utc: string | null;
  last_updated_utc?: string | null;
  ocr_updated_utc?: string | null;
}

export interface ConsensusTraderEntry {
  channel_id: string;
  name: string;
  subscribers?: number;
  status_light: StatusLight;
  position_size?: string;
  raw_contract?: string | null;
  evidence_source?: string;
  is_in_trade?: boolean;
  congruence_score?: number | null;
  weight?: number;
  reason?: string;
}

export interface InstrumentConsensus {
  instrument: string;
  zh_name: string;
  en_name?: string;
  asset_class?: string;
  total_traders: number;
  bull_count: number;
  bear_count: number;
  flat_count: number;
  uncertain_count: number;
  bull_pct: number;
  bear_pct: number;
  flat_pct: number;
  in_trade_count: number;
  in_trade_bull?: number;
  in_trade_bear?: number;
  bias_bull?: number;
  bias_bear?: number;
  directional_coverage_pct?: number;
  verdict: DirectionValue;
  verdict_note?: string;
  bull_traders: ConsensusTraderEntry[];
  bear_traders: ConsensusTraderEntry[];
  flat_traders: ConsensusTraderEntry[];
  uncertain_traders: ConsensusTraderEntry[];
}

export interface ConsensusPayload {
  mode: ConsensusMode;
  merge_micro_contracts: boolean;
  source_scope?: string;
  excluded_non_live?: number;
  active_live_tiles: number;
  instruments: InstrumentConsensus[];
  global_uncertain: { channel_id: string; trader: string; reason: string }[];
}

export interface UtteranceItem {
  id: string;
  timestamp_utc: string;
  stream_pts_ms: number;
  channel_id: string;
  trader_name: string;
  language: string;
  text: string;
  instrument: string;
  direction: DirectionValue;
  status_light: StatusLight;
  congruence_score: number | null;
  congruence_level: CongruenceLevel;
  is_trade_related: boolean;
  conflict_reason: string | null;
  speaker_source?: string | null;
  speaker_confidence?: number | null;
  source_kind?: SourceKind;
}

export interface JudgmentItem {
  id: string;
  timestamp_utc: string;
  stream_wall_utc: string | null;
  channel_id: string;
  trader_name: string;
  instrument: string;
  status_light: StatusLight;
  face_detected: boolean;
  action_state: ActionState;
  congruence_score: number | null;
  congruence_level: CongruenceLevel;
  headline: string;
  commentary: string;
  metrics: string[];
  is_alert: boolean;
  source_kind?: SourceKind;
}

export interface ChannelSummary {
  channel_id: string;
  channel_name: string;
  active_host_name: string;
  subscribers: number;
  is_live: boolean;
  is_upcoming: boolean;
  upcoming_countdown_s: number | null;
  stream_start_utc?: string | null;
  schedule_next_utc?: string | null;
  schedule_show?: string | null;
  schedule_next_local: string | null;
  schedule_next_et: string | null;
  source_kind?: SourceKind;
  pinned: boolean;
  asr_override?: boolean | null;
  ocr_override?: boolean | null;
  asr_active?: boolean;
  ocr_active?: boolean;
  status_light: StatusLight;
  active_platform: string | null;
  platforms?: string[];
  language: string;
  prop_firms: string[];
  live_title: string | null;
}

export interface MemoryInfo {
  total_gb?: number;
  reclaimable_gb?: number;
  app_tree_gb?: number;
  ram_cap_gb?: number | null;
  ram_unlimited?: boolean;
  cap_ratio_pct?: number | null;
  swap_percent?: number;
  shed_level?: number;
  ram_shed_level?: number;
  playback_shed_level?: number;
  worst_dropped_pct?: number;
  probe_method?: string;
}

export interface ASRStats {
  chunks_processed: number;
  avg_ms: number;
  p95_ms?: number;
  avg_queue_ms?: number;
  pending_chunks?: number;
  dropped_stale?: number;
  vad_backend?: string;
  backend: string;
  requested_engine?: ASREngine;
  active_engine?: string;
  fallback_active?: boolean;
  fallback_code?: string | null;
  fallback_reason?: string | null;
  apple_silicon?: boolean;
  available_engines?: string[];
  model: string;
}

export interface AIWarmupState {
  state: "idle" | "warming" | "ready" | "error";
  provider: string;
  model: string;
  started_utc?: string | null;
  ready_utc?: string | null;
  latency_ms?: number | null;
  error?: string | null;
  is_local?: boolean;
}

export interface StateSnapshot {
  server_utc: string;
  offline?: boolean;
  demo_active: boolean;
  last_discovery_utc: string | null;
  memory: MemoryInfo;
  asr_stats: ASRStats;
  ai_warmup?: AIWarmupState;
  settings: UserSettings;
  instruments_catalog?: InstrumentCatalogItem[];
  consensus: ConsensusPayload;
  visible_tiles: TileState[];
  all_channels_summary: ChannelSummary[];
}

export interface ScorecardLeader {
  channel_id: string;
  trader_name: string;
  source_kind?: SourceKind;
  observed_minutes: number;
  avg_congruence: number | null;
  order_clicks: number;
  contradictions: number;
  red_day_flagged: boolean;
  wins: number;
  losses: number;
  breakeven: number;
  unresolved: number;
  open_trades: number;
  total_trades?: number;
  observed_pnl_usd: number;
  pnl_known_count: number;
  win_rate_pct: number | null;
  unresolved_ratio_pct?: number;
}

export interface ObservedTrade {
  id: string;
  channel_id: string;
  trader_name: string;
  instrument: string;
  direction: string;
  position_size: string | null;
  opened_utc: string;
  closed_utc: string | null;
  outcome: "OPEN" | "WIN" | "LOSS" | "BREAKEVEN" | "！";
  pnl_usd: number | null;
  pnl_scope?: string;
  congruence_at_entry: number | null;
  evidence: string | null;
  manual_override: number;
}

export interface ScorecardPayload {
  session_id: string;
  trading_day_et?: string;
  scope: "session" | "all";
  source_filter?: string;
  total_trades_count?: number;
  trades_offset?: number;
  trades_limit?: number;
  disclaimer: string;
  leaderboard: ScorecardLeader[];
  recent_trades: ObservedTrade[];
}

export interface OracleLeaderboardRow {
  channel_id: string;
  trader_name: string;
  source_kind: SourceKind;
  hits: number;
  misses: number;
  flats: number;
  pending: number;
  uncertain: number;
  total_calls: number;
  hit_rate_pct: number | null;
  avg_move_pct: number | null;
  verified_i_told_you: number;
  hindsight_brags: number;
  flip_caught: number;
  total_i_told_you: number;
}

export interface PredictionItem {
  id: string;
  channel_id: string;
  trader_name: string;
  instrument: string;
  direction: string;
  target_price: number | null;
  entry_price: number | null;
  checked_price: number | null;
  move_pts: number | null;
  move_pct: number | null;
  horizon_label: string | null;
  quote_text: string;
  called_utc: string;
  checked_utc: string | null;
  outcome: "PENDING" | "HIT" | "MISS" | "FLAT" | "！";
  manual_override: number;
  source_kind: SourceKind;
}

export interface IToldYouEvent {
  id: string;
  channel_id: string;
  trader_name: string;
  instrument: string;
  claim_quote: string;
  verdict: "VERIFIED_ORACLE" | "FLIP_CAUGHT" | "WRONG_CALL_BRAG" | "UNVERIFIED_BRAG" | "PRIOR_CALL_UNCONFIRMED";
  verdict_detail: string;
  linked_prediction_id: string | null;
  linked_quote: string | null;
  move_pts: number | null;
  timestamp_utc: string;
  source_kind: SourceKind;
}

export interface OraclePayload {
  session_id: string;
  trading_day_et?: string;
  scope: "session" | "all";
  source_filter: string;
  leaderboard: OracleLeaderboardRow[];
  recent_predictions: PredictionItem[];
  recent_i_told_you: IToldYouEvent[];
}
