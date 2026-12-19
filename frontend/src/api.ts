import type { AIDiscoveryResult, AIProviderConfig, AIWarmupState, OraclePayload, ScorecardPayload, UserSettings, UtteranceItem } from "./types";

const DEFAULT_TIMEOUT_MS = 12_000;

async function req<T>(url: string, init?: RequestInit & { timeoutMs?: number }): Promise<T> {
  const timeoutMs = init?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const ctrl = new AbortController();
  const extSignal = init?.signal;

  const onExtAbort = () => ctrl.abort();
  if (extSignal) {
    if (extSignal.aborted) ctrl.abort();
    else extSignal.addEventListener("abort", onExtAbort, { once: true });
  }
  const timer = window.setTimeout(() => ctrl.abort(), timeoutMs);

  try {
    const res = await fetch(url, { ...init, signal: ctrl.signal });
    if (!res.ok) {
      const txt = await res.text().catch(() => res.statusText);
      let friendly = txt || res.statusText || `HTTP ${res.status}`;
      try {
        const parsed = JSON.parse(txt);
        if (parsed && typeof parsed === "object") {
          if (typeof parsed.detail === "string" && parsed.detail.trim()) {
            friendly = parsed.detail.trim();
          } else if (Array.isArray(parsed.detail) && parsed.detail[0]?.msg) {
            friendly = String(parsed.detail[0].msg);
          } else if (typeof parsed.error === "string" && parsed.error.trim()) {
            friendly = parsed.error.trim();
          }
        }
      } catch {
        // non-JSON response body
      }
      throw new Error(friendly);
    }
    return await res.json();
  } finally {
    window.clearTimeout(timer);
    if (extSignal) extSignal.removeEventListener("abort", onExtAbort);
  }
}

const enc = (s: string) => encodeURIComponent(s);

export const api = {
  bootstrap: (signal?: AbortSignal) => req<any>("/api/bootstrap", { signal }),
  scanDiscovery: () => req<any>("/api/discovery/scan", { method: "POST", timeoutMs: 35_000 }),
  updateSettings: (s: UserSettings) =>
    req<UserSettings>("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(s),
    }),
  pinSlot: (cid: string, pinned: boolean) =>
    req<any>(`/api/slots/${enc(cid)}/pin?pinned=${pinned}`, { method: "POST" }),
  muteSlot: (cid: string, muted: boolean, solo = false) =>
    req<any>(`/api/slots/${enc(cid)}/mute?muted=${muted}&solo=${solo}`, { method: "POST" }),
  muteAll: () => req<any>("/api/slots/mute_all", { method: "POST" }),
  toggleTileOverlay: (cid: string, enabled: boolean) =>
    req<any>(`/api/slots/${enc(cid)}/overlay?enabled=${enabled}`, { method: "POST" }),
  setSlotModules: (cid: string, payload: { asr_enabled?: boolean | null; ocr_enabled?: boolean | null }) =>
    req<{ channel_id: string; asr_override: boolean | null; ocr_override: boolean | null; asr_active: boolean; ocr_active: boolean }>(
      `/api/slots/${enc(cid)}/modules`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),
  setSlotLanguage: (cid: string, language: string) =>
    req<{ channel_id: string; language: string }>(`/api/slots/${enc(cid)}/language`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language }),
    }),
  resyncSlot: (cid: string) => req<any>(`/api/slots/${enc(cid)}/resync`, { method: "POST" }),
  syncAllLatency: () => req<any>("/api/latency/sync_all", { method: "POST" }),
  restartSlot: (cid: string) => req<any>(`/api/slots/${enc(cid)}/restart`, { method: "POST" }),
  updateRoi: (
    cid: string,
    webcam_roi: number[] | null,
    dom_roi: number[] | null,
    opts?: { clear_webcam_roi?: boolean; clear_dom_roi?: boolean }
  ) =>
    req<any>(`/api/slots/${enc(cid)}/roi`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        webcam_roi,
        dom_roi,
        clear_webcam_roi: Boolean(opts?.clear_webcam_roi),
        clear_dom_roi: Boolean(opts?.clear_dom_roi),
      }),
    }),
  manualOverrideSlot: (
    cid: string,
    payload: {
      direction: "LONG" | "SHORT" | "FLAT";
      instrument?: string | null;
      position_size?: string | null;
      clear_conflicts?: boolean;
      note?: string;
    }
  ) =>
    req<any>(`/api/slots/${enc(cid)}/manual_override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  addCustomChannel: (payload: {
    name: string;
    url: string;
    platform: string;
    subscribers: number;
    language: string;
    market_profile?: string;
    prop_firms: string[];
    default_instruments: string[];
  }) =>
    req<any>("/api/channels/custom", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs: 25_000,
    }),
  deleteCustomChannel: (cid: string) =>
    req<any>(`/api/channels/custom/${enc(cid)}`, { method: "DELETE" }),
  exportChannels: () => req<{ version: string; channels: any[] }>("/api/channels/export"),
  exportChannelsText: async (): Promise<string> => {
    const res = await fetch("/api/channels/export.txt");
    if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
    return await res.text();
  },
  importChannels: (channels: any[]) =>
    req<{ ok: boolean; imported: number; skipped: number; channel_ids: string[] }>("/api/channels/import", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ channels }),
    }),
  importChannelsText: (text: string) =>
    req<{ ok: boolean; imported: number; skipped: number; channel_ids: string[] }>("/api/channels/import_text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    }),
  exportFullBackup: () =>
    req<{ version: string; kind: string; exported_utc: string; channels: any[]; overrides: Record<string, any>; settings: any }>(
      "/api/backup/export"
    ),
  restoreFullBackup: (payload: Record<string, any>) =>
    req<{ ok: boolean; imported_channels: number; skipped_channels: number; restored_overrides: number; restored_settings: boolean }>(
      "/api/backup/restore",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }
    ),
  setSlotCamKind: (cid: string, cam_kind: string) =>
    req<any>(`/api/slots/${enc(cid)}/cam_kind`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cam_kind }),
    }),
  getOracle: (
    scope: "session" | "all" = "session",
    source: "live" | "replay" | "synthetic" | "all" = "live",
    opts?: { limit?: number; offset?: number; signal?: AbortSignal }
  ) => {
    const q = new URLSearchParams({
      scope,
      source,
      limit: String(opts?.limit ?? 80),
      offset: String(opts?.offset ?? 0),
    });
    return req<OraclePayload>(`/api/oracle?${q.toString()}`, { signal: opts?.signal });
  },
  resolvePrediction: (
    predId: string,
    outcome: "HIT" | "MISS" | "FLAT" | "！",
    scope: "session" | "all" = "session",
    source: "live" | "replay" | "synthetic" | "all" = "live"
  ) =>
    req<any>(`/api/oracle/predictions/${enc(predId)}/resolve`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ outcome, scope, source }),
    }),
  getSpeechFeed: (params?: { channel_id?: string; instrument?: string; trade_only?: boolean; conflicts_only?: boolean }) => {
    const q = new URLSearchParams();
    if (params?.channel_id) q.set("channel_id", params.channel_id);
    if (params?.instrument) q.set("instrument", params.instrument);
    if (params?.trade_only) q.set("trade_only", "true");
    if (params?.conflicts_only) q.set("conflicts_only", "true");
    return req<{ items: UtteranceItem[] }>(`/api/speech_feed?${q.toString()}`);
  },
  getScorecard: (
    scope: "session" | "all" = "session",
    sourceFilter: "live" | "replay" | "synthetic" | "all" = "live",
    opts?: { limit?: number; offset?: number; signal?: AbortSignal }
  ) => {
    const q = new URLSearchParams({
      scope,
      source_filter: sourceFilter,
      trades_limit: String(opts?.limit ?? 100),
      trades_offset: String(opts?.offset ?? 0),
    });
    return req<ScorecardPayload>(`/api/scorecard?${q.toString()}`, { signal: opts?.signal });
  },
  resolveTrade: (
    tradeId: string,
    outcome: "WIN" | "LOSS" | "BREAKEVEN" | "！",
    pnl_usd?: number | null,
    note?: string,
    sourceFilter: "live" | "replay" | "synthetic" | "all" = "live",
    scope: "session" | "all" = "session",
    clearPnl = false
  ) =>
    req<any>(`/api/scorecard/trade/${enc(tradeId)}/resolve?scope=${scope}&source_filter=${sourceFilter}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        outcome,
        pnl_usd: pnl_usd ?? null,
        clear_pnl: clearPnl,
        note,
        scope,
        source_filter: sourceFilter,
      }),
    }),
  resetScorecard: (sourceFilter: "live" | "replay" | "synthetic" | "all" = "live") =>
    req<any>(`/api/scorecard/reset?source_filter=${sourceFilter}`, { method: "POST" }),
  startDemo: (count = 8) => req<any>(`/api/demo/start?count=${count}`, { method: "POST" }),
  stopDemo: () => req<any>("/api/demo/stop", { method: "POST" }),
  discoverAI: () => req<AIDiscoveryResult>("/api/ai/discover", { timeoutMs: 8_000 }),
  warmupAI: (force = false) =>
    req<AIWarmupState>(`/api/ai/warmup?force=${force ? "true" : "false"}`, {
      method: "POST",
      timeoutMs: 8_000,
    }),
  testAI: (cfg?: Partial<AIProviderConfig>) =>
    req<{ ok: boolean; reply?: string; error?: string; meta?: { provider: string; model: string; latency_ms: number } }>(
      "/api/ai/test",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(cfg || {}),
        timeoutMs: 25_000,
      }
    ),
  aiChat: (payload: {
    question: string;
    channel_id?: string | null;
    window_minutes?: number;
    history?: { role: "user" | "assistant"; content: string }[];
    lang?: string;
  }) =>
    req<{
      answer: string;
      meta?: { provider?: string; model?: string; latency_ms?: number };
      offline_fallback?: boolean;
      context_stats?: {
        scope_label: string;
        window_minutes: number;
        tiles_count: number;
        utterances_count: number;
        judgments_count: number;
        predictions_count: number;
      };
    }>("/api/ai/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      timeoutMs: 55_000,
    }),
  vlmInspectSlot: (cid: string) =>
    req<{ ok: boolean; channel_id: string; vlm: any }>(`/api/slots/${enc(cid)}/vlm_inspect`, {
      method: "POST",
      timeoutMs: 55_000,
    }),
};

export function fmtSubs(n: number): string {
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(n >= 100_000 ? 0 : 1)}K`;
  return String(n);
}

export function fmtCountdown(sec: number | null, lang: "zh" | "en" = "zh"): string {
  if (sec === null) return "";
  if (sec <= 0) return lang === "en" ? "Pending" : "待確認";
  if (sec < 60) return `${Math.max(1, Math.floor(sec))}s`;
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  if (h > 0) return `${h}h ${m}m`;
  return `${m}m`;
}
