import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Flame, Headphones, Loader2, Search, Send, Settings, Sparkles, Trash2, X } from "lucide-react";
import { api } from "../api";
import { bi, detectBrowserTimezone, tServerText, type UILang } from "../i18n";
import type { AIChatMessage, AIProviderConfig, AIWarmupState, JudgmentItem, TileState, UtteranceItem } from "../types";

export type DockTab = "judgments" | "speech" | "all" | "ai_chat";

interface Props {
  lang?: UILang;
  items: UtteranceItem[];
  judgments: JudgmentItem[];
  visibleTiles?: TileState[];
  aiConfig?: AIProviderConfig;
  aiWarmup?: AIWarmupState;
  serverUtc?: string;
  activeTab: DockTab;
  targetTimezone: string;
  onChangeTab: (tab: DockTab) => void;
  onClose: () => void;
  onHighlightTile: (channelId: string) => void;
  onSoloChannel: (channelId: string) => void;
  onOpenAISettings?: () => void;
}

const LIGHT_VAR: Record<string, string> = {
  green: "var(--up)",
  yellow: "var(--warn)",
  red: "var(--down)",
  conflict: "var(--conflict)",
  grey: "var(--off)",
};

function fmtFullDateTime(iso: string | null | undefined, tz: string): string {
  if (!iso) return "";
  try {
    return new Intl.DateTimeFormat("sv-SE", {
      timeZone: tz || detectBrowserTimezone() || "America/New_York",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).format(new Date(iso));
  } catch {
    return iso.slice(11, 19);
  }
}

export const SpeechFeedPanel: React.FC<Props> = ({
  lang = "zh",
  items,
  judgments,
  visibleTiles = [],
  aiConfig,
  aiWarmup,
  serverUtc,
  activeTab,
  targetTimezone,
  onChangeTab,
  onClose,
  onHighlightTile,
  onSoloChannel,
  onOpenAISettings,
}) => {
  const [query, setQuery] = useState("");
  const [tradeOnly, setTradeOnly] = useState(false);
  const [alertsOnly, setAlertsOnly] = useState(false);
  const [selectedTrader, setSelectedTrader] = useState<string>("ALL");

  // AI Desk Copilot Chat state (M06: strictly isolated per (channel scope, time window)!)
  const [chatScope, setChatScope] = useState<string>("ALL");
  const [chatWindowMin, setChatWindowMin] = useState<number>(15);
  const [chatInput, setChatInput] = useState("");
  const [chatLoadingKey, setChatLoadingKey] = useState<string | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const [chatThreads, setChatThreads] = useState<Record<string, AIChatMessage[]>>({});
  const [nowTick, setNowTick] = useState<number>(() => Date.now());
  const [warmupTriggering, setWarmupTriggering] = useState(false);
  const chatStartedAtRef = useRef<number>(0);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  const chatThreadKey = `${chatScope}::${chatWindowMin}`;
  const chatLoading = chatLoadingKey !== null;
  const chatLoadingForCurrentScope = chatLoadingKey === chatThreadKey;

  const isLocalAIProvider =
    aiConfig?.provider === "ollama" || aiConfig?.provider === "lmstudio" || aiConfig?.provider === "llamacpp";
  const isWarmingUp = aiWarmup?.state === "warming";

  // 1-second lightweight ticker ONLY when warming up or generating an AI reply (0 idle timers!)
  useEffect(() => {
    if (!isWarmingUp && !chatLoading) return;
    setNowTick(Date.now());
    const id = window.setInterval(() => setNowTick(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [isWarmingUp, chatLoading]);

  // M9: Anchor server-origin started_utc against server_utc so browser clock skew never inflates or freezes elapsed seconds!
  const serverSkewMs = useMemo(() => {
    if (!serverUtc) return 0;
    const sMs = Date.parse(serverUtc);
    return Number.isNaN(sMs) ? 0 : Date.now() - sMs;
  }, [serverUtc]);

  const warmupElapsedS = (() => {
    if (!isWarmingUp || !aiWarmup?.started_utc) return 0;
    const ms = Date.parse(aiWarmup.started_utc);
    return Number.isNaN(ms) ? 0 : Math.max(0, Math.floor((nowTick - serverSkewMs - ms) / 1000));
  })();

  const chatElapsedS = chatLoading && chatStartedAtRef.current > 0
    ? Math.max(0, Math.floor((nowTick - chatStartedAtRef.current) / 1000))
    : 0;

  const handleTriggerWarmup = async (force = false) => {
    if (warmupTriggering) return;
    setWarmupTriggering(true);
    try {
      await api.warmupAI(force);
    } catch {
      // backend state broadcast reflects error if any
    } finally {
      setWarmupTriggering(false);
    }
  };

  const chatMessages = chatThreads[chatThreadKey] || [];

  useEffect(() => {
    if (activeTab === "ai_chat") {
      chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [chatMessages.length, chatLoading, activeTab, chatThreadKey]);

  const sendAIChat = async (promptOverride?: string) => {
    const q = (promptOverride ?? chatInput).trim();
    if (!q || chatLoading) return;
    setChatError(null);
    const activeKey = chatThreadKey;
    const priorHistory = (chatThreads[activeKey] || []).slice(-6).map((m) => ({ role: m.role, content: m.content }));
    const userMsg: AIChatMessage = {
      id: `u_${Date.now()}`,
      role: "user",
      content: q,
      timestamp_utc: new Date().toISOString(),
    };
    setChatThreads((prev) => ({
      ...prev,
      [activeKey]: [...(prev[activeKey] || []), userMsg].slice(-12),
    }));
    if (!promptOverride) setChatInput("");
    chatStartedAtRef.current = Date.now();
    setNowTick(chatStartedAtRef.current);
    setChatLoadingKey(activeKey);
    try {
      const res = await api.aiChat({
        question: q,
        channel_id: chatScope === "ALL" ? null : chatScope,
        window_minutes: chatWindowMin,
        history: priorHistory,
        lang,
      });
      setChatThreads((prev) => ({
        ...prev,
        [activeKey]: [
          ...(prev[activeKey] || []),
          {
            id: `a_${Date.now()}`,
            role: "assistant" as const,
            content: res.answer,
            timestamp_utc: new Date().toISOString(),
            meta: res.meta,
            offline_fallback: res.offline_fallback,
          },
        ].slice(-12),
      }));
    } catch (err: any) {
      setChatError(err?.message || bi(lang, "AI 回覆失敗", "AI request failed"));
    } finally {
      setChatLoadingKey(null);
    }
  };

  const quickPrompts =
    lang === "en"
      ? [
          { label: "What did host just say?", q: "Summarize what the host(s) just shared and their key levels in the last window." },
          { label: "All-desk summary", q: "Give a concise bullet summary across all active live streams: instruments, bias, entries, and disagreements." },
          { label: "Compare Entries / SL / TP", q: "List every active position's entry price, stop loss, take profit, and timeframe visible on screen." },
          { label: "Flag ! conflicts", q: "Highlight any ! conflicts, speech-vs-chart contradictions, red days, or unverified 'I told you' brags." },
        ]
      : [
          { label: "剛才主播講咗咩？", q: "幫我快速整理剛才主播分享的重點觀點、關鍵價位同操作思路。" },
          { label: "多台綜合總結", q: "用條列式總結目前所有開播交易台的共識方向、各自持倉品種同主要分歧。" },
          { label: "對比進場/止損/止盈", q: "列出目前各台可觀察到的品種、進場價、止損 SL、止盈 TP 同圖表時間週期。" },
          { label: "抽出 ！ 矛盾與吹水", q: "檢查剛才有沒有任何 ！ 語音與圖表矛盾、當日虧損紅燈，或事後孔明「我早講過」紀錄。" },
        ];

  const aiProviderBadge = (() => {
    const p = aiConfig?.provider || "disabled";
    if (p === "disabled") return bi(lang, "離線摘要", "Offline Digest");
    if (p === "cli") return `CLI · ${aiConfig?.cli_tool || "claude"}`;
    const names: Record<string, string> = {
      lmstudio: "LM Studio",
      ollama: "Ollama",
      llamacpp: "llama.cpp",
      openai: "OpenAI",
      anthropic: "Claude",
      gemini: "Gemini",
      openrouter: "OpenRouter",
      custom_api: "Custom API",
    };
    return names[p] || p;
  })();
  const listRef = useRef<HTMLDivElement | null>(null);
  const anchorRef = useRef<{ tab: string; id: string; deltaTop: number } | null>(null);
  const tabScrollRef = useRef<Record<string, number>>({});
  const prevTabRef = useRef<string>(activeTab);

  // Track first visible item ID while user scrolls down so 200-item ring eviction NEVER jumps reading position!
  const handleScroll = () => {
    const el = listRef.current;
    if (!el) return;
    tabScrollRef.current[activeTab] = el.scrollTop;
    if (el.scrollTop <= 36) {
      anchorRef.current = null;
      return;
    }
    const children = el.querySelectorAll<HTMLElement>("[data-feed-id]");
    for (let i = 0; i < children.length; i++) {
      const child = children[i];
      if (child.offsetTop + child.offsetHeight > el.scrollTop + 4) {
        const id = child.dataset.feedId;
        if (id) {
          anchorRef.current = { tab: activeTab, id, deltaTop: el.scrollTop - child.offsetTop };
        }
        break;
      }
    }
  };

  useLayoutEffect(() => {
    const el = listRef.current;
    if (!el) return;
    if (prevTabRef.current !== activeTab) {
      prevTabRef.current = activeTab;
      anchorRef.current = null;
      el.scrollTop = tabScrollRef.current[activeTab] ?? 0;
      return;
    }
    const anchor = anchorRef.current;
    if (anchor && anchor.tab === activeTab && el.scrollTop > 36) {
      const target = el.querySelector<HTMLElement>(`[data-feed-id="${CSS.escape(anchor.id)}"]`);
      if (target) {
        el.scrollTop = target.offsetTop + anchor.deltaTop;
      }
    }
  }, [items, judgments, activeTab]);

  const traders = useMemo(() => {
    const set = new Set<string>();
    items.forEach((i) => set.add(i.trader_name));
    judgments.forEach((j) => set.add(j.trader_name));
    return Array.from(set).sort();
  }, [items, judgments]);

  const filteredSpeech = useMemo(() => {
    const q = query.trim().toLowerCase();
    return items.filter((it) => {
      if (tradeOnly && !it.is_trade_related) return false;
      if (alertsOnly && !it.conflict_reason && it.congruence_level !== "！" && it.congruence_level !== "LOW") {
        return false;
      }
      if (selectedTrader !== "ALL" && it.trader_name !== selectedTrader) return false;
      if (q && !`${it.trader_name} ${it.instrument} ${it.text}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [items, query, tradeOnly, alertsOnly, selectedTrader]);

  const filteredJudgments = useMemo(() => {
    const q = query.trim().toLowerCase();
    return judgments.filter((j) => {
      if (alertsOnly && !j.is_alert && j.congruence_level !== "！") return false;
      if (selectedTrader !== "ALL" && j.trader_name !== selectedTrader) return false;
      if (
        q &&
        !`${j.trader_name} ${j.instrument} ${j.headline} ${j.commentary} ${tServerText(lang, j.headline)} ${tServerText(lang, j.commentary)}`
          .toLowerCase()
          .includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [judgments, query, alertsOnly, selectedTrader, lang]);

  const mergedTimeline = useMemo(() => {
    const combined: (
      | { kind: "judgment"; ms: number; data: JudgmentItem }
      | { kind: "speech"; ms: number; data: UtteranceItem }
    )[] = [
      ...filteredJudgments.map((j) => ({ kind: "judgment" as const, ms: Date.parse(j.timestamp_utc) || 0, data: j })),
      ...filteredSpeech.map((s) => ({ kind: "speech" as const, ms: Date.parse(s.timestamp_utc) || 0, data: s })),
    ];
    combined.sort((a, b) => b.ms - a.ms);
    return combined.slice(0, 160);
  }, [filteredJudgments, filteredSpeech]);

  const renderJudgmentCard = (j: JudgmentItem) => {
    const timeStr = fmtFullDateTime(j.stream_wall_utc || j.timestamp_utc, targetTimezone);
    const isWarn = j.status_light === "conflict" || j.congruence_level === "LOW" || j.action_state === "ORDER_CLICK";
    const accentColor =
      j.status_light === "conflict" || j.congruence_level === "LOW"
        ? "var(--conflict)"
        : j.action_state === "ORDER_CLICK"
        ? "var(--warn)"
        : j.congruence_level === "MEDIUM"
        ? "var(--warn)"
        : "var(--up)";

    return (
      <div
        key={j.id}
        data-feed-id={`j-${j.id}`}
        onClick={() => onHighlightTile(j.channel_id)}
        className="cursor-pointer border-b px-2.5 py-2 text-[11.5px] transition"
        style={{
          borderColor: "var(--rule)",
          background: isWarn ? "var(--conflict-bg)" : "var(--paper)",
          borderLeft: `2px solid ${accentColor}`,
        }}
      >
        <div className="mb-0.5 flex items-center justify-between gap-1.5">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ background: LIGHT_VAR[j.status_light] || "var(--off)" }}
            />
            <span className="truncate font-semibold" style={{ color: "var(--ink)" }}>
              {j.trader_name}
            </span>
            {j.instrument && j.instrument !== "—" && (
              <span
                className="pp-mono rounded px-1 py-px text-[10px] font-semibold"
                style={{ background: "var(--bar)", color: "var(--accent)" }}
              >
                {j.instrument}
              </span>
            )}
          </div>
          <span className="pp-mono shrink-0 text-[10px]" style={{ color: "var(--muted)" }}>
            {timeStr}
          </span>
        </div>

        <div className="mb-0.5 text-[11px] font-semibold" style={{ color: accentColor }}>
          {tServerText(lang, j.headline)}
        </div>
        <p className="text-[11px] leading-snug" style={{ color: "var(--soft)" }}>
          {tServerText(lang, j.commentary)}
        </p>

        {j.metrics && j.metrics.length > 0 && (
          <div className="mt-1 flex flex-wrap gap-1">
            {j.metrics.map((m, idx) => (
              <span
                key={idx}
                className="pp-mono rounded px-1 py-px text-[9.5px]"
                style={{ background: "var(--bar)", color: "var(--muted)", border: "1px solid var(--rule)" }}
              >
                {tServerText(lang, m)}
              </span>
            ))}
          </div>
        )}
      </div>
    );
  };

  const renderSpeechCard = (it: UtteranceItem) => {
    const timeStr = fmtFullDateTime(it.timestamp_utc, targetTimezone);
    const dirCol =
      it.direction === "LONG"
        ? "var(--up)"
        : it.direction === "SHORT"
        ? "var(--down)"
        : it.direction === "！"
        ? "var(--conflict)"
        : "var(--muted)";

    return (
      <div
        key={it.id}
        data-feed-id={`s-${it.id}`}
        onClick={() => onHighlightTile(it.channel_id)}
        className="cursor-pointer border-b px-2.5 py-2 text-[11.5px] transition"
        style={{
          borderColor: "var(--rule)",
          background: it.conflict_reason ? "var(--conflict-bg)" : "var(--paper)",
        }}
      >
        <div className="mb-0.5 flex items-center justify-between gap-1">
          <div className="flex min-w-0 items-center gap-1.5">
            <span
              className="h-1.5 w-1.5 shrink-0 rounded-full"
              style={{ background: LIGHT_VAR[it.status_light] || "var(--off)" }}
            />
            <span className="truncate font-semibold" style={{ color: "var(--ink)" }}>
              {it.trader_name}
            </span>
            {it.speaker_source === "av_lipsync" && (
              <span
                className="pp-mono shrink-0 rounded px-1 py-px text-[9px] font-semibold"
                style={{ background: "var(--up-bg)", color: "var(--up)" }}
                title={bi(lang, "影音唇同步驗證發言者", "Audio-Visual Lip-Sync Verified Speaker")}
              >
                AV{typeof it.speaker_confidence === "number" ? ` ${Math.round(it.speaker_confidence * 100)}%` : ""}
              </span>
            )}
            {it.speaker_source === "voiceprint" && (
              <span
                className="pp-mono shrink-0 rounded px-1 py-px text-[9px] font-semibold"
                style={{ background: "var(--selected)", color: "var(--accent)" }}
                title={bi(lang, "聲紋識別發言者（離鏡或轉頭仍可辨認）", "Voiceprint Matched Speaker (off-cam / turned away)")}
              >
                VP{typeof it.speaker_confidence === "number" ? ` ${Math.round(it.speaker_confidence * 100)}%` : ""}
              </span>
            )}
            {it.speaker_source === "offcam_guest" && (
              <span
                className="pp-mono shrink-0 rounded px-1 py-px text-[9px] font-semibold"
                style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
                title={bi(lang, "畫面外旁白或來賓（未改動主播倉位）", "Off-camera guest / voiceover (host position untouched)")}
              >
                {bi(lang, "旁白", "VO")}
              </span>
            )}
            {it.instrument && it.instrument !== "—" && (
              <span
                className="pp-mono rounded px-1 py-px text-[10px] font-semibold"
                style={{ background: "var(--bar)", color: "var(--accent)" }}
              >
                {it.instrument}
              </span>
            )}
            <span className="text-[10px] font-semibold" style={{ color: dirCol }}>
              {it.direction === "！" && lang === "en" ? "!" : it.direction}
            </span>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            <span className="pp-mono text-[10px]" style={{ color: "var(--muted)" }}>
              {timeStr}
            </span>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onSoloChannel(it.channel_id);
              }}
              className="pp-icon-btn"
              title={bi(lang, "獨聽這位主播（本分頁獨立控制）", "Solo this host (local tab audio)")}
            >
              <Headphones className="h-3 w-3" />
            </button>
          </div>
        </div>
        <p className="text-[11.5px] leading-snug" style={{ color: "var(--ink)" }}>
          {lang === "en" ? it.text.replace(/^\[旁白\/來賓\]/, "[Guest/VO]") : it.text}
        </p>
        {it.conflict_reason && (
          <div
            className="mt-1 flex items-start gap-1 rounded px-1.5 py-1 text-[10.5px] font-medium"
            style={{ background: "var(--conflict-bg)", color: "var(--conflict)" }}
          >
            <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
            <span>{bi(lang, "！", "!")} {tServerText(lang, it.conflict_reason)}</span>
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      {/* Click-outside shade on narrow/tablet viewports (<1024px) */}
      <div
        className="fixed inset-x-0 bottom-0 top-[67px] z-30 lg:hidden"
        style={{ background: "var(--shade)" }}
        onClick={onClose}
        aria-hidden="true"
      />
      {/* Starts strictly below 67px sticky header on <1024px so Close X is NEVER occluded! */}
      <aside
        aria-label={bi(lang, "追蹤判斷與統一發言面板", "Tracking signals and unified speech dock")}
        className="fixed bottom-0 right-0 top-[67px] z-40 flex w-full max-w-[360px] shrink-0 flex-col border-l lg:static lg:top-auto lg:h-full lg:w-[340px]"
        style={{ background: "var(--paper)", borderColor: "var(--line)", boxShadow: "var(--float)" }}
      >
        {/* Compact Header + Native Segmented Tab Control */}
        <div
          className="flex h-9 items-center justify-between gap-1 border-b px-2"
          style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
        >
          <div className="segments" role="tablist" aria-label={bi(lang, "追蹤資訊面板", "Tracking telemetry tabs")}>
            <button
              type="button"
              aria-pressed={activeTab === "judgments"}
              onClick={() => onChangeTab("judgments")}
            >
              {bi(lang, "判斷", "Signals")} ({filteredJudgments.length})
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "speech"}
              onClick={() => onChangeTab("speech")}
            >
              {bi(lang, "發言", "Speech")} ({filteredSpeech.length})
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "all"}
              onClick={() => onChangeTab("all")}
            >
              {bi(lang, "綜合", "All")}
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "ai_chat"}
              onClick={() => onChangeTab("ai_chat")}
            >
              {bi(lang, "AI 助手", "AI Chat")}
            </button>
          </div>
          <button type="button" onClick={onClose} className="pp-icon-btn" aria-label={bi(lang, "關閉面板", "Close dock")}>
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        {activeTab === "ai_chat" ? (
          <div className="flex min-h-0 flex-1 flex-col">
            {/* AI Chat Scope & Engine Strip */}
            <div
              className="space-y-1.5 border-b p-2 text-xs"
              style={{ background: "var(--bg)", borderColor: "var(--rule)" }}
            >
              <div className="flex items-center justify-between gap-1.5">
                <div className="flex min-w-0 items-center gap-1.5">
                  <Sparkles className="h-3.5 w-3.5 shrink-0" style={{ color: "var(--accent)" }} />
                  <span className="pp-mono truncate text-[10.5px] font-semibold" style={{ color: "var(--ink)" }}>
                    {aiProviderBadge}
                  </span>
                  {aiConfig?.provider !== "disabled" && aiConfig?.model && (
                    <span className="pp-mono truncate text-[10px]" style={{ color: "var(--muted)" }}>
                      · {aiConfig.model}
                    </span>
                  )}
                  {aiConfig?.provider !== "disabled" && aiWarmup?.state === "warming" && (
                    <span
                      className="pp-mono inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-semibold"
                      style={{ background: "var(--warn-bg)", color: "var(--warn)" }}
                      title={bi(lang, "本機模型正在載入記憶體預熱中", "Loading local model weights into memory")}
                    >
                      <Loader2 className="h-2.5 w-2.5 animate-spin" />
                      {bi(lang, `預熱中 ${warmupElapsedS}s`, `Warming ${warmupElapsedS}s`)}
                    </span>
                  )}
                  {aiConfig?.provider !== "disabled" && aiWarmup?.state === "ready" && (
                    <span
                      className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-semibold"
                      style={{ background: "var(--up-bg)", color: "var(--up)" }}
                      title={
                        typeof aiWarmup.latency_ms === "number"
                          ? bi(lang, `模型已預熱就緒（${(aiWarmup.latency_ms / 1000).toFixed(1)}s）`, `Model warm & ready (${(aiWarmup.latency_ms / 1000).toFixed(1)}s)`)
                          : bi(lang, "模型已預熱就緒", "Model warm & ready")
                      }
                    >
                      <span className="inline-block h-1.5 w-1.5 rounded-full" style={{ background: "var(--up)" }} />
                      {bi(lang, "已就緒", "Ready")}
                    </span>
                  )}
                  {aiConfig?.provider !== "disabled" && aiWarmup?.state === "error" && (
                    <button
                      type="button"
                      onClick={() => handleTriggerWarmup(true)}
                      disabled={warmupTriggering}
                      className="inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 text-[9.5px] font-semibold"
                      style={{ background: "var(--down-bg)", color: "var(--down)" }}
                      title={aiWarmup.error || bi(lang, "模型預熱失敗，點擊重試", "Model warmup failed, click to retry")}
                    >
                      {bi(lang, "預熱失敗·重試", "Warmup err · Retry")}
                    </button>
                  )}
                </div>
                <div className="flex shrink-0 items-center gap-1">
                  {isLocalAIProvider && aiWarmup?.state === "idle" && (
                    <button
                      type="button"
                      onClick={() => handleTriggerWarmup(false)}
                      disabled={warmupTriggering}
                      className="pp-btn h-[22px] px-1.5 text-[10px]"
                      title={bi(lang, "預先載入本機模型權重，減少首次提問等待", "Preload local model weights for faster first reply")}
                    >
                      <Flame className="h-3 w-3" />
                      {bi(lang, "預熱", "Warm up")}
                    </button>
                  )}
                  {chatMessages.length > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        setChatThreads((prev) => ({ ...prev, [chatThreadKey]: [] }));
                        setChatError(null);
                      }}
                      className="pp-icon-btn"
                      title={bi(lang, "清除對話", "Clear chat")}
                    >
                      <Trash2 className="h-3 w-3" />
                    </button>
                  )}
                  {onOpenAISettings && (
                    <button
                      type="button"
                      onClick={onOpenAISettings}
                      className="pp-btn h-[22px] px-1.5 text-[10.5px]"
                      title={bi(lang, "設定 LM Studio / Ollama / llama.cpp / API / CLI", "Configure AI Engine")}
                    >
                      <Settings className="h-3 w-3" />
                      {bi(lang, "引擎", "Engine")}
                    </button>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-1">
                <select
                  value={chatScope}
                  onChange={(e) => {
                    setChatScope(e.target.value);
                    setChatError(null);
                  }}
                  className="pp-input min-w-0 flex-1 px-1.5 py-0.5 text-[11px]"
                  aria-label={bi(lang, "提問範圍", "Chat scope")}
                >
                  <option value="ALL">
                    {bi(lang, `全部直播台 (${visibleTiles.length})`, `All Live Streams (${visibleTiles.length})`)}
                  </option>
                  {visibleTiles.map((t) => (
                    <option key={t.channel_id} value={t.channel_id}>
                      {t.channel_name} ({t.active_host_name})
                    </option>
                  ))}
                </select>
                <select
                  value={chatWindowMin}
                  onChange={(e) => {
                    setChatWindowMin(Number(e.target.value));
                    setChatError(null);
                  }}
                  className="pp-input pp-mono shrink-0 px-1.5 py-0.5 text-[11px]"
                  aria-label={bi(lang, "回看時間窗口", "Context window")}
                >
                  <option value={5}>5m</option>
                  <option value={15}>15m</option>
                  <option value={30}>30m</option>
                  <option value={60}>60m</option>
                </select>
              </div>

              <div className="flex flex-wrap gap-1">
                {quickPrompts.map((qp, idx) => (
                  <button
                    key={idx}
                    type="button"
                    disabled={chatLoading}
                    onClick={() => sendAIChat(qp.q)}
                    className="pp-btn h-[21px] px-1.5 text-[10.5px]"
                  >
                    {qp.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Chat Message Thread */}
            <div className="flex-1 space-y-2 overflow-y-auto p-2.5 text-[11.5px]">
              {aiConfig?.provider !== "disabled" && isWarmingUp && (
                <div
                  role="status"
                  className="flex items-start gap-2 rounded-md border px-2.5 py-2 text-[11px] leading-relaxed"
                  style={{ background: "var(--warn-bg)", borderColor: "var(--warn)", color: "var(--warn)" }}
                >
                  <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin" />
                  <div>
                    <div className="font-semibold">
                      {aiWarmup?.is_local
                        ? bi(lang, `本機模型預熱中（已進行 ${warmupElapsedS}s）`, `Warming up local model (${warmupElapsedS}s)`)
                        : bi(lang, `AI 模型預熱中（已進行 ${warmupElapsedS}s）`, `Warming up AI model (${warmupElapsedS}s)`)}
                    </div>
                    <div className="text-[10.5px] opacity-90">
                      {bi(
                        lang,
                        "正在把權重載入記憶體，首次載入需時稍長；預熱完成後回覆會即時加速（你仍可先發問，模型載入完成後即返回回覆）。",
                        "Loading model weights into memory for the first time; replies become fast once ready (you can still ask now and the reply will return once loaded)."
                      )}
                    </div>
                  </div>
                </div>
              )}

              {chatMessages.length === 0 && (
                <div
                  className="rounded-md border p-2.5 text-[11px] leading-relaxed"
                  style={{ background: "var(--bg)", borderColor: "var(--rule)", color: "var(--soft)" }}
                >
                  <div className="mb-1 font-semibold" style={{ color: "var(--ink)" }}>
                    {bi(lang, "即時交易室 AI 問答與多台總結", "Real-Time Live Desk AI Copilot")}
                  </div>
                  <p>
                    {bi(
                      lang,
                      "聊天或播報太快漏聽？點上方快捷問題或直接提問，系統會將最近 5–60 分鐘的實時語音轉錄、進場/SL/TP 圖表讀數與 ！ 矛盾紀錄交給本機或雲端 AI 整理。支援 LM Studio、Ollama、llama.cpp、OpenAI、Claude、Gemini 及本機 CLI。",
                      "Missed what a trader just shared? Ask about a single host or synthesize all live desks using timestamped transcripts, chart entry/SL/TP levels, and ! conflict logs via LM Studio, Ollama, llama.cpp, Cloud APIs, or local CLIs."
                    )}
                  </p>
                </div>
              )}

              {chatMessages.map((m) => (
                <div
                  key={m.id}
                  className="rounded-md border px-2.5 py-2"
                  style={{
                    background: m.role === "user" ? "var(--selected)" : "var(--bg)",
                    borderColor: m.role === "user" ? "var(--accent)" : "var(--rule)",
                    color: "var(--ink)",
                  }}
                >
                  <div className="mb-1 flex items-center justify-between gap-1 text-[10px]" style={{ color: "var(--muted)" }}>
                    <span className="font-semibold" style={{ color: m.role === "user" ? "var(--accent)" : "var(--soft)" }}>
                      {m.role === "user"
                        ? bi(lang, "你", "You")
                        : m.offline_fallback
                        ? bi(lang, "PropPulse 離線摘要", "Offline Digest")
                        : `${m.meta?.provider || "AI"}${m.meta?.model ? ` · ${m.meta.model}` : ""}`}
                    </span>
                    <span className="pp-mono">
                      {fmtFullDateTime(m.timestamp_utc, targetTimezone).slice(-8)}
                      {typeof m.meta?.latency_ms === "number" && m.meta.latency_ms > 0 ? ` · ${(m.meta.latency_ms / 1000).toFixed(1)}s` : ""}
                    </span>
                  </div>
                  <div className="whitespace-pre-wrap break-words text-[11.5px] leading-relaxed">{m.content}</div>
                </div>
              ))}

              {chatLoadingForCurrentScope && (
                <div
                  role="status"
                  className="flex items-start gap-2 rounded-md border px-2.5 py-2 text-[11px] leading-relaxed"
                  style={{
                    background: isWarmingUp || (isLocalAIProvider && aiWarmup?.state !== "ready" && chatElapsedS >= 2) ? "var(--warn-bg)" : "var(--bg)",
                    borderColor: isWarmingUp || (isLocalAIProvider && aiWarmup?.state !== "ready" && chatElapsedS >= 2) ? "var(--warn)" : "var(--rule)",
                    color: isWarmingUp || (isLocalAIProvider && aiWarmup?.state !== "ready" && chatElapsedS >= 2) ? "var(--warn)" : "var(--muted)",
                  }}
                >
                  <Loader2 className="mt-0.5 h-3.5 w-3.5 shrink-0 animate-spin" />
                  <div>
                    {isWarmingUp || (isLocalAIProvider && aiWarmup?.state !== "ready" && chatElapsedS >= 2)
                      ? bi(
                          lang,
                          `正在預熱本機模型並載入權重（${chatElapsedS}s）… 首次冷啟動需時較長，載入完成後即會整理實時轉錄與圖表回覆`,
                          `Warming up local model weights (${chatElapsedS}s)… First cold load takes a bit longer; synthesis will follow immediately`
                        )
                      : bi(
                          lang,
                          `正在整合實時轉錄與圖表數據並分析中（${chatElapsedS}s）…`,
                          `Synthesizing live transcripts & chart telemetry (${chatElapsedS}s)…`
                        )}
                  </div>
                </div>
              )}

              {chatError && (
                <div
                  className="rounded-md border px-2.5 py-1.5 text-[11px]"
                  style={{ background: "var(--down-bg)", borderColor: "var(--down)", color: "var(--down)" }}
                >
                  {chatError}
                </div>
              )}
              <div ref={chatEndRef} />
            </div>

            {/* Chat Composer */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                sendAIChat();
              }}
              className="flex items-center gap-1.5 border-t p-2"
              style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
            >
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                placeholder={bi(lang, "問剛才主播分享咗咩、多台總結…", "Ask what hosts shared, compare levels…")}
                className="pp-input min-w-0 flex-1 px-2 py-1 text-[11.5px]"
                disabled={chatLoading}
              />
              <button
                type="submit"
                disabled={chatLoading || !chatInput.trim()}
                className="pp-btn pp-btn-solid shrink-0 px-2"
                aria-label={bi(lang, "發送", "Send")}
              >
                <Send className="h-3.5 w-3.5" />
              </button>
            </form>
          </div>
        ) : (
          <>
            {/* Dense Filter Strip */}
            <div
              className="space-y-1.5 border-b p-2 text-xs"
              style={{ background: "var(--bg)", borderColor: "var(--rule)" }}
            >
              <div className="relative">
                <Search
                  className="pointer-events-none absolute left-2 top-1.5 h-3.5 w-3.5"
                  style={{ color: "var(--muted)" }}
                />
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder={bi(lang, "搜尋評論、動作判定、發言...", "Search signals, actions, transcripts...")}
                  className="pp-input w-full py-1 pl-7 pr-2 text-[11.5px]"
                />
              </div>
              <div className="flex flex-wrap items-center gap-1">
                <select
                  value={selectedTrader}
                  onChange={(e) => setSelectedTrader(e.target.value)}
                  className="pp-input max-w-[130px] px-1.5 py-0.5 text-[11px]"
                  aria-label={bi(lang, "主播篩選", "Filter by host")}
                >
                  <option value="ALL">{bi(lang, "全部主播", "All Hosts")}</option>
                  {traders.map((t) => (
                    <option key={t} value={t}>
                      {t}
                    </option>
                  ))}
                </select>
                {activeTab !== "judgments" && (
                  <button
                    type="button"
                    onClick={() => setTradeOnly((v) => !v)}
                    aria-pressed={tradeOnly}
                    className="pp-btn h-[22px] text-[11px]"
                  >
                    {bi(lang, "只看交易", "Trades only")}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setAlertsOnly((v) => !v)}
                  aria-pressed={alertsOnly}
                  className="pp-btn h-[22px] text-[11px]"
                >
                  {bi(lang, "只看警示/！", "Alerts / !")}
                </button>
              </div>
            </div>

            {/* Dense List Body */}
            <div ref={listRef} onScroll={handleScroll} className="flex-1 overflow-y-auto">
              {activeTab === "judgments" ? (
                filteredJudgments.length === 0 ? (
                  <div className="py-10 text-center text-xs" style={{ color: "var(--muted)" }}>
                    {bi(lang, "等待即時臉部與動作追蹤評估...", "Waiting for live facial & action tracking signals...")}
                  </div>
                ) : (
                  filteredJudgments.map(renderJudgmentCard)
                )
              ) : activeTab === "speech" ? (
                filteredSpeech.length === 0 ? (
                  <div className="py-10 text-center text-xs" style={{ color: "var(--muted)" }}>
                    {bi(lang, "尚無符合條件的語音發言", "No matching speech transcripts yet")}
                  </div>
                ) : (
                  filteredSpeech.map(renderSpeechCard)
                )
              ) : mergedTimeline.length === 0 ? (
                <div className="py-10 text-center text-xs" style={{ color: "var(--muted)" }}>
                  {bi(lang, "等待實時追蹤與發言事件...", "Waiting for live tracking & speech events...")}
                </div>
              ) : (
                mergedTimeline.map((entry) =>
                  entry.kind === "judgment" ? renderJudgmentCard(entry.data) : renderSpeechCard(entry.data)
                )
              )}
            </div>
          </>
        )}
      </aside>
    </>
  );
};
