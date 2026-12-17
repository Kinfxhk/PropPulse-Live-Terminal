import React, { useLayoutEffect, useMemo, useRef, useState } from "react";
import { AlertCircle, Headphones, Search, X } from "lucide-react";
import type { JudgmentItem, UtteranceItem } from "../types";

interface Props {
  items: UtteranceItem[];
  judgments: JudgmentItem[];
  activeTab: "judgments" | "speech" | "all";
  targetTimezone: string;
  onChangeTab: (tab: "judgments" | "speech" | "all") => void;
  onClose: () => void;
  onHighlightTile: (channelId: string) => void;
  onSoloChannel: (channelId: string) => void;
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
      timeZone: tz || "Asia/Hong_Kong",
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
  items,
  judgments,
  activeTab,
  targetTimezone,
  onChangeTab,
  onClose,
  onHighlightTile,
  onSoloChannel,
}) => {
  const [query, setQuery] = useState("");
  const [tradeOnly, setTradeOnly] = useState(false);
  const [alertsOnly, setAlertsOnly] = useState(false);
  const [selectedTrader, setSelectedTrader] = useState<string>("ALL");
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
      if (q && !`${j.trader_name} ${j.instrument} ${j.headline} ${j.commentary}`.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [judgments, query, alertsOnly, selectedTrader]);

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
          {j.headline}
        </div>
        <p className="text-[11px] leading-snug" style={{ color: "var(--soft)" }}>
          {j.commentary}
        </p>

        {j.metrics && j.metrics.length > 0 && (
          <div className="mt-1 flex flex-wrap gap-1">
            {j.metrics.map((m, idx) => (
              <span
                key={idx}
                className="pp-mono rounded px-1 py-px text-[9.5px]"
                style={{ background: "var(--bar)", color: "var(--muted)", border: "1px solid var(--rule)" }}
              >
                {m}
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
            {it.instrument && it.instrument !== "—" && (
              <span
                className="pp-mono rounded px-1 py-px text-[10px] font-semibold"
                style={{ background: "var(--bar)", color: "var(--accent)" }}
              >
                {it.instrument}
              </span>
            )}
            <span className="text-[10px] font-semibold" style={{ color: dirCol }}>
              {it.direction}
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
              title="獨聽這位主播（本分頁獨立控制）"
            >
              <Headphones className="h-3 w-3" />
            </button>
          </div>
        </div>
        <p className="text-[11.5px] leading-snug" style={{ color: "var(--ink)" }}>
          {it.text}
        </p>
        {it.conflict_reason && (
          <div
            className="mt-1 flex items-start gap-1 rounded px-1.5 py-1 text-[10.5px] font-medium"
            style={{ background: "var(--conflict-bg)", color: "var(--conflict)" }}
          >
            <AlertCircle className="mt-0.5 h-3 w-3 shrink-0" />
            <span>！ {it.conflict_reason}</span>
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
        aria-label="追蹤判斷與統一發言面板"
        className="fixed bottom-0 right-0 top-[67px] z-40 flex w-full max-w-[360px] shrink-0 flex-col border-l lg:static lg:top-auto lg:h-full lg:w-[340px]"
        style={{ background: "var(--paper)", borderColor: "var(--line)", boxShadow: "var(--float)" }}
      >
        {/* Compact Header + Native Segmented Tab Control */}
        <div
          className="flex h-9 items-center justify-between gap-1 border-b px-2"
          style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
        >
          <div className="segments" role="tablist" aria-label="追蹤資訊面板">
            <button
              type="button"
              aria-pressed={activeTab === "judgments"}
              onClick={() => onChangeTab("judgments")}
            >
              追蹤判斷 ({filteredJudgments.length})
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "speech"}
              onClick={() => onChangeTab("speech")}
            >
              統一發言 ({filteredSpeech.length})
            </button>
            <button
              type="button"
              aria-pressed={activeTab === "all"}
              onClick={() => onChangeTab("all")}
            >
              綜合
            </button>
          </div>
          <button type="button" onClick={onClose} className="pp-icon-btn" aria-label="關閉面板">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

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
              placeholder="搜尋評論、動作判定、發言..."
              className="pp-input w-full py-1 pl-7 pr-2 text-[11.5px]"
            />
          </div>
          <div className="flex flex-wrap items-center gap-1">
            <select
              value={selectedTrader}
              onChange={(e) => setSelectedTrader(e.target.value)}
              className="pp-input max-w-[130px] px-1.5 py-0.5 text-[11px]"
              aria-label="主播篩選"
            >
              <option value="ALL">全部主播</option>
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
                只看交易
              </button>
            )}
            <button
              type="button"
              onClick={() => setAlertsOnly((v) => !v)}
              aria-pressed={alertsOnly}
              className="pp-btn h-[22px] text-[11px]"
            >
              只看警示/！
            </button>
          </div>
        </div>

        {/* Dense List Body */}
        <div ref={listRef} onScroll={handleScroll} className="flex-1 overflow-y-auto">
          {activeTab === "judgments" ? (
            filteredJudgments.length === 0 ? (
              <div className="py-10 text-center text-xs" style={{ color: "var(--muted)" }}>
                等待即時臉部與動作追蹤評估...
              </div>
            ) : (
              filteredJudgments.map(renderJudgmentCard)
            )
          ) : activeTab === "speech" ? (
            filteredSpeech.length === 0 ? (
              <div className="py-10 text-center text-xs" style={{ color: "var(--muted)" }}>
                尚無符合條件的語音發言
              </div>
            ) : (
              filteredSpeech.map(renderSpeechCard)
            )
          ) : mergedTimeline.length === 0 ? (
            <div className="py-10 text-center text-xs" style={{ color: "var(--muted)" }}>
              等待實時追蹤與發言事件...
            </div>
          ) : (
            mergedTimeline.map((entry) =>
              entry.kind === "judgment" ? renderJudgmentCard(entry.data) : renderSpeechCard(entry.data)
            )
          )}
        </div>
      </aside>
    </>
  );
};
