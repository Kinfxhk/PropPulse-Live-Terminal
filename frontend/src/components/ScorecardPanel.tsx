import React, { useCallback, useEffect, useRef, useState } from "react";
import { Download, RotateCcw, Sparkles, Trophy, X } from "lucide-react";
import { api } from "../api";
import { bi, tServerText, type UILang } from "../i18n";
import type { OraclePayload, ScorecardPayload } from "../types";

interface Props {
  lang?: UILang;
  defaultSourceFilter?: "live" | "replay" | "synthetic" | "all";
  onClose: () => void;
  onHighlightTile: (channelId: string) => void;
  onNotifyError?: (msg: string) => void;
}

const SOURCE_LABELS: Record<string, [string, string]> = {
  live: ["實時直播", "Live"],
  replay: ["錄播", "Replay"],
  synthetic: ["模擬", "Demo"],
  all: ["全部來源", "All"],
};

export const ScorecardPanel: React.FC<Props> = ({
  lang = "zh",
  defaultSourceFilter = "live",
  onClose,
  onHighlightTile,
  onNotifyError,
}) => {
  const [panelView, setPanelView] = useState<"trades" | "oracle">("trades");
  const [scope, setScope] = useState<"session" | "all">("session");
  const [sourceFilter, setSourceFilter] = useState<"live" | "replay" | "synthetic" | "all">(defaultSourceFilter);
  const [tradesLimit, setTradesLimit] = useState(50);
  const [data, setData] = useState<ScorecardPayload | null>(null);
  const [oracle, setOracle] = useState<OraclePayload | null>(null);
  const [loading, setLoading] = useState(false);
  const [editingPnlId, setEditingPnlId] = useState<string | null>(null);
  const [pnlInput, setPnlInput] = useState("");

  const reqSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const load = useCallback(
    async (sc: "session" | "all", sf: "live" | "replay" | "synthetic" | "all", lim: number) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      const mySeq = ++reqSeqRef.current;
      setLoading(true);
      try {
        const [res, ora] = await Promise.all([
          api.getScorecard(sc, sf, { limit: lim, offset: 0, signal: ctrl.signal }),
          api.getOracle(sc, sf, { limit: 80, offset: 0, signal: ctrl.signal }),
        ]);
        if (mySeq === reqSeqRef.current) {
          setData(res);
          setOracle(ora);
        }
      } catch (e: any) {
        if (e?.name !== "AbortError") {
          onNotifyError?.(`${bi(lang, "讀取觀察紀錄失敗：", "Failed to load log: ")}${e?.message || "Unknown"}`);
        }
      } finally {
        if (mySeq === reqSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [onNotifyError, lang]
  );

  useEffect(() => {
    load(scope, sourceFilter, tradesLimit);
    const id = window.setInterval(() => load(scope, sourceFilter, tradesLimit), 5000);
    return () => {
      window.clearInterval(id);
      abortRef.current?.abort();
    };
  }, [scope, sourceFilter, tradesLimit, load]);

  const handleExportCsv = () => {
    const esc = (v: unknown) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    let csv = "";
    let filename = "";
    if (panelView === "oracle" && oracle) {
      const header = ["ID", "Host", "Instrument", "Direction", "Target", "EntryPx", "CheckedPx", "MovePts", "MovePct", "Outcome", "CalledUTC", "Quote"];
      const rows = oracle.recent_predictions.map((p) =>
        [p.id, p.trader_name, p.instrument, p.direction, p.target_price, p.entry_price, p.checked_price, p.move_pts, p.move_pct, p.outcome, p.called_utc, p.quote_text]
          .map(esc)
          .join(",")
      );
      csv = "\uFEFF" + [header.map(esc).join(","), ...rows].join("\r\n");
      filename = `proppulse-oracle-${scope}-${sourceFilter}-${new Date().toISOString().slice(0, 10)}.csv`;
    } else if (data) {
      const header =
        lang === "en"
          ? ["Trade ID", "Channel", "Host", "Instrument", "Direction", "Size", "Open UTC", "Close UTC", "Outcome", "PnL USD", "PnL Scope", "Evidence"]
          : ["交易ID", "頻道", "主播", "品種", "方向", "倉位", "開倉UTC", "平倉UTC", "結果", "單筆盈虧USD", "盈虧範圍", "依據"];
      const rows = data.recent_trades.map((t) =>
        [t.id, t.channel_id, t.trader_name, t.instrument, t.direction, t.position_size, t.opened_utc, t.closed_utc, t.outcome, t.pnl_usd, t.pnl_scope ?? "trade", t.evidence]
          .map(esc)
          .join(",")
      );
      csv = "\uFEFF" + [header.map(esc).join(","), ...rows].join("\r\n");
      filename = `proppulse-trades-${scope}-${sourceFilter}-${new Date().toISOString().slice(0, 10)}.csv`;
    } else {
      return;
    }
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExport = () => {
    const payload = panelView === "oracle" ? oracle : data;
    if (!payload) return;
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `proppulse-${panelView}-${scope}-${sourceFilter}-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleResolvePrediction = async (predId: string, outcome: "HIT" | "MISS" | "FLAT" | "！") => {
    try {
      const res = await api.resolvePrediction(predId, outcome, scope, sourceFilter);
      if (res.oracle) setOracle(res.oracle);
    } catch (e: any) {
      onNotifyError?.(`${bi(lang, "核實預言失敗：", "Failed to grade prediction: ")}${e?.message || "Unknown"}`);
    }
  };

  const handleResolve = async (
    tradeId: string,
    outcome: "WIN" | "LOSS" | "BREAKEVEN" | "！",
    pnlUsd?: number | null,
    clearPnl = false
  ) => {
    try {
      const res = await api.resolveTrade(tradeId, outcome, pnlUsd ?? null, undefined, sourceFilter, scope, clearPnl);
      if (res.scorecard) setData(res.scorecard);
      setEditingPnlId(null);
      setPnlInput("");
    } catch (e: any) {
      onNotifyError?.(`${bi(lang, "核實紀錄失敗：", "Failed to update record: ")}${e?.message || bi(lang, "未知錯誤", "Unknown error")}`);
    }
  };

  const handleReset = async () => {
    const lblPair = SOURCE_LABELS[sourceFilter] || [sourceFilter, sourceFilter];
    const lbl = lang === "en" ? lblPair[1] : lblPair[0];
    if (
      !window.confirm(
        bi(
          lang,
          bi(
          lang,
          `確定要清空本次開機的「${lbl}」觀察紀錄、預言紀錄、發言與判斷流水？此操作無法復原。`,
          `Clear all "${lbl}" observed trades, predictions, speech & signal logs for this session? This cannot be undone.`
        ),
          `Clear all "${lbl}" observed logs, predictions, speech & judgments for this session? This cannot be undone.`
        )
      )
    ) {
      return;
    }
    try {
      const res = await api.resetScorecard(sourceFilter);
      if (res.scorecard) setData(res.scorecard);
      const ora = await api.getOracle(scope, sourceFilter);
      setOracle(ora);
    } catch (e: any) {
      onNotifyError?.(`${bi(lang, "清空紀錄失敗：", "Reset failed: ")}${e?.message || "Unknown"}`);
    }
  };

  const totalMatching = data?.total_trades_count ?? data?.recent_trades.length ?? 0;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={bi(lang, "本次觀察紀錄", "Observed Session Log")}
      className="fixed inset-0 z-50 flex items-center justify-center p-3"
      style={{ background: "var(--shade)" }}
      onClick={onClose}
    >
      <div
        className="flex max-h-[88vh] w-full max-w-5xl flex-col overflow-hidden rounded-lg border"
        style={{ background: "var(--paper)", borderColor: "var(--line)", boxShadow: "var(--float)" }}
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div
          className="flex flex-wrap items-center justify-between gap-2 border-b px-3.5 py-2.5"
          style={{ background: "var(--bar)", borderColor: "var(--rule)" }}
        >
          <div className="flex items-center gap-2">
            {panelView === "oracle" ? (
              <Sparkles className="h-4 w-4" style={{ color: "var(--accent)" }} />
            ) : (
              <Trophy className="h-4 w-4" style={{ color: "var(--warn)" }} />
            )}
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="segments" role="tablist" aria-label={bi(lang, "紀錄分類", "Log View")}>
                  <button
                    type="button"
                    aria-pressed={panelView === "trades"}
                    onClick={() => setPanelView("trades")}
                  >
                    {bi(lang, "交易觀察紀錄", "Observed Trades")}
                  </button>
                  <button
                    type="button"
                    aria-pressed={panelView === "oracle"}
                    onClick={() => setPanelView("oracle")}
                  >
                    {bi(lang, '預言準確度 & "I Told You"', 'Prediction Oracle & "I Told You"')}
                  </button>
                </div>
                {data?.trading_day_et && (
                  <span className="pp-mono text-[10.5px]" style={{ color: "var(--muted)" }}>
                    CME {data.trading_day_et}
                  </span>
                )}
              </div>
              <p className="mt-0.5 text-[11px]" style={{ color: "var(--muted)" }}>
                {panelView === "oracle"
                  ? bi(
                      lang,
                      '記錄主播事前方向預言並核對 +5m/+15m/+30m 實際走勢；自動查證「I told you / 我早講過」有否事前紀錄或改口打假',
                      'Logs pre-move calls, verifies +5m/+15m/+30m market moves, and fact-checks "I told you / called it" claims against prior timestamps'
                    )
                  : bi(
                      lang,
                      data?.disclaimer || "僅反映本工具開啟期間依畫面/語音標記之觀察事件，不等於經核實戶口真實績效；來源已嚴格隔離",
                      "Session-only observed markers from stream audio/OCR — NOT audited brokerage P&L. Live / Replay / Demo sources strictly isolated."
                    )}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            <div className="segments" role="group" aria-label={bi(lang, "資料來源篩選", "Source Filter")}>
              {(["live", "replay", "synthetic", "all"] as const).map((k) => (
                <button key={k} type="button" aria-pressed={sourceFilter === k} onClick={() => setSourceFilter(k)}>
                  {lang === "en" ? SOURCE_LABELS[k][1] : SOURCE_LABELS[k][0]}
                </button>
              ))}
            </div>
            <div className="segments">
              <button type="button" aria-pressed={scope === "session"} onClick={() => setScope("session")}>
                {bi(lang, "本次開機", "Session")}
              </button>
              <button type="button" aria-pressed={scope === "all"} onClick={() => setScope("all")}>
                {bi(lang, "累計觀察", "All Time")}
              </button>
            </div>

            <button type="button" onClick={handleExport} className="pp-btn">
              <Download className="h-3.5 w-3.5" />
              JSON
            </button>
            <button type="button" onClick={handleExportCsv} className="pp-btn">
              <Download className="h-3.5 w-3.5" />
              CSV
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="pp-btn"
              style={{ color: "var(--down)" }}
            >
              <RotateCcw className="h-3.5 w-3.5" />
              {bi(lang, "清空", "Reset")}
            </button>
            <button type="button" onClick={onClose} className="pp-icon-btn" aria-label={bi(lang, "關閉", "Close")}>
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 space-y-4 overflow-y-auto p-3.5">
          {panelView === "oracle" ? (
            <>
              <div>
                <h3 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                  {bi(lang, '誰預言最準 · 主播預言與 "I Told You" 核實榜', 'Prediction Accuracy & "I Told You" Fact-Check Leaderboard')}
                  {loading ? " · ..." : ""}
                </h3>
                <div className="overflow-x-auto rounded-md border" style={{ borderColor: "var(--line)" }}>
                  <table className="w-full text-left text-xs">
                    <thead style={{ background: "var(--bar)", color: "var(--soft)" }}>
                      <tr className="border-b" style={{ borderColor: "var(--rule)" }}>
                        <th className="px-2.5 py-1.5 font-semibold">{bi(lang, "主播", "Host")}</th>
                        <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "命中 / 失準 / 平 / 待核", "Hit / Miss / Flat / Pend")}</th>
                        <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "已核命中率", "Hit Rate")}</th>
                        <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "平均走勢", "Avg Move")}</th>
                        <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, '實錘 "I Told You"', 'Verified "I Told You"')}</th>
                        <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "！事後/改口", "! Hindsight / Flip")}</th>
                      </tr>
                    </thead>
                    <tbody style={{ background: "var(--paper)" }}>
                      {!oracle || oracle.leaderboard.length === 0 ? (
                        <tr>
                          <td colSpan={6} className="px-4 py-7 text-center text-xs" style={{ color: "var(--muted)" }}>
                            {bi(
                              lang,
                              '目前尚無方向預言或「I told you / 我早講過」核實紀錄（開啟直播監看後自動累計）',
                              'No pre-move calls or "I told you" claims logged yet in this scope.'
                            )}
                          </td>
                        </tr>
                      ) : (
                        oracle.leaderboard.map((row) => (
                          <tr
                            key={`${row.channel_id}:${row.trader_name}:${row.source_kind}`}
                            className="border-b last:border-b-0"
                            style={{ borderColor: "var(--rule)" }}
                          >
                            <td className="px-2.5 py-1.5 font-semibold" style={{ color: "var(--ink)" }}>
                              <button
                                type="button"
                                onClick={() => {
                                  onHighlightTile(row.channel_id);
                                  onClose();
                                }}
                                className="hover:underline"
                              >
                                {row.trader_name}
                              </button>
                            </td>
                            <td className="pp-mono px-2.5 py-1.5 text-right">
                              <span style={{ color: "var(--up)" }}>{row.hits}H</span>
                              <span style={{ color: "var(--muted)" }}> / </span>
                              <span style={{ color: "var(--down)" }}>{row.misses}M</span>
                              <span style={{ color: "var(--muted)" }}> / {row.flats}F / {row.pending}P</span>
                            </td>
                            <td className="pp-mono px-2.5 py-1.5 text-right font-semibold">
                              {row.hit_rate_pct !== null ? (
                                <span style={{ color: row.hit_rate_pct >= 55 ? "var(--up)" : "var(--warn)" }}>
                                  {row.hit_rate_pct}% ({row.hits}/{row.hits + row.misses})
                                </span>
                              ) : (
                                <span style={{ color: "var(--muted)" }}>—</span>
                              )}
                            </td>
                            <td className="pp-mono px-2.5 py-1.5 text-right">
                              {row.avg_move_pct !== null ? (
                                <span style={{ color: row.avg_move_pct >= 0 ? "var(--up)" : "var(--down)" }}>
                                  {row.avg_move_pct >= 0 ? "+" : ""}
                                  {row.avg_move_pct}%
                                </span>
                              ) : (
                                <span style={{ color: "var(--muted)" }}>—</span>
                              )}
                            </td>
                            <td className="pp-mono px-2.5 py-1.5 text-right font-semibold" style={{ color: row.verified_i_told_you > 0 ? "var(--up)" : "var(--muted)" }}>
                              {row.verified_i_told_you}
                            </td>
                            <td className="pp-mono px-2.5 py-1.5 text-right font-semibold" style={{ color: row.hindsight_brags + row.flip_caught > 0 ? "var(--conflict)" : "var(--muted)" }}>
                              {row.hindsight_brags + row.flip_caught}
                              {row.flip_caught > 0 ? ` (${row.flip_caught} ${bi(lang, "改口", "flip")})` : ""}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>

              {oracle && oracle.recent_i_told_you.length > 0 && (
                <div>
                  <h3 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                    {bi(lang, '"I Told You / 我早講過" 實時核實紀錄', '"I Told You" Fact-Check Feed')}
                  </h3>
                  <div className="divide-y rounded-md border" style={{ borderColor: "var(--line)", background: "var(--paper)" }}>
                    {oracle.recent_i_told_you.map((ev) => {
                      const isOk = ev.verdict === "VERIFIED_ORACLE";
                      const isBad = ev.verdict === "FLIP_CAUGHT" || ev.verdict === "WRONG_CALL_BRAG" || ev.verdict === "UNVERIFIED_BRAG";
                      return (
                        <div key={ev.id} className="space-y-0.5 px-3 py-2 text-xs" style={{ borderColor: "var(--rule)" }}>
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-1.5">
                              <span
                                className="rounded px-1.5 py-px text-[10px] font-semibold"
                                style={{
                                  background: isOk ? "var(--up-bg)" : isBad ? "var(--conflict-bg)" : "var(--warn-bg)",
                                  color: isOk ? "var(--up)" : isBad ? "var(--conflict)" : "var(--warn)",
                                }}
                              >
                                {ev.verdict}
                              </span>
                              <span className="font-semibold" style={{ color: "var(--ink)" }}>{ev.trader_name}</span>
                              <span className="pp-mono text-[10.5px]" style={{ color: "var(--accent)" }}>{ev.instrument}</span>
                            </div>
                            <span className="pp-mono text-[10.5px]" style={{ color: "var(--muted)" }}>
                              {new Intl.DateTimeFormat("sv-SE", {
                                hour: "2-digit",
                                minute: "2-digit",
                                second: "2-digit",
                                hour12: false,
                              }).format(new Date(ev.timestamp_utc))}
                            </span>
                          </div>
                          <div className="text-[11.5px]" style={{ color: "var(--ink)" }}>
                            {tServerText(lang, ev.verdict_detail)}
                          </div>
                          <div className="text-[11px]" style={{ color: "var(--soft)" }}>
                            {bi(lang, `宣稱原句：「${ev.claim_quote}」`, `Claim: "${ev.claim_quote}"`)}
                            {ev.linked_quote ? ` · ${bi(lang, `對應事前預言：「${ev.linked_quote}」`, `Prior call: "${ev.linked_quote}"`)}` : ""}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div>
                <h3 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                  {bi(lang, "最近事前方向預言明細（可一鍵手動核實）", "Recent Pre-Move Predictions (1-Click Manual Grading)")}
                </h3>
                <div className="divide-y rounded-md border" style={{ borderColor: "var(--line)", background: "var(--paper)" }}>
                  {!oracle || oracle.recent_predictions.length === 0 ? (
                    <div className="px-4 py-6 text-center text-xs" style={{ color: "var(--muted)" }}>
                      {bi(lang, "尚無事前面向預言紀錄", "No pre-move calls recorded yet")}
                    </div>
                  ) : (
                    oracle.recent_predictions.map((p) => (
                      <div key={p.id} className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs" style={{ borderColor: "var(--rule)" }}>
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold" style={{ color: "var(--ink)" }}>{p.trader_name}</span>
                            <span className="pp-mono font-semibold" style={{ color: "var(--accent)" }}>{p.instrument}</span>
                            <span className="font-semibold" style={{ color: p.direction === "LONG" ? "var(--up)" : "var(--down)" }}>
                              {p.direction}
                            </span>
                            {p.target_price && (
                              <span className="pp-mono text-[10.5px]" style={{ color: "var(--soft)" }}>
                                Tgt {p.target_price}
                              </span>
                            )}
                            {p.entry_price && (
                              <span className="pp-mono text-[10.5px]" style={{ color: "var(--muted)" }}>
                                @{p.entry_price}
                                {p.checked_price ? ` → ${p.checked_price}` : ""}
                              </span>
                            )}
                            <span
                              className="rounded px-1.5 py-px text-[10px] font-semibold"
                              style={{
                                background: p.outcome === "HIT" ? "var(--up-bg)" : p.outcome === "MISS" ? "var(--down-bg)" : "var(--warn-bg)",
                                color: p.outcome === "HIT" ? "var(--up)" : p.outcome === "MISS" ? "var(--down)" : "var(--warn)",
                              }}
                            >
                              {p.outcome}
                            </span>
                          </div>
                          <div className="truncate text-[11px]" style={{ color: "var(--soft)" }} title={p.quote_text}>
                            {bi(lang, `「${p.quote_text}」`, `"${p.quote_text}"`)}
                          </div>
                        </div>
                        <div className="flex shrink-0 items-center gap-1">
                          <button type="button" onClick={() => handleResolvePrediction(p.id, "HIT")} className="pp-btn h-[21px] px-1.5 text-[10.5px]" style={{ color: "var(--up)" }}>
                            {bi(lang, "命中", "Hit")}
                          </button>
                          <button type="button" onClick={() => handleResolvePrediction(p.id, "MISS")} className="pp-btn h-[21px] px-1.5 text-[10.5px]" style={{ color: "var(--down)" }}>
                            {bi(lang, "失準", "Miss")}
                          </button>
                          <button type="button" onClick={() => handleResolvePrediction(p.id, "FLAT")} className="pp-btn h-[21px] px-1.5 text-[10.5px]">
                            {bi(lang, "盤整", "Flat")}
                          </button>
                          <button type="button" onClick={() => handleResolvePrediction(p.id, "！")} className="pp-btn h-[21px] px-1.5 text-[10.5px]" style={{ color: "var(--conflict)" }}>
                            ！
                          </button>
                        </div>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </>
          ) : (
            <>
          <div>
            <h3 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
              {bi(lang, "交易員觀測統計（按已決筆數排序）", "Observed Trader Stats (Sorted by Resolved Trades)")}
              {loading ? bi(lang, " · 更新中", " · Loading...") : ""}
            </h3>
            <div className="overflow-x-auto rounded-md border" style={{ borderColor: "var(--line)" }}>
              <table className="w-full text-left text-xs">
                <thead style={{ background: "var(--bar)", color: "var(--soft)" }}>
                  <tr className="border-b" style={{ borderColor: "var(--rule)" }}>
                    <th className="px-2.5 py-1.5 font-semibold">{bi(lang, "主播", "Host")}</th>
                    <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "觀測時長", "Observed")}</th>
                    <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "勝 / 負 / 平 / ！未決", "W / L / BE / ! Open")}</th>
                    <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "已決勝率", "Win Rate")}</th>
                    <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "單筆累計盈虧", "Trade P&L")}</th>
                    <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "畫面一致指", "Congruence")}</th>
                    <th className="px-2.5 py-1.5 text-right font-semibold">{bi(lang, "下單 / 衝突", "Clicks / !")}</th>
                  </tr>
                </thead>
                <tbody style={{ background: "var(--paper)" }}>
                  {!data || data.leaderboard.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="px-4 py-7 text-center text-xs" style={{ color: "var(--muted)" }}>
                        {bi(
                          lang,
                          `目前「${SOURCE_LABELS[sourceFilter][0]}」尚無觀測交易紀錄（僅於工具開啟期間累計）`,
                          `No observed trades recorded in "${SOURCE_LABELS[sourceFilter][1]}" yet (session-only log).`
                        )}
                      </td>
                    </tr>
                  ) : (
                    data.leaderboard.map((row) => {
                      const highUnresolved = (row.unresolved_ratio_pct ?? 0) > 25;
                      return (
                        <tr
                          key={`${row.channel_id}:${row.trader_name}:${row.source_kind || ""}`}
                          className="border-b last:border-b-0"
                          style={{ borderColor: "var(--rule)" }}
                        >
                          <td className="px-2.5 py-1.5 font-semibold" style={{ color: "var(--ink)" }}>
                            <button
                              type="button"
                              onClick={() => {
                                onHighlightTile(row.channel_id);
                                onClose();
                              }}
                              className="hover:underline"
                            >
                              {row.trader_name}
                            </button>
                            {row.red_day_flagged && (
                              <span
                                className="ml-1.5 rounded px-1 py-px text-[10px]"
                                style={{ background: "var(--down-bg)", color: "var(--down)" }}
                              >
                                {bi(lang, "日虧", "Red Day")}
                              </span>
                            )}
                            {highUnresolved && (
                              <span
                                className="pp-mono ml-1.5 rounded px-1 py-px text-[9.5px]"
                                style={{ background: "var(--conflict-bg)", color: "var(--conflict)" }}
                                title={bi(
                                  lang,
                                  "未決/未知筆數比例偏高，已決勝率可能受倖存者偏差影響",
                                  "High unresolved ratio — resolved win rate may be biased"
                                )}
                              >
                                {bi(lang, `未知率 ${row.unresolved_ratio_pct}%`, `Unres ${row.unresolved_ratio_pct}%`)}
                              </span>
                            )}
                          </td>
                          <td className="pp-mono px-2.5 py-1.5 text-right" style={{ color: "var(--soft)" }}>
                            {row.observed_minutes}m
                          </td>
                          <td className="pp-mono px-2.5 py-1.5 text-right">
                            <span style={{ color: "var(--up)" }}>{row.wins}W</span> /{" "}
                            <span style={{ color: "var(--down)" }}>{row.losses}L</span> /{" "}
                            <span style={{ color: "var(--muted)" }}>{row.breakeven}BE</span> /{" "}
                            <span className="font-semibold" style={{ color: "var(--conflict)" }}>{lang === "en" ? "!" : "！"}{row.unresolved}</span>
                          </td>
                          <td className="pp-mono px-2.5 py-1.5 text-right font-semibold" style={{ color: "var(--accent)" }}>
                            {row.win_rate_pct !== null ? `${row.win_rate_pct}%` : (lang === "en" ? "!" : "！")}
                          </td>
                          <td
                            className="pp-mono px-2.5 py-1.5 text-right font-semibold"
                            style={{
                              color:
                                row.pnl_known_count === 0
                                  ? "var(--muted)"
                                  : row.observed_pnl_usd >= 0
                                  ? "var(--up)"
                                  : "var(--down)",
                            }}
                            title={bi(
                              lang,
                              `僅加總有明確單筆金額之 ${row.pnl_known_count} 筆交易，排除累計日盈虧`,
                              `Sums only ${row.pnl_known_count} trades with explicit per-trade P&L (excludes cumulative day P&L)`
                            )}
                          >
                            {row.pnl_known_count === 0
                              ? (lang === "en" ? "!" : "！")
                              : `${row.observed_pnl_usd >= 0 ? "+" : ""}$${row.observed_pnl_usd.toLocaleString()}`}
                          </td>
                          <td className="pp-mono px-2.5 py-1.5 text-right" style={{ color: "var(--soft)" }}>
                            {row.avg_congruence !== null ? `${row.avg_congruence}` : (lang === "en" ? "!" : "！")}
                          </td>
                          <td className="pp-mono px-2.5 py-1.5 text-right" style={{ color: "var(--soft)" }}>
                            {row.order_clicks} /{" "}
                            <span style={{ color: "var(--conflict)" }}>{row.contradictions}</span>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </div>

          <div>
            <div className="mb-1.5 flex items-center justify-between">
              <h3 className="text-[11px] font-semibold uppercase tracking-wider" style={{ color: "var(--muted)" }}>
                {bi(
                  lang,
                  `最近觀測交易流水（標記「！」可手動核實結果與單筆金額，共 ${totalMatching} 筆）`,
                  `Recent Observed Trades (Click W/L/BE/! to Grade · ${totalMatching} total)`
                )}
              </h3>
            </div>
            <div className="divide-y rounded-md border" style={{ borderColor: "var(--line)", background: "var(--paper)" }}>
              {!data || data.recent_trades.length === 0 ? (
                <div className="p-4 text-center text-xs" style={{ color: "var(--muted)" }}>
                  {bi(lang, "尚無交易事件", "No trade events observed yet")}
                </div>
              ) : (
                data.recent_trades.map((t) => {
                  const isEditing = editingPnlId === t.id;
                  return (
                    <div
                      key={t.id}
                      className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 text-xs"
                      style={{ borderColor: "var(--rule)" }}
                    >
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="font-semibold" style={{ color: "var(--ink)" }}>
                          {t.trader_name}
                        </span>
                        <span
                          className="pp-mono rounded px-1.5 py-px text-[10.5px] font-semibold"
                          style={{ background: "var(--bar)", color: "var(--accent)" }}
                        >
                          {t.instrument}
                        </span>
                        <span
                          className="font-semibold"
                          style={{
                            color:
                              t.direction === "LONG"
                                ? "var(--up)"
                                : t.direction === "SHORT"
                                ? "var(--down)"
                                : "var(--conflict)",
                          }}
                        >
                          {t.direction}
                        </span>
                        {t.position_size && <span style={{ color: "var(--soft)" }}>{t.position_size}</span>}
                        <span
                          className="rounded px-1.5 py-px text-[10px] font-semibold"
                          style={{
                            background:
                              t.outcome === "WIN"
                                ? "var(--up-bg)"
                                : t.outcome === "LOSS"
                                ? "var(--down-bg)"
                                : t.outcome === "！"
                                ? "var(--conflict-bg)"
                                : "var(--bar)",
                            color:
                              t.outcome === "WIN"
                                ? "var(--up)"
                                : t.outcome === "LOSS"
                                ? "var(--down)"
                                : t.outcome === "！"
                                ? "var(--conflict)"
                                : "var(--soft)",
                          }}
                        >
                          {t.outcome}
                        </span>
                        {t.pnl_usd !== null && (
                          <span
                            className="pp-mono font-semibold"
                            style={{ color: t.pnl_usd >= 0 ? "var(--up)" : "var(--down)" }}
                          >
                            {t.pnl_usd >= 0 ? "+" : ""}${t.pnl_usd}
                            {t.pnl_scope === "day" && (
                              <span className="ml-0.5 text-[9.5px] font-normal" style={{ color: "var(--muted)" }}>
                                {bi(lang, "(日)", "(day)")}
                              </span>
                            )}
                          </span>
                        )}
                        {t.evidence && (
                          <span className="max-w-xs truncate text-[10.5px]" style={{ color: "var(--muted)" }} title={tServerText(lang, t.evidence)}>
                            {tServerText(lang, t.evidence)}
                          </span>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-1">
                        {isEditing ? (
                          <>
                            <input
                              type="number"
                              step="0.01"
                              value={pnlInput}
                              onChange={(e) => setPnlInput(e.target.value)}
                              placeholder="±USD"
                              className="pp-input pp-mono h-[20px] w-20 px-1.5 text-[10.5px]"
                            />
                            <button
                              type="button"
                              onClick={() => {
                                const val = pnlInput.trim() === "" ? null : Number(pnlInput);
                                const out = val !== null && val < 0 ? "LOSS" : val !== null && val > 0 ? "WIN" : t.outcome === "OPEN" ? "BREAKEVEN" : t.outcome;
                                handleResolve(t.id, out, Number.isFinite(val) ? val : null, false);
                              }}
                              className="pp-btn pp-btn-solid h-[20px] px-1.5 text-[10px]"
                            >
                              {bi(lang, "存", "Save")}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleResolve(t.id, t.outcome === "OPEN" ? "！" : t.outcome, null, true)}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                              title={bi(lang, "清除誤植金額", "Clear P&L amount")}
                            >
                              {bi(lang, "清$", "Clr$")}
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setEditingPnlId(null);
                                setPnlInput("");
                              }}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                            >
                              {bi(lang, "取消", "Cancel")}
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              onClick={() => handleResolve(t.id, "WIN")}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                              style={{ color: "var(--up)" }}
                            >
                              {bi(lang, "勝", "W")}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleResolve(t.id, "LOSS")}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                              style={{ color: "var(--down)" }}
                            >
                              {bi(lang, "負", "L")}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleResolve(t.id, "BREAKEVEN")}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                            >
                              {bi(lang, "平", "BE")}
                            </button>
                            <button
                              type="button"
                              onClick={() => handleResolve(t.id, "！")}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                              style={{ color: "var(--conflict)" }}
                            >
                              {bi(lang, "！未決", "! Unres")}
                            </button>
                            <button
                              type="button"
                              onClick={() => {
                                setEditingPnlId(t.id);
                                setPnlInput(t.pnl_usd !== null ? String(t.pnl_usd) : "");
                              }}
                              className="pp-btn h-[20px] px-1.5 text-[10px]"
                              title={bi(lang, "補錄或清除單筆盈虧金額", "Edit or clear trade P&L")}
                            >
                              $
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })
              )}
            </div>

            {data && totalMatching > data.recent_trades.length && tradesLimit < 200 && (
              <div className="mt-2 flex justify-center">
                <button
                  type="button"
                  onClick={() => setTradesLimit((l) => Math.min(200, l + 50))}
                  className="pp-btn"
                >
                  {bi(
                    lang,
                    `載入更多交易（已顯示 ${data.recent_trades.length} / ${totalMatching}）`,
                    `Load more trades (${data.recent_trades.length} / ${totalMatching})`
                  )}
                </button>
              </div>
            )}
          </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
