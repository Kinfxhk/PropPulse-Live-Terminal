import { create } from "zustand";
import type { JudgmentItem, StateSnapshot, TileState, UserSettings, UtteranceItem } from "../types";

interface TerminalStore {
  snapshot: StateSnapshot | null;
  tilesById: Record<string, TileState>;
  visibleIds: string[];
  speechItems: UtteranceItem[];
  judgments: JudgmentItem[];
  wsConnected: boolean;
  wsHasConnectedOnce: boolean;
  syncSignal: number;
  highlightedId: string | null;
  focusedId: string | null;
  layoutLocked: boolean;
  lockedOrder: string[];
  unmutedIds: string[];
  toastMsg: string | null;
  settingsInFlight: number;

  applySnapshot: (snap: StateSnapshot) => void;
  patchSettingsOptimistic: (patch: Partial<UserSettings>) => UserSettings | null;
  beginSettingsUpdate: () => void;
  endSettingsUpdate: () => void;
  setInitialFeed: (speech: UtteranceItem[], judgments: JudgmentItem[]) => void;
  pushUtterance: (u: UtteranceItem) => void;
  pushJudgment: (j: JudgmentItem) => void;
  clearSyntheticFeed: () => void;
  setWsConnected: (connected: boolean) => void;
  bumpSyncSignal: () => void;
  setHighlightedId: (cid: string | null) => void;
  setFocusedId: (cid: string | null) => void;
  toggleLayoutLock: () => void;
  toggleMute: (cid: string) => void;
  soloChannel: (cid: string) => void;
  muteAll: () => void;
  setToastMsg: (msg: string | null) => void;
}

function tileChanged(prev: TileState | undefined, next: TileState): boolean {
  if (!prev) return true;
  if (
    prev.active_host_name !== next.active_host_name ||
    prev.active_host_id !== next.active_host_id ||
    prev.active_stream_url !== next.active_stream_url ||
    prev.active_platform !== next.active_platform ||
    prev.live_title !== next.live_title ||
    prev.is_live !== next.is_live ||
    prev.is_replay_test !== next.is_replay_test ||
    prev.source_kind !== next.source_kind ||
    prev.is_sim_or_replay !== next.is_sim_or_replay ||
    prev.account_type !== next.account_type ||
    prev.status !== next.status ||
    prev.status_light !== next.status_light ||
    prev.direction !== next.direction ||
    prev.direction_bias !== next.direction_bias ||
    prev.instrument !== next.instrument ||
    prev.raw_contract !== next.raw_contract ||
    prev.position_size !== next.position_size ||
    prev.entry_price !== next.entry_price ||
    prev.stop_loss !== next.stop_loss ||
    prev.take_profit !== next.take_profit ||
    prev.chart_timeframe !== next.chart_timeframe ||
    prev.chart_visual_bias !== next.chart_visual_bias ||
    prev.vlm_updated_utc !== next.vlm_updated_utc ||
    prev.pinned !== next.pinned ||
    prev.overlay_enabled !== next.overlay_enabled ||
    prev.asr_active !== next.asr_active ||
    prev.ocr_active !== next.ocr_active ||
    prev.asr_override !== next.asr_override ||
    prev.ocr_override !== next.ocr_override ||
    prev.size_tier !== next.size_tier ||
    prev.daily_pnl_text !== next.daily_pnl_text ||
    prev.unrealized_pnl_text !== next.unrealized_pnl_text ||
    prev.in_trade_while_red !== next.in_trade_while_red ||
    prev.last_utterance !== next.last_utterance ||
    prev.last_updated_utc !== next.last_updated_utc ||
    prev.ad_break !== next.ad_break ||
    prev.ingest_engine !== next.ingest_engine ||
    prev.platform_detected !== next.platform_detected ||
    prev.cam_kind !== next.cam_kind ||
    prev.cam_kind_override !== next.cam_kind_override ||
    (prev.sub_hosts?.length || 0) !== (next.sub_hosts?.length || 0) ||
    prev.i_told_you_verified !== next.i_told_you_verified ||
    prev.i_told_you_unverified !== next.i_told_you_unverified ||
    prev.overlay.pts_ms !== next.overlay.pts_ms ||
    prev.latency.total_lag_s !== next.latency.total_lag_s ||
    prev.latency.state !== next.latency.state ||
    prev.worker.running !== next.worker.running ||
    prev.worker.pid !== next.worker.pid ||
    prev.worker.restarts !== next.worker.restarts ||
    prev.worker.circuit_open !== next.worker.circuit_open ||
    prev.worker.error !== next.worker.error ||
    prev.worker.rss_mb !== next.worker.rss_mb ||
    prev.worker.degraded_level !== next.worker.degraded_level ||
    prev.overlay.webcam_roi?.join(",") !== next.overlay.webcam_roi?.join(",") ||
    prev.overlay.dom_roi?.join(",") !== next.overlay.dom_roi?.join(",") ||
    prev.conflicts.length !== next.conflicts.length ||
    prev.congruence.display_text !== next.congruence.display_text ||
    prev.action.display_text !== next.action.display_text
  ) {
    return true;
  }
  return false;
}

export const useTerminalStore = create<TerminalStore>((set, get) => ({
  snapshot: null,
  tilesById: {},
  visibleIds: [],
  speechItems: [],
  judgments: [],
  wsConnected: false,
  wsHasConnectedOnce: false,
  syncSignal: 0,
  highlightedId: null,
  focusedId: null,
  layoutLocked: false,
  lockedOrder: [],
  unmutedIds: [],
  toastMsg: null,
  settingsInFlight: 0,

  applySnapshot: (snap) =>
    set((state) => {
      const nextById: Record<string, TileState> = {};
      const nextIds: string[] = [];
      let mapChanged = Object.keys(state.tilesById).length !== snap.visible_tiles.length;

      for (const t of snap.visible_tiles) {
        nextIds.push(t.channel_id);
        const prev = state.tilesById[t.channel_id];
        if (tileChanged(prev, t)) {
          nextById[t.channel_id] = t;
          mapChanged = true;
        } else {
          nextById[t.channel_id] = prev!;
        }
      }

      const idsChanged =
        nextIds.length !== state.visibleIds.length ||
        nextIds.some((id, idx) => id !== state.visibleIds[idx]);

      const demoStopped = Boolean(state.snapshot?.demo_active) && !snap.demo_active;
      // Preserve in-flight optimistic settings so 4 Hz WebSocket snapshots never snap back checkboxes/sliders!
      const effectiveSnap =
        state.settingsInFlight > 0 && state.snapshot
          ? { ...snap, settings: state.snapshot.settings }
          : snap;
      return {
        snapshot: effectiveSnap,
        tilesById: mapChanged ? nextById : state.tilesById,
        visibleIds: idsChanged ? nextIds : state.visibleIds,
        ...(demoStopped
          ? {
              speechItems: state.speechItems.filter(
                (u) => u.source_kind !== "synthetic" && !String(u.channel_id || "").startsWith("demo_slot_")
              ),
              judgments: state.judgments.filter(
                (j) => j.source_kind !== "synthetic" && !String(j.channel_id || "").startsWith("demo_slot_")
              ),
            }
          : {}),
      };
    }),

  patchSettingsOptimistic: (patch) => {
    const cur = get().snapshot;
    if (!cur) return null;
    const merged: UserSettings = { ...cur.settings, ...patch };
    set({ snapshot: { ...cur, settings: merged } });
    return merged;
  },
  beginSettingsUpdate: () => set((s) => ({ settingsInFlight: s.settingsInFlight + 1 })),
  endSettingsUpdate: () => set((s) => ({ settingsInFlight: Math.max(0, s.settingsInFlight - 1) })),

  setInitialFeed: (speech, judgments) => set({ speechItems: speech, judgments }),
  pushUtterance: (u) => set((s) => ({ speechItems: [u, ...s.speechItems].slice(0, 200) })),
  pushJudgment: (j) => set((s) => ({ judgments: [j, ...s.judgments].slice(0, 200) })),
  clearSyntheticFeed: () =>
    set((s) => ({
      speechItems: s.speechItems.filter(
        (u) => u.source_kind !== "synthetic" && !String(u.channel_id || "").startsWith("demo_slot_")
      ),
      judgments: s.judgments.filter(
        (j) => j.source_kind !== "synthetic" && !String(j.channel_id || "").startsWith("demo_slot_")
      ),
    })),
  setWsConnected: (connected) =>
    set((s) => ({ wsConnected: connected, wsHasConnectedOnce: s.wsHasConnectedOnce || connected })),
  bumpSyncSignal: () => set((s) => ({ syncSignal: s.syncSignal + 1 })),
  setHighlightedId: (cid) => set({ highlightedId: cid }),
  setFocusedId: (cid) => set({ focusedId: cid }),

  toggleLayoutLock: () =>
    set((s) => {
      const nextLocked = !s.layoutLocked;
      return {
        layoutLocked: nextLocked,
        lockedOrder: nextLocked ? [...s.visibleIds] : s.lockedOrder,
      };
    }),

  toggleMute: (cid) =>
    set((s) => {
      const exists = s.unmutedIds.includes(cid);
      return {
        unmutedIds: exists ? s.unmutedIds.filter((x) => x !== cid) : [...s.unmutedIds, cid],
      };
    }),

  soloChannel: (cid) =>
    set((s) => {
      if (s.unmutedIds.length === 1 && s.unmutedIds[0] === cid) {
        return { unmutedIds: [] };
      }
      return { unmutedIds: [cid] };
    }),

  muteAll: () => set({ unmutedIds: [] }),
  setToastMsg: (msg) => set({ toastMsg: msg }),
}));
