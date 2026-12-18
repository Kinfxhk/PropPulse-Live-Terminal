import type { PlaybackMetrics } from "./types";

export interface QualitySample {
  ts: number;
  total: number;
  dropped: number;
}

export interface HealthGuardContext {
  slowMoActive: boolean;
  paused: boolean;
  playbackRate: number;
  tileVisible: boolean;
  documentHidden: boolean;
  nowMs: number;
  seekCooldownUntilMs: number;
}

export interface StallTrackerState {
  lastCt: number;
  lastProgressMs: number;
  isStalled: boolean;
  stallCount: number;
}

export interface WsFmp4QueueState {
  queue: Uint8Array[];
  awaitingKf: boolean;
  droppedChunks: number;
}

/**
 * Compute true presented FPS (W3C VideoPlaybackQuality: `totalVideoFrames` INCLUDES `droppedVideoFrames`!).
 * Example: 30 total frames with 6 dropped over 1.0s => renderedFps=24.0, sourceFps=30.0, droppedPct=20.0.
 */
export function computePresentedPlaybackMetrics(
  prev: QualitySample,
  cur: QualitySample,
  frameDeltasMs: number[],
  bufferSec: number,
  stallCount: number
): PlaybackMetrics | null {
  const dtMs = cur.ts - prev.ts;
  if (dtMs < 700) return null;
  const dtS = dtMs / 1000;
  const dTotal = Math.max(0, cur.total - prev.total);
  const dDrop = Math.max(0, cur.dropped - prev.dropped);
  const dPresented = Math.max(0, dTotal - dDrop);
  const renderedFps = Number((dPresented / dtS).toFixed(1));
  const sourceFps = Number((dTotal / dtS).toFixed(1));
  const droppedPct = dTotal > 0 ? Number(((dDrop / dTotal) * 100).toFixed(1)) : 0;

  let p95 = renderedFps > 1 ? Number((1000 / renderedFps).toFixed(1)) : 0;
  if (frameDeltasMs.length >= 5) {
    const sorted = [...frameDeltasMs].sort((a, b) => a - b);
    p95 = Number(sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))].toFixed(1));
  }

  return {
    renderedFps,
    sourceFps,
    droppedPct,
    frameTimeP95Ms: p95,
    bufferSec: Number(Math.max(0, bufferSec).toFixed(2)),
    stallCount,
    visible: true,
  };
}

/**
 * Isolate playback health reporting from 0.5x slow-mo replay, manual/auto seek cooldowns,
 * paused video, hidden tabs, and scrolled-off-screen tiles so one tile never triggers false shedding!
 */
export function shouldReportPlaybackHealth(ctx: HealthGuardContext): boolean {
  if (ctx.slowMoActive) return false;
  if (ctx.paused) return false;
  if (ctx.playbackRate < 0.95) return false;
  if (!ctx.tileVisible) return false;
  if (ctx.documentHidden) return false;
  if (ctx.nowMs < ctx.seekCooldownUntilMs) return false;
  return true;
}

/**
 * Pure stall edge tracker that strictly accumulates `stallCount` across stalls without resetting
 * on React state flips!
 */
export function advanceStallState(
  state: StallTrackerState,
  ct: number,
  nowMs: number,
  opts: { mseActive: boolean; hidden: boolean; paused: boolean; slowMoActive: boolean; stallThresholdMs?: number }
): { stalled: boolean; stallCount: number; changed: boolean } {
  const prevStalled = state.isStalled;
  const threshold = opts.stallThresholdMs ?? 5500;
  if (opts.paused || opts.hidden || opts.slowMoActive) {
    state.lastCt = ct;
    state.lastProgressMs = nowMs;
    state.isStalled = false;
    return { stalled: false, stallCount: state.stallCount, changed: prevStalled !== false };
  }
  if (state.lastCt < 0 || Math.abs(ct - state.lastCt) > 0.04) {
    state.lastCt = ct;
    state.lastProgressMs = nowMs;
    state.isStalled = false;
  } else if (opts.mseActive && nowMs - state.lastProgressMs > threshold) {
    if (!state.isStalled) {
      state.stallCount += 1;
    }
    state.isStalled = true;
  }
  return { stalled: state.isStalled, stallCount: state.stallCount, changed: prevStalled !== state.isStalled };
}

function readU32(u8: Uint8Array, off: number): number {
  return ((u8[off] << 24) | (u8[off + 1] << 16) | (u8[off + 2] << 8) | u8[off + 3]) >>> 0;
}

function boxTypeAt(u8: Uint8Array, off: number): string {
  return String.fromCharCode(u8[off], u8[off + 1], u8[off + 2], u8[off + 3]);
}

/** Returns true if chunk starts with an ISO-BMFF init box (`ftyp` or `moov`). */
export function isFmp4InitSegment(u8: Uint8Array): boolean {
  if (u8.length < 8) return false;
  const bt = boxTypeAt(u8, 4);
  return bt === "ftyp" || bt === "moov";
}

/**
 * ISO 14496-12 check: does this `moof` (+ `mdat`) fragment's video track (track_id === 1)
 * begin with an IDR sync sample (`sample_is_non_sync_sample == 0`)?
 */
export function moofHasVideoKeyframe(u8: Uint8Array): boolean {
  if (u8.length < 16 || boxTypeAt(u8, 4) !== "moof") return false;
  const moofSize = Math.min(u8.length, readU32(u8, 0));
  let pos = 8;
  while (pos + 8 <= moofSize) {
    const sz = readU32(u8, pos);
    if (sz < 8 || pos + sz > moofSize) break;
    if (boxTypeAt(u8, pos + 4) === "traf") {
      let tpos = pos + 8;
      const tend = pos + sz;
      let trackId: number | null = null;
      let defFlags = 0;
      let firstFlags: number | null = null;
      while (tpos + 8 <= tend) {
        const tsz = readU32(u8, tpos);
        if (tsz < 8 || tpos + tsz > tend) break;
        const tbt = boxTypeAt(u8, tpos + 4);
        const bodyStart = tpos + 8;
        const bodyLen = tsz - 8;
        if (tbt === "tfhd" && bodyLen >= 8) {
          const tfFlags = (u8[bodyStart + 1] << 16) | (u8[bodyStart + 2] << 8) | u8[bodyStart + 3];
          trackId = readU32(u8, bodyStart + 4);
          let off = 8;
          if (tfFlags & 0x01) off += 8;
          if (tfFlags & 0x02) off += 4;
          if (tfFlags & 0x08) off += 4;
          if (tfFlags & 0x10) off += 4;
          if ((tfFlags & 0x20) && off + 4 <= bodyLen) {
            defFlags = readU32(u8, bodyStart + off);
          }
        } else if (tbt === "trun" && bodyLen >= 8) {
          const trFlags = (u8[bodyStart + 1] << 16) | (u8[bodyStart + 2] << 8) | u8[bodyStart + 3];
          let off = 8;
          if (trFlags & 0x001) off += 4;
          if ((trFlags & 0x004) && off + 4 <= bodyLen) {
            firstFlags = readU32(u8, bodyStart + off);
          } else if (trFlags & 0x400) {
            if (trFlags & 0x100) off += 4;
            if (trFlags & 0x200) off += 4;
            if (off + 4 <= bodyLen) {
              firstFlags = readU32(u8, bodyStart + off);
            }
          }
        }
        tpos += tsz;
      }
      if (trackId === 1) {
        const eff = firstFlags !== null ? firstFlags : defFlags;
        return (eff & 0x00010000) === 0;
      }
    }
    pos += sz;
  }
  return false;
}

/**
 * Stage-3 Browser WebSocket fMP4 Queue with IDR-Aligned Overload Recovery:
 * - Init segments (`ftyp`/`moov`) are NEVER evicted; a newer init replaces stale pre-init queue items.
 * - Under overload (`queue.length >= maxQueue`), evicts an ENTIRE oldest GOP up to the next IDR chunk,
 *   or drains media and latches `awaitingKf=true` until a clean IDR fragment arrives!
 */
export function enqueueWsFmp4Chunk(state: WsFmp4QueueState, chunk: Uint8Array, maxQueue = 64): void {
  if (chunk.length === 0) return;
  const isInit = isFmp4InitSegment(chunk);
  if (isInit) {
    // Keep newest init segment pinned; clear stale older init/media queued behind it
    state.queue = [chunk];
    state.awaitingKf = false;
    return;
  }

  const isKf = moofHasVideoKeyframe(chunk);
  if (state.awaitingKf) {
    if (!isKf) {
      state.droppedChunks += 1;
      return;
    }
    state.awaitingKf = false;
  }

  if (state.queue.length >= maxQueue) {
    const mediaIdx: number[] = [];
    for (let i = 0; i < state.queue.length; i++) {
      if (!isFmp4InitSegment(state.queue[i])) mediaIdx.push(i);
    }
    if (mediaIdx.length > 0) {
      const firstM = mediaIdx[0];
      let nextKfIdx = -1;
      for (let j = 1; j < mediaIdx.length; j++) {
        if (moofHasVideoKeyframe(state.queue[mediaIdx[j]])) {
          nextKfIdx = mediaIdx[j];
          break;
        }
      }
      if (nextKfIdx > firstM) {
        const dropCount = nextKfIdx - firstM;
        state.queue.splice(firstM, dropCount);
        state.droppedChunks += dropCount;
      } else {
        // Single long GOP filled the queue -> keep pinned init, drop stale media, resync on IDR!
        state.droppedChunks += mediaIdx.length;
        state.queue = state.queue.filter((c) => isFmp4InitSegment(c));
        if (!isKf) {
          state.droppedChunks += 1;
          state.awaitingKf = true;
          return;
        }
      }
    }
  }

  state.queue.push(chunk);
}
