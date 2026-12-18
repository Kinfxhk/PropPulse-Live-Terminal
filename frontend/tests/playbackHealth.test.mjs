import assert from "node:assert/strict";
import {
  advanceStallState,
  computePresentedPlaybackMetrics,
  enqueueWsFmp4Chunk,
  isFmp4InitSegment,
  moofHasVideoKeyframe,
  shouldReportPlaybackHealth,
} from "../src/playbackHealth.ts";

function makeBox(type, body) {
  const out = new Uint8Array(8 + body.length);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, out.length, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(body, 8);
  return out;
}

function concatBytes(...arrs) {
  const total = arrs.reduce((s, a) => s + a.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrs) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

function makeFakeInit() {
  return concatBytes(makeBox("ftyp", new Uint8Array(12)), makeBox("moov", new Uint8Array(24)));
}

function makeFakeFrag(isKeyFrame, seqId) {
  // tfhd: flags=0x000020 (default-sample-flags-present), track_id=1, default_sample_flags
  const tfhdBody = new Uint8Array(12);
  const dv = new DataView(tfhdBody.buffer);
  dv.setUint32(0, 0x00000020, false);
  dv.setUint32(4, 1, false);
  // bit 16 (0x00010000) == 0 => sync/IDR; 0x00010000 => non-sync P/B frame
  dv.setUint32(8, isKeyFrame ? 0x02000000 : 0x01010000, false);
  const traf = makeBox("traf", makeBox("tfhd", tfhdBody));
  const moof = makeBox("moof", traf);
  const mdatPayload = new Uint8Array(16);
  mdatPayload[0] = seqId & 0xff;
  const mdat = makeBox("mdat", mdatPayload);
  return concatBytes(moof, mdat);
}

// 1. Presented FPS excludes dropped frames (30 total, 6 dropped in 1.0s => 24.0 fps, 20.0% drop, 30.0 sourceFps)
const m1 = computePresentedPlaybackMetrics(
  { ts: 1000, total: 100, dropped: 10 },
  { ts: 2000, total: 130, dropped: 16 },
  [33, 33, 34, 42, 48, 33],
  1.4,
  0
);
assert.ok(m1, "Expected metrics for 1000ms window");
assert.equal(m1.renderedFps, 24.0);
assert.equal(m1.sourceFps, 30.0);
assert.equal(m1.droppedPct, 20.0);
assert.equal(m1.frameTimeP95Ms, 48);

// 2. Replay, seek cooldown, paused, hidden & offscreen tiles strictly isolated from health reporting
const baseCtx = {
  slowMoActive: false,
  paused: false,
  playbackRate: 1.0,
  tileVisible: true,
  documentHidden: false,
  nowMs: 5000,
  seekCooldownUntilMs: 0,
};
assert.equal(shouldReportPlaybackHealth(baseCtx), true);
assert.equal(shouldReportPlaybackHealth({ ...baseCtx, slowMoActive: true }), false);
assert.equal(shouldReportPlaybackHealth({ ...baseCtx, playbackRate: 0.5 }), false);
assert.equal(shouldReportPlaybackHealth({ ...baseCtx, paused: true }), false);
assert.equal(shouldReportPlaybackHealth({ ...baseCtx, tileVisible: false }), false);
assert.equal(shouldReportPlaybackHealth({ ...baseCtx, documentHidden: true }), false);
assert.equal(shouldReportPlaybackHealth({ ...baseCtx, seekCooldownUntilMs: 6500 }), false);

// 3. stallCount strictly accumulates across multiple stalls & recoveries (never resets on flip!)
const st = { lastCt: -1, lastProgressMs: 0, isStalled: false, stallCount: 0 };
const liveOpts = { mseActive: true, hidden: false, paused: false, slowMoActive: false, stallThresholdMs: 5500 };
advanceStallState(st, 10.0, 1000, liveOpts);
let res = advanceStallState(st, 10.0, 7000, liveOpts); // Stall #1 (>5.5s)
assert.equal(res.stalled, true);
assert.equal(res.stallCount, 1);
res = advanceStallState(st, 10.0, 9000, liveOpts); // Still stalled -> stays 1
assert.equal(res.stallCount, 1);
res = advanceStallState(st, 11.2, 10000, liveOpts); // Recovers -> stays 1
assert.equal(res.stalled, false);
assert.equal(res.stallCount, 1);
res = advanceStallState(st, 11.2, 16500, liveOpts); // Stall #2 -> increments to 2!
assert.equal(res.stalled, true);
assert.equal(res.stallCount, 2);

// 4. Stage-3 Browser WS fMP4 queue IDR-aligned overload recovery (preserves init & 0 leading non-IDR orphans!)
const initSeg = makeFakeInit();
assert.equal(isFmp4InitSegment(initSeg), true);
assert.equal(moofHasVideoKeyframe(makeFakeFrag(true, 1)), true);
assert.equal(moofHasVideoKeyframe(makeFakeFrag(false, 2)), false);

const qState = { queue: [], awaitingKf: false, droppedChunks: 0 };
enqueueWsFmp4Chunk(qState, initSeg, 10);
// Push 5 GOPs (4 fragments per GOP = 20 fragments) into maxQueue=10
for (let g = 0; g < 5; g++) {
  enqueueWsFmp4Chunk(qState, makeFakeFrag(true, g * 4 + 1), 10);
  for (let p = 1; p < 4; p++) {
    enqueueWsFmp4Chunk(qState, makeFakeFrag(false, g * 4 + 1 + p), 10);
  }
}
assert.ok(qState.droppedChunks > 0, "Expected GOP drops under overflow");
assert.equal(isFmp4InitSegment(qState.queue[0]), true, "Init segment MUST remain pinned at index 0");
assert.equal(
  moofHasVideoKeyframe(qState.queue[1]),
  true,
  "First media chunk after WS overflow MUST be an IDR keyframe (0 leading non-IDR orphans!)"
);

// Single very long GOP overflowing queue -> drains stale media & latches awaitingKf until next IDR!
const longState = { queue: [], awaitingKf: false, droppedChunks: 0 };
enqueueWsFmp4Chunk(longState, initSeg, 6);
enqueueWsFmp4Chunk(longState, makeFakeFrag(true, 1), 6);
for (let i = 2; i <= 10; i++) {
  enqueueWsFmp4Chunk(longState, makeFakeFrag(false, i), 6);
}
assert.equal(longState.awaitingKf, true);
assert.equal(longState.queue.length, 1); // Only pinned init remains while waiting for IDR
enqueueWsFmp4Chunk(longState, makeFakeFrag(true, 11), 6);
assert.equal(longState.awaitingKf, false);
assert.equal(longState.queue.length, 2);
assert.equal(moofHasVideoKeyframe(longState.queue[1]), true);

console.log("FRONTEND_PLAYBACK_HEALTH_TESTS_OK (all 4 suites passed)");
