import assert from "node:assert/strict";
import test from "node:test";
import { useTerminalStore } from "../src/store/useTerminalStore.ts";

test("a tile follows source and host changes even while telemetry is idle", () => {
  const { applySnapshot } = useTerminalStore.getState();
  const current = () => useTerminalStore.getState().tilesById.desk;
  const tile = {
    channel_id: "desk",
    active_host_name: "Morning",
    active_stream_url: "stream-a",
    source_kind: "live",
    is_live: true,
    is_replay_test: false,
    overlay: {}, latency: {}, worker: {}, conflicts: [], congruence: {}, action: {},
  };
  applySnapshot({ visible_tiles: [tile] });
  applySnapshot({ visible_tiles: [structuredClone(tile)] });
  assert.equal(current(), tile, "unchanged snapshots should retain the tile reference");

  for (const [field, value] of Object.entries({
    active_stream_url: "stream-b",
    active_host_id: "evening",
    active_host_name: "Evening",
    active_platform: "twitch",
    live_title: "Evening stream",
    is_live: false,
    is_replay_test: true,
    source_kind: "replay",
    account_type: "sim",
    is_sim_or_replay: true,
  })) {
    const updated = { ...current(), [field]: value };
    applySnapshot({ visible_tiles: [updated] });
    assert.equal(current()[field], value, field);
  }
});
