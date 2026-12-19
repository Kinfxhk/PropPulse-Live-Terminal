import assert from "node:assert/strict";
import {
  canonicalizeWatchSymbol,
  fmtInstrumentPill,
  inferPlatformFromUrl,
  tAssetClass,
  tServerText,
} from "../src/i18n.ts";

// 1. Platform URL inference (including X / Twitter mobile & subdomains)
assert.equal(inferPlatformFromUrl("https://x.com/i/broadcasts/1RDGlXLive"), "x");
assert.equal(inferPlatformFromUrl("https://mobile.twitter.com/trader/status/12345"), "x");
assert.equal(inferPlatformFromUrl("https://www.youtube.com/@trader/live"), "youtube");
assert.equal(inferPlatformFromUrl("https://twitch.tv/trader"), "twitch");
assert.equal(inferPlatformFromUrl("https://kick.com/trader"), "kick");
assert.equal(inferPlatformFromUrl("not-a-url"), null);

// 2. Watchlist optimistic symbol canonicalization matching backend rules
assert.equal(canonicalizeWatchSymbol("00700.HK"), "0700.HK");
assert.equal(canonicalizeWatchSymbol("HKEX:700"), "0700.HK");
assert.equal(canonicalizeWatchSymbol("700.hk"), "0700.HK");
assert.equal(canonicalizeWatchSymbol("0001.hk"), "0001.HK");
assert.equal(canonicalizeWatchSymbol("TWSE:2330"), "2330.TW");
assert.equal(canonicalizeWatchSymbol("$nvda"), "NVDA");
assert.equal(canonicalizeWatchSymbol("NASDAQ:rklb"), "RKLB");
assert.equal(canonicalizeWatchSymbol("BTCUSDT.P"), "BTC");
assert.equal(canonicalizeWatchSymbol("HYPE-PERP"), "HYPE");
assert.equal(canonicalizeWatchSymbol("1000PEPEUSDT"), "PEPE");

// 3. HK pill localized rendering vs compact US/futures rendering
assert.equal(fmtInstrumentPill("zh", "0700.HK", "騰訊", "Tencent", "hk_stock"), "0700.HK 騰訊");
assert.equal(fmtInstrumentPill("en", "0700.HK", "騰訊", "Tencent", "hk_stock"), "0700.HK Tencent");
assert.equal(fmtInstrumentPill("zh", "NVDA", "輝達", "NVIDIA", "us_stock"), "NVDA");
assert.equal(fmtInstrumentPill("en", "NQ", "納指", "Nasdaq 100", "futures"), "NQ");

// 4. Asset class labels & EN translation of X.com / duplicate server errors
assert.equal(tAssetClass("zh", "hk_stock"), "港股");
assert.equal(tAssetClass("en", "hk_stock"), "HK Stocks");
assert.equal(tAssetClass("en", "intl_equity"), "Global");
assert.match(
  tServerText("en", "目前 X.com 僅支援視訊直播（x.com/i/broadcasts/... 或直播貼文 x.com/<user>/status/...），暫不支援純語音 X Spaces。"),
  /X Spaces are not supported/
);
assert.match(
  tServerText("en", "此直播連結已存在於頻道清單中，請勿重複新增。"),
  /already in your channel list/
);

console.log("FRONTEND_ALL_ASSET_HELPER_TESTS_OK (all 4 suites passed)");
