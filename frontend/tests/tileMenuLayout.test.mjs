import assert from "node:assert/strict";
import {
  computeTileMenuLayout,
  estimateTileMenuHeight,
  intersectRects,
  isAnchorScrollEvent,
  isAnchorVisibleInClip,
  shouldShowHeaderSolo,
  TILE_SOLO_INLINE_MIN_WIDTH,
} from "../src/tileMenuLayout.ts";

// 1. Solo breakpoint single source of truth: for every width around 320px, exactly ONE of header/menu shows Solo
for (const w of [0, 200, 318, 319, 319.5, 319.99, 320, 320.01, 320.5, 321, 322, 480, 999]) {
  const inHeader = shouldShowHeaderSolo(w);
  const inMenu = !inHeader;
  assert.equal(inHeader !== inMenu, true, `Solo must be strictly exclusive at width=${w}`);
  assert.equal(inHeader, w >= TILE_SOLO_INLINE_MIN_WIDTH, `Unexpected header Solo state at width=${w}`);
}
assert.equal(shouldShowHeaderSolo(Number.NaN), false);

// 2. Capture-phase scroll filtering: unrelated sibling panel scrolls (SpeechFeedPanel / AI Chat) NEVER trigger anchor scroll
function makeNode(children = []) {
  const node = {
    children,
    contains(other) {
      if (other === node) return true;
      return node.children.some((c) => c === other || c.contains(other));
    },
  };
  return node;
}

const anchor = makeNode();
const article = makeNode([anchor]);
const mainGrid = makeNode([article]);
const speechList = makeNode();
const aiChatList = makeNode();
const popupChild = makeNode();
const popup = makeNode([popupChild]);
const win = {};
const doc = {};
const docEl = {};
const body = {};
const roots = { win, doc, docEl, body };

assert.equal(isAnchorScrollEvent(speechList, anchor, popup, roots), false, "SpeechFeedPanel scroll must be ignored");
assert.equal(isAnchorScrollEvent(aiChatList, anchor, popup, roots), false, "AI Chat scroll must be ignored");
assert.equal(isAnchorScrollEvent(popup, anchor, popup, roots), false, "Popup internal scroll must be ignored");
assert.equal(isAnchorScrollEvent(popupChild, anchor, popup, roots), false, "Popup child scroll must be ignored");
assert.equal(isAnchorScrollEvent(mainGrid, anchor, popup, roots), true, "Main grid scroll container affects anchor");
assert.equal(isAnchorScrollEvent(article, anchor, popup, roots), true, "Article scroll container affects anchor");
assert.equal(isAnchorScrollEvent(win, anchor, popup, roots), true, "Window scroll affects anchor");
assert.equal(isAnchorScrollEvent(doc, anchor, popup, roots), true, "Document scroll affects anchor");

// 3. Anchor visibility inside viewport & scroll-container clipping rect (e.g. tile header scrolled behind topbar or narrow tile clip)
const clipMain = { top: 75, bottom: 900, left: 0, right: 1064, width: 1064, height: 825 };
assert.equal(
  isAnchorVisibleInClip({ top: 90, bottom: 114, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  true,
  "Fully visible anchor inside <main>"
);
// 3a. Narrow live tile where <article overflow-hidden / contain:paint> partially clips `⋯` horizontally (0.5px..7px visible)
const clipNarrowTile = { top: 82, bottom: 320, left: 380, right: 522, width: 142, height: 238 };
for (const visibleW of [7, 4, 2, 1, 0.5]) {
  const left = clipNarrowTile.right - visibleW;
  assert.equal(
    isAnchorVisibleInClip(
      { top: 86, bottom: 110, left, right: left + 24, width: 24, height: 24 },
      clipNarrowTile
    ),
    true,
    `Partially clipped narrow-tile anchor (${visibleW}px visible) must stay open`
  );
}
// 3b. Partially scrolled anchor near top/bottom edge of <main> remains usable while still clickable
assert.equal(
  isAnchorVisibleInClip({ top: 55, bottom: 79, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  true,
  "Anchor partially scrolled near sticky topbar (4px visible) must stay open"
);
assert.equal(
  isAnchorVisibleInClip({ top: 896, bottom: 920, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  true,
  "Anchor partially clipped at bottom edge (4px visible) must stay open"
);
// 3c. Completely clipped / completely off-screen anchors MUST close
assert.equal(
  isAnchorVisibleInClip({ top: 86, bottom: 110, left: 522, right: 546, width: 24, height: 24 }, clipNarrowTile),
  false,
  "Anchor completely clipped past narrow tile right edge (0px visible) must report invisible"
);
assert.equal(
  isAnchorVisibleInClip({ top: 51, bottom: 75, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  false,
  "Anchor flush behind sticky header (0px visible) must report invisible"
);
assert.equal(
  isAnchorVisibleInClip({ top: 51.2, bottom: 75.2, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  false,
  "Sub-half-pixel rounding sliver (0.2px) behind sticky header must report invisible"
);
assert.equal(
  isAnchorVisibleInClip({ top: 40, bottom: 64, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  false,
  "Anchor scrolled behind sticky header must report invisible"
);
assert.equal(
  isAnchorVisibleInClip({ top: 900, bottom: 924, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  false,
  "Anchor flush below bottom of viewport (0px visible) must report invisible"
);
assert.equal(
  isAnchorVisibleInClip({ top: 905, bottom: 929, left: 300, right: 324, width: 24, height: 24 }, clipMain),
  false,
  "Anchor below bottom of viewport must report invisible"
);
assert.equal(
  isAnchorVisibleInClip({ top: 100, bottom: 100, left: 300, right: 300, width: 0, height: 0 }, clipMain),
  false,
  "Zero-sized detached/hidden anchor must report invisible"
);

// 4. Viewport clamping: normal downward, prefer flip upward, short viewport clamp (both sides tight), ultra-short scroll clamp
const menuH = estimateTileMenuHeight(7); // 234px
assert.equal(menuH, 234);

// 4a. Normal viewport -> opens downward right below anchor
const down = computeTileMenuLayout({
  anchorRect: { top: 100, bottom: 124, left: 600, right: 624, width: 24, height: 24 },
  viewportWidth: 1440,
  viewportHeight: 900,
  menuHeight: menuH,
});
assert.equal(down.placement, "bottom");
assert.equal(down.top, 128);
assert.equal(down.left, 624 - 192);
assert.ok(down.top + menuH <= 900 - 8);

// 4b. Anchor near bottom -> prefers flip upward cleanly
const flipped = computeTileMenuLayout({
  anchorRect: { top: 780, bottom: 804, left: 600, right: 624, width: 24, height: 24 },
  viewportWidth: 1440,
  viewportHeight: 900,
  menuHeight: menuH,
});
assert.equal(flipped.placement, "top");
assert.equal(flipped.top, 780 - 4 - menuH);
assert.ok(flipped.top >= 8 && flipped.top + menuH <= 780 - 4);

// 4c. Short viewport (320px) where neither below nor above fits 234px -> clamps strictly within [8, 312]
for (const anchorTop of [80, 120, 150, 200, 260]) {
  const layout = computeTileMenuLayout({
    anchorRect: { top: anchorTop, bottom: anchorTop + 24, left: 400, right: 424, width: 24, height: 24 },
    viewportWidth: 1024,
    viewportHeight: 320,
    menuHeight: menuH,
  });
  const effectiveH = Math.min(menuH, layout.maxHeight);
  assert.ok(layout.top >= 8, `top=${layout.top} must be >= 8 for anchorTop=${anchorTop}`);
  assert.ok(
    layout.top + effectiveH <= 320 - 8,
    `bottom=${layout.top + effectiveH} exceeded 312 for anchorTop=${anchorTop}`
  );
}

// 4d. Ultra-short viewport (200px < menuH 234px) -> clamps top=8 and caps maxHeight=184 so whole menu stays in viewport
const ultraShort = computeTileMenuLayout({
  anchorRect: { top: 90, bottom: 114, left: 400, right: 424, width: 24, height: 24 },
  viewportWidth: 1024,
  viewportHeight: 200,
  menuHeight: menuH,
});
assert.equal(ultraShort.placement, "clamped");
assert.equal(ultraShort.top, 8);
assert.equal(ultraShort.maxHeight, 184);
assert.equal(ultraShort.top + ultraShort.maxHeight, 192);

// 4e. Horizontal edge clamping on narrow viewport when anchor is near left edge
const narrowLeft = computeTileMenuLayout({
  anchorRect: { top: 100, bottom: 124, left: 60, right: 84, width: 24, height: 24 },
  viewportWidth: 360,
  viewportHeight: 640,
  menuHeight: menuH,
});
assert.equal(narrowLeft.left, 8);
assert.ok(narrowLeft.left + 192 <= 360 - 8);

// 4f. Partially clipped anchor aligns menu right edge flush with tile clip edge & stays clamped in viewport
const clippedAnchor = { top: 86, bottom: 110, left: 518, right: 542, width: 24, height: 24 };
const visibleClippedAnchor = intersectRects(clippedAnchor, clipNarrowTile);
assert.equal(visibleClippedAnchor.width, 4);
const clippedLayout = computeTileMenuLayout({
  anchorRect: visibleClippedAnchor,
  viewportWidth: 1024,
  viewportHeight: 768,
  menuHeight: menuH,
});
assert.equal(clippedLayout.placement, "bottom");
assert.equal(clippedLayout.top, 114);
assert.equal(clippedLayout.left, clipNarrowTile.right - 192);
assert.ok(clippedLayout.left >= 8 && clippedLayout.left + 192 <= 1024 - 8);

console.log("FRONTEND_TILE_MENU_LAYOUT_TESTS_OK (all 4 suites passed)");
