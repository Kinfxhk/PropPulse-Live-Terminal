export const TILE_SOLO_INLINE_MIN_WIDTH = 320;
export const TILE_MENU_MARGIN = 8;
export const TILE_MENU_GAP = 4;
export const TILE_MENU_DEFAULT_WIDTH = 192;
export const TILE_MENU_MIN_VISIBLE_PX = 0.5;

export interface RectLike {
  top: number;
  bottom: number;
  left: number;
  right: number;
  width: number;
  height: number;
}

export interface TileMenuLayout {
  top: number;
  left: number;
  maxHeight: number;
  maxWidth: number;
  placement: "bottom" | "top" | "clamped";
}

export interface ComputeTileMenuLayoutInput {
  anchorRect: RectLike;
  viewportWidth: number;
  viewportHeight: number;
  menuHeight: number;
  menuWidth?: number;
  margin?: number;
  gap?: number;
}

const CLIP_OVERFLOW_VALUES = new Set(["auto", "scroll", "hidden", "clip"]);

/**
 * Single source of truth for the 320px tile Solo breakpoint.
 * Header Solo renders when true; overflow-menu Solo renders when false.
 */
export function shouldShowHeaderSolo(tileInlineWidth: number): boolean {
  return Number.isFinite(tileInlineWidth) && tileInlineWidth >= TILE_SOLO_INLINE_MIN_WIDTH;
}

export function estimateTileMenuHeight(itemCount: number): number {
  const n = Math.max(0, itemCount);
  // .pp-btn height (28px) + gap-1 (4px) + p-1.5 (12px) + 1px top/bottom border (2px)
  return n * 28 + Math.max(0, n - 1) * 4 + 14;
}

export function intersectRects(a: RectLike, b: RectLike): RectLike {
  const top = Math.max(a.top, b.top);
  const bottom = Math.min(a.bottom, b.bottom);
  const left = Math.max(a.left, b.left);
  const right = Math.min(a.right, b.right);
  return {
    top,
    bottom,
    left,
    right,
    width: Math.max(0, right - left),
    height: Math.max(0, bottom - top),
  };
}

/**
 * Returns true while `anchorRect` still has a visible intersection inside `clipRect`.
 * Partially clipped triggers (e.g. a narrow live tile's `⋯` button clipped by `<article overflow-hidden>`
 * or partially scrolled near `<main>`'s edge) remain open; only completely clipped/off-screen anchors
 * (visible width or height < TILE_MENU_MIN_VISIBLE_PX) return false.
 */
export function isAnchorVisibleInClip(anchorRect: RectLike, clipRect: RectLike): boolean {
  if (anchorRect.width <= 0 || anchorRect.height <= 0) return false;
  if (clipRect.width <= 0 || clipRect.height <= 0) return false;
  const visible = intersectRects(anchorRect, clipRect);
  const minVisibleW = Math.min(TILE_MENU_MIN_VISIBLE_PX, anchorRect.width);
  const minVisibleH = Math.min(TILE_MENU_MIN_VISIBLE_PX, anchorRect.height);
  return visible.width >= minVisibleW && visible.height >= minVisibleH;
}

export function computeTileMenuLayout({
  anchorRect,
  viewportWidth,
  viewportHeight,
  menuHeight,
  menuWidth = TILE_MENU_DEFAULT_WIDTH,
  margin = TILE_MENU_MARGIN,
  gap = TILE_MENU_GAP,
}: ComputeTileMenuLayoutInput): TileMenuLayout {
  const vw = Math.max(0, viewportWidth);
  const vh = Math.max(0, viewportHeight);
  const safeMarginY = Math.min(margin, vh / 2);
  const safeMarginX = Math.min(margin, vw / 2);

  const maxHeight = Math.max(0, Math.floor(vh - safeMarginY * 2));
  const maxWidth = Math.max(0, Math.floor(vw - safeMarginX * 2));
  const effectiveHeight = Math.min(Math.max(0, menuHeight), maxHeight);
  const effectiveWidth = Math.min(Math.max(0, menuWidth), maxWidth);

  const minTop = Math.ceil(safeMarginY);
  const rawMaxTop = Math.floor(vh - safeMarginY - effectiveHeight);
  const maxTop = Math.max(minTop, rawMaxTop);

  const downTop = anchorRect.bottom + gap;
  const upTop = anchorRect.top - gap - effectiveHeight;

  const fitsBelow = downTop >= minTop && downTop <= maxTop;
  const fitsAbove = upTop >= minTop && upTop <= maxTop;

  let rawTop: number;
  let placement: TileMenuLayout["placement"];

  if (fitsBelow) {
    rawTop = downTop;
    placement = "bottom";
  } else if (fitsAbove) {
    rawTop = upTop;
    placement = "top";
  } else {
    const spaceBelow = vh - safeMarginY - (anchorRect.bottom + gap);
    const spaceAbove = anchorRect.top - gap - safeMarginY;
    rawTop = spaceAbove > spaceBelow ? upTop : downTop;
    placement = "clamped";
  }

  const top = Math.max(minTop, Math.min(Math.round(rawTop), maxTop));

  const minLeft = Math.ceil(safeMarginX);
  const rawMaxLeft = Math.floor(vw - safeMarginX - effectiveWidth);
  const maxLeft = Math.max(minLeft, rawMaxLeft);
  const idealLeft = anchorRect.right - effectiveWidth;
  const left = Math.max(minLeft, Math.min(Math.round(idealLeft), maxLeft));

  return {
    top,
    left,
    maxHeight,
    maxWidth,
    placement,
  };
}

export interface ContainsNodeLike {
  contains(other: any): boolean;
}

/**
 * Returns true ONLY when a capture-phase scroll event could move `anchor`.
 * Scrolls inside the menu itself or inside unrelated sibling panels (SpeechFeedPanel, AI Chat, etc.) return false.
 */
export function isAnchorScrollEvent(
  eventTarget: EventTarget | ContainsNodeLike | null,
  anchor: ContainsNodeLike | null,
  popup: ContainsNodeLike | null,
  rootTargets?: { win?: unknown; doc?: unknown; docEl?: unknown; body?: unknown }
): boolean {
  if (!eventTarget || !anchor) return false;
  if (popup && typeof popup.contains === "function" && popup.contains(eventTarget)) {
    return false;
  }
  const win = rootTargets?.win ?? (typeof window !== "undefined" ? window : undefined);
  const doc = rootTargets?.doc ?? (typeof document !== "undefined" ? document : undefined);
  const docEl = rootTargets?.docEl ?? (typeof document !== "undefined" ? document.documentElement : undefined);
  const body = rootTargets?.body ?? (typeof document !== "undefined" ? document.body : undefined);
  if (eventTarget === win || eventTarget === doc || eventTarget === docEl || eventTarget === body) {
    return true;
  }
  const candidate = eventTarget as Partial<ContainsNodeLike>;
  return typeof candidate.contains === "function" && candidate.contains(anchor);
}

/**
 * Measure an element's content-box inline width (matches CSS @container inline-size).
 */
export function getElementContentWidth(el: HTMLElement): number {
  const rect = el.getBoundingClientRect();
  if (rect.width <= 0) return 0;
  const cs = window.getComputedStyle(el);
  const chrome =
    (parseFloat(cs.borderLeftWidth) || 0) +
    (parseFloat(cs.borderRightWidth) || 0) +
    (parseFloat(cs.paddingLeft) || 0) +
    (parseFloat(cs.paddingRight) || 0);
  return Math.max(0, rect.width - chrome);
}

/**
 * Compute the effective visible clipping rectangle for `anchor` by intersecting
 * the viewport with all clipping/scrolling ancestor containers.
 */
export function getAnchorClipRect(
  anchor: HTMLElement,
  viewportWidth: number,
  viewportHeight: number
): RectLike {
  let clip: RectLike = {
    top: 0,
    left: 0,
    right: viewportWidth,
    bottom: viewportHeight,
    width: Math.max(0, viewportWidth),
    height: Math.max(0, viewportHeight),
  };
  let cur: HTMLElement | null = anchor.parentElement;
  while (cur && cur !== document.body && cur !== document.documentElement) {
    const cs = window.getComputedStyle(cur);
    const clipsPaint = typeof cs.contain === "string" && cs.contain.includes("paint");
    const clipsX = clipsPaint || CLIP_OVERFLOW_VALUES.has(cs.overflowX);
    const clipsY = clipsPaint || CLIP_OVERFLOW_VALUES.has(cs.overflowY);
    if (clipsX || clipsY) {
      const r = cur.getBoundingClientRect();
      const top = clipsY ? Math.max(clip.top, r.top) : clip.top;
      const bottom = clipsY ? Math.min(clip.bottom, r.bottom) : clip.bottom;
      const left = clipsX ? Math.max(clip.left, r.left) : clip.left;
      const right = clipsX ? Math.min(clip.right, r.right) : clip.right;
      clip = {
        top,
        bottom,
        left,
        right,
        width: Math.max(0, right - left),
        height: Math.max(0, bottom - top),
      };
    }
    cur = cur.parentElement;
  }
  return clip;
}
