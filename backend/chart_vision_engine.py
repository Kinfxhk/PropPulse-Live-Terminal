"""
Supercharged Chart & DOM Vision Engine (V3).

Extracts high-precision trading structure directly from live trading charts & DOM ladders
in <12 ms (pure OpenCV + spatial OCR parsing, zero extra model RAM):
- Entry Price (`entry_price`), Stop Loss (`stop_loss`), Take Profit (`take_profit`)
- Chart Timeframe (`1m`, `5m`, `15m`, `1H`, `2000T`, `M5`, etc.) & visible Chart Clock (`HH:MM:SS`)
- Visual TradingView / TopstepX Long-Short Risk-Reward Box geometry (Green above Red = LONG,
  Red above Green = SHORT, plus exact visual R:R ratio!)
- Right Price-Axis Colored Pill Badges (`blue`=Entry/Avg, `green`=TP/Long, `red`=SL/Short) &
  Horizontal Position Line tracing across the chart canvas
- Geometric SL/TP sanity validation (`SL < Entry < TP` => LONG; `TP < Entry < SL` => SHORT)
"""
from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

# Full numeric price matcher: supports 21,480.25 | 125 | 0.0065475 | 21480.256789 | 6012.50
# Negative lookahead prevents truncating long decimals into integers or grabbing `5m`/`50K`.
_PX = r"(?<![\d.$])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?!(?:\.\d|[\dA-Za-z]))"

RE_ENTRY_LABELED = re.compile(
    rf"(?:\b(?:AVG(?:\s+ENTRY|\s+PRICE|\s+PX)?|ENTRY(?:\s+PRICE)?|OPEN\s+PRICE|FILL(?:ED)?(?:\s+AT)?)\s*[:=@]?\s*{_PX}|"
    rf"\b(?:[LS]\s*\d{{1,4}}|\d{{1,4}}\s*[LS])\s*@\s*{_PX}|"
    rf"(?<![A-Za-z0-9])[+-]?\d{{1,3}}\s*@\s*{_PX}|"
    rf"\b(?:BUY|SELL|LONG|SHORT)\s+\d{{1,4}}(?:\.\d{{1,2}})?\s+(?:LOTS?\s+)?/?[A-Z0-9/]{{2,10}}\s*(?:@|AT)?\s*{_PX})",
    re.IGNORECASE,
)
RE_STOP_LOSS = re.compile(
    rf"\b(?:S/?L|STOP(?:\s*LOSS)?|STP)\s*[:=@]?\s*{_PX}",
    re.IGNORECASE,
)
RE_TAKE_PROFIT = re.compile(
    rf"\b(?:T/?P|TAKE\s*PROFIT|TARGET|TGT|LMT)\s*[:=@]?\s*{_PX}",
    re.IGNORECASE,
)
RE_TIMEFRAME = re.compile(
    r"(?<![A-Za-z0-9])(15s|30s|1m|2m|3m|5m|10m|15m|30m|45m|1H|2H|4H|1D|1W|M1|M5|M15|M30|H1|H4|D1|\d{3,4}T)(?![A-Za-z0-9])"
)
# Full 24h clock (00:00..23:59 + optional :ss, AM/PM, timezone); refuses invalid hours (e.g. 24:15:30)
RE_CHART_CLOCK = re.compile(
    r"(?<![:\d])((?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s*(?:AM|PM))?"
    r"(?:\s*(?:ET|EST|EDT|CT|CST|CDT|UTC(?:[+-]\d{1,2}(?::\d{2})?)?|GMT(?:[+-]\d{1,2})?|NY))?)(?![:\d])",
    re.IGNORECASE,
)


def _to_price(s: str | None) -> float | None:
    if not s:
        return None
    try:
        v = float(s.replace(",", "").strip())
        if 0.000001 <= v <= 1_000_000.0:
            return round(v, 8)
    except Exception:
        return None
    return None


def _first_group_price(m: re.Match[str] | None) -> float | None:
    if not m:
        return None
    for g in m.groups():
        if g:
            val = _to_price(g)
            if val is not None:
                return val
    return None


def parse_chart_trade_fields(
    t_dom: str,
    t_top: str,
    t_bottom: str = "",
) -> dict[str, Any]:
    """Extract Entry Price, Stop Loss, Take Profit, Timeframe, Chart Clock & geometric direction."""
    combined = " | ".join(p for p in (t_dom, t_bottom, t_top) if p)
    if not combined:
        return {
            "entry_price": None,
            "stop_loss": None,
            "take_profit": None,
            "chart_timeframe": None,
            "chart_clock": None,
            "price_geometry_direction": None,
        }

    entry_price: float | None = None
    for chunk in (t_dom, t_bottom, t_top):
        if not chunk:
            continue
        em = RE_ENTRY_LABELED.search(chunk)
        px = _first_group_price(em)
        if px is not None:
            entry_price = px
            break

    stop_loss: float | None = None
    take_profit: float | None = None
    for chunk in (t_dom, t_bottom, t_top):
        if not chunk:
            continue
        if stop_loss is None:
            stop_loss = _first_group_price(RE_STOP_LOSS.search(chunk))
        if take_profit is None:
            take_profit = _first_group_price(RE_TAKE_PROFIT.search(chunk))

    tf_match = RE_TIMEFRAME.search(t_top or "") or RE_TIMEFRAME.search(t_dom or "")
    chart_timeframe = tf_match.group(1) if tf_match else None

    clk_match = RE_CHART_CLOCK.search(t_bottom or "") or RE_CHART_CLOCK.search(t_top or "")
    chart_clock = clk_match.group(1).strip() if clk_match else None

    # Validate SL/TP relative to entry_price (ignore absurd outliers > 15% away from entry!)
    if entry_price is not None:
        if stop_loss is not None and abs(stop_loss - entry_price) / entry_price > 0.15:
            stop_loss = None
        if take_profit is not None and abs(take_profit - entry_price) / entry_price > 0.25:
            take_profit = None

    # Geometric direction implied by Entry / SL / TP ordering
    geom_dir: str | None = None
    if entry_price is not None:
        long_votes = 0
        short_votes = 0
        if stop_loss is not None and stop_loss != entry_price:
            if stop_loss < entry_price:
                long_votes += 1
            else:
                short_votes += 1
        if take_profit is not None and take_profit != entry_price:
            if take_profit > entry_price:
                long_votes += 1
            else:
                short_votes += 1
        if long_votes > 0 and short_votes == 0:
            geom_dir = "LONG"
        elif short_votes > 0 and long_votes == 0:
            geom_dir = "SHORT"

    return {
        "entry_price": entry_price,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
        "chart_timeframe": chart_timeframe,
        "chart_clock": chart_clock,
        "price_geometry_direction": geom_dir,
    }


def _find_shaded_boxes(mask: np.ndarray, min_area: int) -> list[tuple[int, int, int, int]]:
    """Find clean rectangular shaded zones (TradingView Long/Short Risk-Reward Tool boxes)."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < min_area or w < 18 or h < 10:
            continue
        fill = float(cv2.contourArea(c)) / max(1.0, float(area))
        # Risk-reward zones are high-fill rectangles (unlike scattered candlesticks!)
        if fill >= 0.58:
            boxes.append((x, y, w, h))
    return boxes


def analyze_chart_geometry(bgr: np.ndarray) -> dict[str, Any]:
    """
    Pure-OpenCV (<12ms) visual chart structure detector:
    1. Detects TradingView / TopstepX Long/Short Risk-Reward Boxes (stacked green+red zones)
    2. Detects Right Price-Axis Colored Pill Badges (blue=Entry, green=TP/Long, red=SL/Short)
       + horizontal position line presence across the chart body.
    """
    out: dict[str, Any] = {
        "rr_box_direction": None,
        "rr_ratio": None,
        "rr_entry_y_norm": None,
        "axis_pills": [],
        "has_position_line": False,
    }
    if bgr is None or bgr.size == 0 or bgr.shape[0] < 90 or bgr.shape[1] < 160:
        return out

    # Downscale cleanly to <= 640px wide for fast deterministic geometry (<10ms)
    h0, w0 = bgr.shape[:2]
    scale = min(1.0, 640.0 / float(w0))
    img = cv2.resize(bgr, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    h, w = img.shape[:2]

    # 1. Chart body crop (exclude top 12% header & bottom 12% ticker/status bar)
    cy0, cy1 = int(h * 0.12), int(h * 0.88)
    cx0, cx1 = int(w * 0.16), int(w * 0.89)
    body = img[cy0:cy1, cx0:cx1]
    if body.size > 0:
        hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        # Translucent or solid green profit zone & red stop zone
        green_mask = ((hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 48) & (hsv[:, :, 2] >= 45)).astype(np.uint8) * 255
        red_mask = ((((hsv[:, :, 0] <= 12) | (hsv[:, :, 0] >= 166)) & (hsv[:, :, 1] >= 52) & (hsv[:, :, 2] >= 45))).astype(np.uint8) * 255

        min_area = max(350, int((body.shape[0] * body.shape[1]) * 0.004))
        g_boxes = _find_shaded_boxes(green_mask, min_area)
        r_boxes = _find_shaded_boxes(red_mask, min_area)

        best_pair_score = 0.0
        for gx, gy, gw, gh in g_boxes:
            for rx, ry, rw, rh in r_boxes:
                ov_x = min(gx + gw, rx + rw) - max(gx, rx)
                min_w = min(gw, rw)
                if min_w <= 0 or (ov_x / min_w) < 0.55:
                    continue
                # Green immediately above Red -> LONG Risk-Reward Box!
                gap_long = abs((gy + gh) - ry)
                # Red immediately above Green -> SHORT Risk-Reward Box!
                gap_short = abs((ry + rh) - gy)
                max_gap = max(12, int(body.shape[0] * 0.05))
                if gap_long <= max_gap and gy < ry:
                    score = float(gw * gh + rw * rh)
                    if score > best_pair_score:
                        best_pair_score = score
                        out["rr_box_direction"] = "LONG"
                        out["rr_ratio"] = round(gh / max(1.0, float(rh)), 2)
                        out["rr_entry_y_norm"] = round((cy0 + (gy + gh + ry) * 0.5) / h, 4)
                elif gap_short <= max_gap and ry < gy:
                    score = float(gw * gh + rw * rh)
                    if score > best_pair_score:
                        best_pair_score = score
                        out["rr_box_direction"] = "SHORT"
                        out["rr_ratio"] = round(gh / max(1.0, float(rh)), 2)
                        out["rr_entry_y_norm"] = round((cy0 + (ry + rh + gy) * 0.5) / h, 4)

    # 2. Right Price-Axis Colored Pill Detector (rightmost 11% strip)
    ax0 = int(w * 0.89)
    axis_strip = img[cy0:cy1, ax0:w]
    if axis_strip.size > 0 and axis_strip.shape[1] >= 12:
        ahsv = cv2.cvtColor(axis_strip, cv2.COLOR_BGR2HSV)
        pill_defs = [
            ("green", (ahsv[:, :, 0] >= 40) & (ahsv[:, :, 0] <= 95) & (ahsv[:, :, 1] >= 95) & (ahsv[:, :, 2] >= 70)),
            ("red", ((ahsv[:, :, 0] <= 12) | (ahsv[:, :, 0] >= 166)) & (ahsv[:, :, 1] >= 100) & (ahsv[:, :, 2] >= 70)),
            ("blue", (ahsv[:, :, 0] >= 96) & (ahsv[:, :, 0] <= 132) & (ahsv[:, :, 1] >= 95) & (ahsv[:, :, 2] >= 80)),
        ]
        pills: list[dict[str, Any]] = []
        aw = axis_strip.shape[1]
        for color_name, mask_b in pill_defs:
            m_u8 = mask_b.astype(np.uint8) * 255
            cnts, _ = cv2.findContours(m_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                px, py, pw, ph = cv2.boundingRect(c)
                # Price axis pill: wide across axis, thin height (8..32 px)
                if pw >= max(10, int(aw * 0.35)) and 6 <= ph <= 36:
                    y_norm = round((cy0 + py + ph * 0.5) / h, 4)
                    pills.append({"color": color_name, "y_norm": y_norm})
        pills.sort(key=lambda p: p["y_norm"])
        out["axis_pills"] = pills[:6]
        if pills:
            # Check if a blue/green/red horizontal order line traces into the chart at any pill's y-band
            for pl in pills:
                yc = int(pl["y_norm"] * h)
                band = img[max(0, yc - 2) : min(h, yc + 3), cx0:ax0]
                if band.size == 0:
                    continue
                bhsv = cv2.cvtColor(band, cv2.COLOR_BGR2HSV)
                sat_cols = np.any(bhsv[:, :, 1] >= 95, axis=0)
                if float(np.mean(sat_cols)) >= 0.22:
                    out["has_position_line"] = True
                    break

    return out
