"""
Cross-platform lightweight livestream discovery & exact schedule/clock alignment (Phase-1 Hardened).
Fixes from 500-bug audit:
- CME / US market holiday calendar (2025-2028) so schedules never falsely trigger on Christmas/Thanksgiving/July 4th
- Safe `ZoneInfo` parsing & real OS timezone fallback
- Case-insensitive collision-free `resolve_active_host` with safe `.get()` & clean `network_default` (no host ID pollution!)
- `probe_youtube_live`: checks HTTP status (429/404/Consent), filters out Premieres & UNPLAYABLE members-only streams,
  and filters `[REPLAY]` / `24/7` / `LOOP` titles
- `probe_kick_live`: fixes naive UTC timestamp bug (`.replace(tzinfo=timezone.utc)` instead of local-TZ corruption!)
- `probe_twitch_live`: queries `stream.type`, rejects Reruns, checks GraphQL `errors` array
- `scan_all_channels`: shared pooled `httpx.AsyncClient`, `return_exceptions=True`, and per-platform health stats
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import httpx

from backend.platform_hw import detect_ytdlp_bin

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT / "data" / "traders_catalog.json"

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# US / CME Equity Index Futures full-market closure dates (2025-2028)
CME_HOLIDAYS: set[date] = {
    # 2025
    date(2025, 1, 1), date(2025, 4, 18), date(2025, 12, 25),
    # 2026 (New Year's, MLK early, Good Friday, Memorial, Juneteenth, Independence Obs, Labor, Thanksgiving, Christmas)
    date(2026, 1, 1), date(2026, 4, 3), date(2026, 7, 3), date(2026, 11, 26), date(2026, 12, 25),
    # 2027
    date(2027, 1, 1), date(2027, 3, 26), date(2027, 7, 5), date(2027, 11, 25), date(2027, 12, 24),
    # 2028
    date(2028, 1, 1), date(2028, 4, 14), date(2028, 7, 4), date(2028, 11, 23), date(2028, 12, 25),
}

RE_NON_LIVE_TITLE = re.compile(r"\b(?:24/7|rerun|rebroadcast|loop\s+stream|replay\s+stream)\b|\[(?:REPLAY|VOD|24/7|LOOP)\]", re.IGNORECASE)
_X_HOSTS = {"x.com", "www.x.com", "mobile.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}
_X_PROBE_SEM: asyncio.Semaphore | None = None


def _get_x_probe_sem() -> asyncio.Semaphore:
    """Lazy semaphore bound to current event loop (max 2 concurrent yt-dlp X probes)."""
    global _X_PROBE_SEM
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.Semaphore(2)
    sem = getattr(loop, "_proppulse_x_probe_sem", None)
    if sem is None:
        sem = asyncio.Semaphore(2)
        setattr(loop, "_proppulse_x_probe_sem", sem)
    _X_PROBE_SEM = sem
    return sem


def is_x_url(url: str) -> bool:
    try:
        host = (urlparse((url or "").strip()).netloc or "").lower().split(":", 1)[0]
        return host in _X_HOSTS
    except Exception:
        return False


def classify_x_url(url: str) -> tuple[str, str | None]:
    """
    Classify an X.com / Twitter URL into `(kind, identifier)`:
    - `("broadcast", broadcast_id)` for `/i/broadcasts/<id>`
    - `("status", tweet_id)` for `/<user>/status/<id>` or `/i/status/<id>`
    - `("spaces", space_id)` for `/i/spaces/<id>` (audio-only, explicitly reported as unsupported)
    - `("profile", handle)` for bare profile URLs `/<handle>` (needs broadcast or live tweet URL)
    - `("unknown", None)` otherwise
    """
    parsed = urlparse((url or "").strip())
    host = (parsed.netloc or "").lower().split(":", 1)[0]
    if host not in _X_HOSTS:
        return ("unknown", None)
    parts = [p for p in (parsed.path or "").split("/") if p]
    if len(parts) >= 3 and parts[0].lower() == "i" and parts[1].lower() == "broadcasts":
        return ("broadcast", parts[2])
    if len(parts) >= 3 and parts[0].lower() == "i" and parts[1].lower() == "spaces":
        return ("spaces", parts[2])
    if len(parts) >= 3 and parts[1].lower() in ("status", "statuses") and parts[2].isdigit():
        return ("status", parts[2])
    if len(parts) >= 4 and parts[0].lower() == "i" and parts[1].lower() == "web" and parts[2].lower() == "status" and parts[3].isdigit():
        return ("status", parts[3])
    if len(parts) >= 1 and parts[0].lower() not in ("i", "home", "explore", "search", "settings", "notifications"):
        return ("profile", parts[0].lstrip("@"))
    return ("unknown", None)


async def probe_x_live(
    url: str,
    *,
    cookies_from_browser: str | None = None,
    timeout_s: float = 12.0,
) -> dict[str, Any]:
    """
    Probe X.com / Twitter video livestream URL (`x.com/i/broadcasts/...` or `x.com/<user>/status/...`)
    using bounded `yt-dlp --skip-download --dump-single-json` with optional `cookies_from_browser`.
    Explicitly rejects audio-only X Spaces and bare profile URLs without spawning a subprocess.
    """
    t0 = time.monotonic()
    kind, _ident = classify_x_url(url)
    if kind == "spaces":
        return {
            "platform": "x",
            "url": url,
            "is_live": False,
            "is_upcoming": False,
            "error": "x_spaces_audio_only_unsupported",
        }
    if kind == "profile":
        return {
            "platform": "x",
            "url": url,
            "is_live": False,
            "is_upcoming": False,
            "error": "x_profile_url_requires_broadcast_or_status",
        }
    if kind not in ("broadcast", "status"):
        return {
            "platform": "x",
            "url": url,
            "is_live": False,
            "is_upcoming": False,
            "error": "x_unsupported_url_format",
        }

    ytdlp = detect_ytdlp_bin()
    if not ytdlp:
        return {"platform": "x", "url": url, "is_live": False, "is_upcoming": False, "error": "yt_dlp_not_found"}

    cmd = [ytdlp, "--no-warnings", "--no-playlist", "--skip-download", "--dump-single-json", url]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])

    sem = _get_x_probe_sem()
    async with sem:
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            return {"platform": "x", "url": url, "is_live": False, "is_upcoming": False, "error": "x_probe_timeout"}
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {"platform": "x", "url": url, "is_live": False, "is_upcoming": False, "error": str(exc)[:120]}
        finally:
            if proc is not None and proc.returncode is None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except Exception:
                    pass

    stderr_txt = (stderr_b or b"").decode("utf-8", errors="replace").strip()
    stdout_txt = (stdout_b or b"").decode("utf-8", errors="replace").strip()
    if proc.returncode != 0 or not stdout_txt:
        err_lc = stderr_txt.lower()
        if any(tok in err_lc for tok in ("login", "sign in", "401", "403", "cookies", "nsfw", "age-restricted", "auth")):
            err_code = "x_login_required_use_cookies"
        elif any(tok in err_lc for tok in ("404", "not found", "no video could be found", "unavailable")):
            err_code = "x_stream_unavailable"
        else:
            err_code = f"x_probe_failed:{stderr_txt[-100:]}" if stderr_txt else f"x_probe_rc_{proc.returncode}"
        return {
            "platform": "x",
            "url": url,
            "is_live": False,
            "is_upcoming": False,
            "probe_ms": int((time.monotonic() - t0) * 1000),
            "error": err_code,
        }

    try:
        info = json.loads(stdout_txt.splitlines()[-1])
    except Exception:
        return {"platform": "x", "url": url, "is_live": False, "is_upcoming": False, "error": "x_probe_bad_json"}

    live_status = str(info.get("live_status") or "").lower()
    title = str(info.get("title") or info.get("fulltitle") or info.get("description") or "").strip()[:160]
    is_loop = bool(RE_NON_LIVE_TITLE.search(title))
    is_live = bool(info.get("is_live") or live_status == "is_live") and not is_loop
    is_upcoming = bool(live_status == "is_upcoming") and not is_live
    was_live = bool(live_status == "was_live")

    start_iso: str | None = None
    raw_ts = info.get("release_timestamp") or info.get("timestamp")
    if isinstance(raw_ts, (int, float)) and raw_ts > 0:
        try:
            start_iso = datetime.fromtimestamp(float(raw_ts), tz=timezone.utc).isoformat()
        except Exception:
            start_iso = None

    viewers = info.get("concurrent_view_count")
    if not isinstance(viewers, int):
        viewers = None

    playback = info.get("url")
    playback_url = str(playback) if isinstance(playback, str) and playback.startswith("http") else None

    return {
        "platform": "x",
        "url": url,
        "playback_url": playback_url,
        "is_live": is_live,
        "is_upcoming": is_upcoming,
        "title": title,
        "uploader": info.get("uploader") or info.get("channel") or None,
        "start_timestamp_utc": start_iso,
        "viewer_count": viewers,
        "probe_ms": int((time.monotonic() - t0) * 1000),
        "error": "loop_filtered" if is_loop else ("x_broadcast_ended" if (was_live and not is_live) else None),
    }


def load_catalog() -> dict[str, Any]:
    if not CATALOG_PATH.exists():
        return {"version": "2.5", "generated_utc": None, "traders": [], "channels": []}
    try:
        data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {"version": "2.5", "generated_utc": None, "traders": [], "channels": []}
        data.setdefault("traders", [])
        data.setdefault("channels", [])
        return data
    except Exception:
        return {"version": "2.5", "generated_utc": None, "traders": [], "channels": []}


def get_local_tz() -> ZoneInfo:
    env_tz = os.environ.get("TZ")
    if env_tz:
        try:
            return ZoneInfo(env_tz)
        except Exception:
            pass
    # macOS / Linux /etc/localtime symlink resolution
    try:
        link = Path("/etc/localtime").resolve()
        parts = link.parts
        if "zoneinfo" in parts:
            idx = parts.index("zoneinfo")
            cand = "/".join(parts[idx + 1 :])
            return ZoneInfo(cand)
    except Exception:
        pass
    return ZoneInfo("Asia/Hong_Kong")


def compute_schedule_alignment(
    channel: dict[str, Any],
    traders_by_id: dict[str, dict[str, Any]],
    now_utc: datetime | None = None,
    target_tz_name: str = "Asia/Hong_Kong",
) -> dict[str, Any]:
    """
    Accurately compute:
    - Which trader host is scheduled RIGHT NOW on this channel (DST-aware IANA tz, skipping CME holidays)
    - Next upcoming scheduled live timestamp (UTC ISO, local formatted time, countdown_s)
    """
    now_utc = now_utc or datetime.now(timezone.utc)
    try:
        target_tz = ZoneInfo(target_tz_name)
    except Exception:
        target_tz = timezone.utc

    active_scheduled_hosts: list[dict[str, Any]] = []
    next_candidates: list[tuple[datetime, dict[str, Any]]] = []

    host_ids = channel.get("host_trader_ids") or []
    for tid in host_ids:
        trader = traders_by_id.get(tid)
        if not trader:
            continue
        for blk in trader.get("schedules") or []:
            try:
                src_tz = ZoneInfo(blk["tz"])
            except Exception:
                continue
            now_src = now_utc.astimezone(src_tz)
            sh, sm = map(int, blk["start"].split(":"))
            eh, em = map(int, blk["end"].split(":"))
            days = set(blk["days"])

            for delta_days in range(-1, 10):
                cand_date = (now_src + timedelta(days=delta_days)).date()
                if cand_date.weekday() not in days:
                    continue
                if cand_date in CME_HOLIDAYS:
                    continue
                start_dt = datetime(cand_date.year, cand_date.month, cand_date.day, sh, sm, tzinfo=src_tz)
                end_dt = datetime(cand_date.year, cand_date.month, cand_date.day, eh, em, tzinfo=src_tz)
                if end_dt <= start_dt:
                    end_dt += timedelta(days=1)

                start_utc = start_dt.astimezone(timezone.utc)
                end_utc = end_dt.astimezone(timezone.utc)
                if start_utc <= now_utc <= end_utc:
                    active_scheduled_hosts.append({
                        "trader_id": tid,
                        "trader_name": trader["name"],
                        "show": blk.get("show", ""),
                        "start_utc": start_utc.isoformat(),
                        "end_utc": end_utc.isoformat(),
                        "start_local": start_utc.astimezone(target_tz).strftime("%H:%M"),
                        "end_local": end_utc.astimezone(target_tz).strftime("%H:%M"),
                    })
                elif start_utc > now_utc:
                    next_candidates.append((start_utc, {
                        "trader_id": tid,
                        "trader_name": trader["name"],
                        "show": blk.get("show", ""),
                        "start_utc": start_utc.isoformat(),
                        "start_local": start_utc.astimezone(target_tz).strftime("%m-%d %H:%M"),
                        "start_et": start_utc.astimezone(ZoneInfo("America/New_York")).strftime("%a %H:%M ET"),
                        "countdown_s": int((start_utc - now_utc).total_seconds()),
                    }))
                    break

    next_slot = min(next_candidates, key=lambda x: x[0])[1] if next_candidates else None
    return {
        "in_schedule_now": len(active_scheduled_hosts) > 0,
        "scheduled_hosts_now": active_scheduled_hosts,
        "next_scheduled": next_slot,
        "checked_utc": now_utc.isoformat(),
    }


def resolve_active_host(
    channel: dict[str, Any],
    live_title: str | None,
    schedule_info: dict[str, Any],
    traders_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Attribute a live shared-network broadcast to the exact on-air trader using:
    (1) case-insensitive longest-first title keyword match -> (2) show name match ->
    (3) current ET/CT/London schedule -> (4) network display name with trader_id=None (never pollutes host #0!).
    """
    host_ids = [tid for tid in (channel.get("host_trader_ids") or []) if tid in traders_by_id]
    if not host_ids:
        return {"trader_id": None, "trader_name": channel["display_name"], "attribution_source": "official_channel"}

    if len(host_ids) == 1:
        t = traders_by_id[host_ids[0]]
        return {"trader_id": t["id"], "trader_name": t["name"], "attribution_source": "solo_channel"}

    title_lc = (live_title or "").lower()
    if title_lc:
        # Match longest keywords first across all hosts so "coach jay" beats any shorter overlap
        kw_pairs: list[tuple[int, str, dict[str, Any]]] = []
        for tid in host_ids:
            t = traders_by_id[tid]
            for kw in t.get("title_match_keywords") or []:
                kw_lc = str(kw).strip().lower()
                if len(kw_lc) >= 2:
                    kw_pairs.append((len(kw_lc), kw_lc, t))
        kw_pairs.sort(key=lambda x: -x[0])
        for _, kw_lc, t in kw_pairs:
            if re.search(rf"(?<![a-z0-9]){re.escape(kw_lc)}(?![a-z0-9])", title_lc, re.IGNORECASE):
                return {"trader_id": t["id"], "trader_name": t["name"], "attribution_source": "title_match"}

        for tid in host_ids:
            t = traders_by_id[tid]
            for blk in t.get("schedules") or []:
                show = (blk.get("show") or "").lower()
                if len(show) >= 5 and show in title_lc:
                    return {"trader_id": t["id"], "trader_name": t["name"], "attribution_source": "show_match"}

    sched_now = schedule_info.get("scheduled_hosts_now") or []
    if len(sched_now) == 1:
        sh = sched_now[0]
        return {"trader_id": sh["trader_id"], "trader_name": sh["trader_name"], "attribution_source": "schedule_match"}
    if len(sched_now) > 1:
        # Multiple overlapping crew hosts scheduled simultaneously -> attribute to network desk, not arbitrarily host #0!
        return {"trader_id": None, "trader_name": channel["display_name"], "attribution_source": "network_crew"}

    # Unattributed broadcast on shared network: set trader_id=None so host #0's individual scorecard is NEVER polluted!
    return {"trader_id": None, "trader_name": channel["display_name"], "attribution_source": "network_default"}


async def probe_youtube_live(client: httpx.AsyncClient, live_url: str) -> dict[str, Any]:
    """Lightweight YouTube @handle/live check with HTTP status, Premiere, and Members-Only rejection."""
    t0 = time.monotonic()
    try:
        r = await client.get(
            live_url,
            headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
            cookies={"SOCS": "CAI", "CONSENT": "YES+cb"},
            follow_redirects=True,
            timeout=8.0,
        )
        if r.status_code == 404:
            return {"platform": "youtube", "url": live_url, "is_live": False, "is_upcoming": False, "error": "http_404_not_found"}
        if r.status_code == 429:
            return {"platform": "youtube", "url": live_url, "is_live": False, "is_upcoming": False, "error": "http_429_rate_limited"}
        if r.status_code != 200:
            return {"platform": "youtube", "url": live_url, "is_live": False, "is_upcoming": False, "error": f"http_{r.status_code}"}
        html = r.text
    except Exception as exc:
        return {"platform": "youtube", "url": live_url, "is_live": False, "is_upcoming": False, "error": str(exc)[:120]}

    if "consent.youtube.com" in str(r.url) or "Our systems have detected unusual traffic" in html:
        return {"platform": "youtube", "url": live_url, "is_live": False, "is_upcoming": False, "error": "youtube_consent_or_bot_wall"}

    pr_idx = html.find("var ytInitialPlayerResponse = ")
    if pr_idx == -1:
        pr_idx = html.find("ytInitialPlayerResponse = ")
    player: dict[str, Any] = {}
    if pr_idx != -1:
        brace = html.find("{", pr_idx)
        if brace != -1:
            try:
                decoder = json.JSONDecoder()
                player, _ = decoder.raw_decode(html, brace)
            except Exception:
                player = {}

    vd = player.get("videoDetails") or {}
    mf = (player.get("microformat") or {}).get("playerMicroformatRenderer") or {}
    lbd = mf.get("liveBroadcastDetails") or {}
    playability = player.get("playabilityStatus") or {}
    p_status = str(playability.get("status") or "").upper()

    # Reject Members-only / Unplayable / Login-required / Age-gated streams so workers don't loop 403!
    if p_status in ("UNPLAYABLE", "LOGIN_REQUIRED", "AGE_CHECK_REQUIRED", "ERROR"):
        reason = str(playability.get("reason") or p_status)[:100]
        return {"platform": "youtube", "url": live_url, "is_live": False, "is_upcoming": False, "error": f"unplayable:{reason}"}

    # Reject pre-recorded YouTube Premieres (isLiveContent=False or premiere badge) & 24/7 loop/replay titles
    title = vd.get("title") or ""
    is_premiere = (
        bool(vd.get("isLiveContent") is False and (lbd.get("isLiveNow") or vd.get("isLive")))
        or "premiere" in str(playability.get("reason") or "").lower()
    )
    is_loop_title = bool(RE_NON_LIVE_TITLE.search(title))

    is_live = bool(lbd.get("isLiveNow") or vd.get("isLive")) and not is_premiere and not is_loop_title
    is_upcoming = bool(vd.get("isUpcoming") or p_status == "LIVE_STREAM_OFFLINE") and not is_premiere
    video_id = vd.get("videoId")
    start_ts = lbd.get("startTimestamp")
    if not start_ts:
        sched = (
            (playability.get("liveStreamability") or {})
            .get("liveStreamabilityRenderer", {})
            .get("offlineSlate", {})
            .get("liveStreamOfflineSlateRenderer", {})
            .get("scheduledStartTime")
        )
        if sched and str(sched).isdigit():
            start_ts = datetime.fromtimestamp(int(sched), tz=timezone.utc).isoformat()

    viewers = None
    if is_live:
        vc = vd.get("viewCount")
        if vc and str(vc).isdigit():
            viewers = int(vc)

    watch_url = f"https://www.youtube.com/watch?v={video_id}" if video_id else live_url

    # Multi-live fallback: channels with BOTH an upcoming NY premiere AND an active Asia/London live stream
    # often redirect `@handle/live` to the upcoming premiere; inspect `@handle/streams` for an active LIVE badge!
    if (not is_live) and live_url.rstrip("/").endswith("/live"):
        streams_url = live_url.rstrip("/")[:-5] + "/streams"
        try:
            rs = await client.get(
                streams_url,
                headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"},
                cookies={"SOCS": "CAI", "CONSENT": "YES+cb"},
                follow_redirects=True,
                timeout=6.0,
            )
            if rs.status_code == 200:
                m_init = re.search(r"var ytInitialData = (\{.*?\});</script>", rs.text)
                if m_init:
                    init_data = json.loads(m_init.group(1))
                    found_vid: str | None = None

                    def _find_live_vid(obj: Any) -> None:
                        nonlocal found_vid
                        if found_vid is not None:
                            return
                        if isinstance(obj, dict):
                            vr = obj.get("videoRenderer")
                            if isinstance(vr, dict) and vr.get("videoId"):
                                v_id = str(vr["videoId"])
                                b_txt = json.dumps(vr.get("badges", [])) + json.dumps(vr.get("thumbnailOverlays", []))
                                if ("BADGE_STYLE_TYPE_LIVE_NOW" in b_txt or '"style":"LIVE"' in b_txt) and v_id != video_id:
                                    found_vid = v_id
                                    return
                            for val in obj.values():
                                _find_live_vid(val)
                        elif isinstance(obj, list):
                            for elem in obj:
                                _find_live_vid(elem)

                    _find_live_vid(init_data)
                    if found_vid:
                        alt = await probe_youtube_live(client, f"https://www.youtube.com/watch?v={found_vid}")
                        if alt.get("is_live"):
                            return alt
        except Exception:
            pass

    return {
        "platform": "youtube",
        "url": watch_url if (is_live or is_upcoming) else live_url,
        "video_id": video_id,
        "is_live": is_live,
        "is_upcoming": is_upcoming and not is_live,
        "title": title,
        "start_timestamp_utc": start_ts,
        "viewer_count": viewers,
        "probe_ms": int((time.monotonic() - t0) * 1000),
        "error": "premiere_filtered" if is_premiere else ("loop_filtered" if is_loop_title else None),
    }


async def probe_kick_live(client: httpx.AsyncClient, slug: str, url: str) -> dict[str, Any]:
    t0 = time.monotonic()
    clean_slug = slug.strip().lstrip("@").split("/")[-1].lower()
    if (not clean_slug or " " in clean_slug) and "kick.com/" in (url or "").lower():
        clean_slug = url.rstrip("/").split("/")[-1].split("?")[0].lower()
    api_url = f"https://kick.com/api/v2/channels/{clean_slug}"
    try:
        r = await client.get(api_url, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=6.0)
        if r.status_code != 200:
            err_lbl = "cloudflare_403" if r.status_code == 403 else f"http_{r.status_code}"
            return {"platform": "kick", "url": url, "is_live": False, "is_upcoming": False, "error": err_lbl}
        data = r.json()
        ls = data.get("livestream")
        if ls and ls.get("is_live"):
            start_raw = ls.get("created_at") or ls.get("start_time")
            start_iso = None
            if start_raw:
                try:
                    # CRITICAL FIX (M-305): Kick returns naive UTC ("YYYY-MM-DD HH:MM:SS") — NEVER treat as local OS tz!
                    dt = datetime.fromisoformat(str(start_raw).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    else:
                        dt = dt.astimezone(timezone.utc)
                    start_iso = dt.isoformat()
                except Exception:
                    start_iso = str(start_raw)
            title = ls.get("session_title") or ""
            if RE_NON_LIVE_TITLE.search(title):
                return {"platform": "kick", "url": url, "is_live": False, "is_upcoming": False, "error": "loop_filtered"}
            return {
                "platform": "kick",
                "url": url,
                "playback_url": data.get("playback_url"),
                "is_live": True,
                "is_upcoming": False,
                "title": title,
                "start_timestamp_utc": start_iso,
                "viewer_count": ls.get("viewer_count"),
                "probe_ms": int((time.monotonic() - t0) * 1000),
                "error": None,
            }
        return {"platform": "kick", "url": url, "is_live": False, "is_upcoming": False, "probe_ms": int((time.monotonic() - t0) * 1000), "error": None}
    except Exception as exc:
        return {"platform": "kick", "url": url, "is_live": False, "is_upcoming": False, "error": str(exc)[:100]}


async def probe_twitch_live(client: httpx.AsyncClient, login: str, url: str) -> dict[str, Any]:
    t0 = time.monotonic()
    clean_login = login.strip().lstrip("@").split("/")[-1].lower()
    if (not clean_login or " " in clean_login) and "twitch.tv/" in (url or "").lower():
        clean_login = url.rstrip("/").split("/")[-1].split("?")[0].lower()
    if not clean_login or " " in clean_login:
        return {"platform": "twitch", "url": url, "is_live": False, "is_upcoming": False, "error": "invalid_twitch_login"}
    gql_payload = {
        "query": "query($login:String!){user(login:$login){stream{id type title viewersCount createdAt}}}",
        "variables": {"login": clean_login},
    }
    try:
        r = await client.post(
            "https://gql.twitch.tv/gql",
            json=gql_payload,
            headers={"Client-ID": "kimne78kx3ncx6brgo4mv6wki5h1ko", "User-Agent": UA},
            timeout=6.0,
        )
        if r.status_code != 200:
            return {"platform": "twitch", "url": url, "is_live": False, "is_upcoming": False, "error": f"http_{r.status_code}"}
        body = r.json()
        if body.get("errors"):
            return {"platform": "twitch", "url": url, "is_live": False, "is_upcoming": False, "error": f"gql_error:{str(body['errors'][0])[:80]}"}
        stream = (((body.get("data") or {}).get("user") or {}).get("stream"))
        if stream:
            # Reject Twitch reruns / vodcasts (only stream.type == "live" is genuinely live!)
            stype = str(stream.get("type") or "live").lower()
            title = stream.get("title") or ""
            if stype != "live" or RE_NON_LIVE_TITLE.search(title):
                return {"platform": "twitch", "url": url, "is_live": False, "is_upcoming": False, "error": f"rerun_filtered:{stype}"}
            return {
                "platform": "twitch",
                "url": url,
                "is_live": True,
                "is_upcoming": False,
                "title": title,
                "start_timestamp_utc": stream.get("createdAt"),
                "viewer_count": stream.get("viewersCount"),
                "probe_ms": int((time.monotonic() - t0) * 1000),
                "error": None,
            }
        return {"platform": "twitch", "url": url, "is_live": False, "is_upcoming": False, "probe_ms": int((time.monotonic() - t0) * 1000), "error": None}
    except Exception as exc:
        return {"platform": "twitch", "url": url, "is_live": False, "is_upcoming": False, "error": str(exc)[:100]}


async def scan_channel(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    channel: dict[str, Any],
    traders_by_id: dict[str, dict[str, Any]],
    prefer_lowest_latency: bool = True,
    target_tz: str = "Asia/Hong_Kong",
    cookies_from_browser: str | None = None,
) -> dict[str, Any]:
    async with sem:
        now_utc = datetime.now(timezone.utc)
        schedule_info = compute_schedule_alignment(channel, traders_by_id, now_utc, target_tz)
        mirrors = channel.get("mirrors") or []
        probe_coros = []
        for m in mirrors:
            plat = m["platform"]
            if plat == "youtube":
                probe_coros.append(probe_youtube_live(client, m["url"]))
            elif plat == "kick":
                probe_coros.append(probe_kick_live(client, m["handle"], m["url"]))
            elif plat == "twitch":
                probe_coros.append(probe_twitch_live(client, m["handle"], m["url"]))
            elif plat == "x":
                probe_coros.append(probe_x_live(m["url"], cookies_from_browser=cookies_from_browser))
        raw_results = await asyncio.gather(*probe_coros, return_exceptions=True) if probe_coros else []
        results: list[dict[str, Any]] = []
        for r in raw_results:
            if isinstance(r, dict):
                results.append(r)
            else:
                results.append({"platform": "unknown", "is_live": False, "is_upcoming": False, "error": str(r)[:100]})

        live_hits = [r for r in results if r.get("is_live")]
        upcoming_hits = [r for r in results if r.get("is_upcoming")]
        all_probes_errored = bool(results) and all(
            r.get("error") is not None
            and not str(r.get("error")).endswith("_filtered")
            and str(r.get("error")) != "x_broadcast_ended"
            for r in results
        )

        selected: dict[str, Any] | None = None
        if live_hits:
            if prefer_lowest_latency:
                order = {"twitch": 1, "kick": 1, "x": 2, "youtube": 2}
                live_hits.sort(key=lambda x: order.get(x["platform"], 9))
            selected = live_hits[0]
        elif upcoming_hits:
            selected = upcoming_hits[0]

        is_live = bool(live_hits)
        is_upcoming = bool(not is_live and upcoming_hits)
        live_title = selected.get("title") if selected else None
        host_attr = resolve_active_host(channel, live_title, schedule_info, traders_by_id)

        uptime_s = None
        upcoming_countdown_s = None
        start_ts = selected.get("start_timestamp_utc") if selected else None
        if start_ts:
            try:
                dt = datetime.fromisoformat(start_ts.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
                diff = (now_utc - dt).total_seconds()
                if is_live and diff >= 0:
                    uptime_s = int(diff)
                elif is_upcoming and diff < 0:
                    upcoming_countdown_s = int(-diff)
            except Exception:
                pass

        return {
            "channel_id": channel["id"],
            "channel_name": channel["display_name"],
            "subscribers": channel["subscribers"],
            "size_tier": channel["size_tier"],
            "is_live": is_live,
            "is_upcoming": is_upcoming,
            "probe_attempted": bool(probe_coros),
            "probe_errored": all_probes_errored,
            "active_platform": selected["platform"] if selected else (mirrors[0]["platform"] if mirrors else None),
            "active_stream_url": selected["url"] if selected else (mirrors[0]["url"] if mirrors else None),
            "direct_playback_url": selected.get("playback_url") if selected else None,
            "live_title": live_title,
            "viewer_count": selected.get("viewer_count") if selected else None,
            "stream_start_utc": start_ts,
            "uptime_s": uptime_s,
            "upcoming_countdown_s": upcoming_countdown_s,
            "active_host": host_attr,
            "schedule": schedule_info,
            "mirror_probes": results,
            "scanned_utc": now_utc.isoformat(),
        }


_SHARED_CLIENT: httpx.AsyncClient | None = None


def _get_shared_client() -> httpx.AsyncClient:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is None or _SHARED_CLIENT.is_closed:
        _SHARED_CLIENT = httpx.AsyncClient(
            http2=False,
            limits=httpx.Limits(max_connections=24, max_keepalive_connections=12),
        )
    return _SHARED_CLIENT


async def close_discovery_client() -> None:
    global _SHARED_CLIENT
    if _SHARED_CLIENT is not None and not _SHARED_CLIENT.is_closed:
        await _SHARED_CLIENT.aclose()
        _SHARED_CLIENT = None


async def scan_all_channels(
    channels: list[dict[str, Any]],
    traders: list[dict[str, Any]],
    concurrency: int = 8,
    prefer_lowest_latency: bool = True,
    target_tz: str = "Asia/Hong_Kong",
    cookies_from_browser: str | None = None,
) -> list[dict[str, Any]]:
    traders_by_id = {t["id"]: t for t in traders}
    sem = asyncio.Semaphore(concurrency)
    client = _get_shared_client()
    tasks = [
        scan_channel(client, sem, ch, traders_by_id, prefer_lowest_latency, target_tz, cookies_from_browser=cookies_from_browser)
        for ch in channels
        if ch.get("enabled", True)
    ]
    raw = await asyncio.gather(*tasks, return_exceptions=True)
    return [r for r in raw if isinstance(r, dict)]
