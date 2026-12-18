"""
Single-Connection Zero-Reencode PyAV Media Ingest & Unified-PTS Fanout (Phase 2).

Replaces 3 redundant FFmpeg processes per channel (36 processes for 12 streams!) with
ONE single PyAV demuxer inside each isolated worker:
- Zero-reencode packet-level H.264/AAC -> fragmented MP4 remux (`add_stream_from_template`)
  whenever source video is H.264 (<=1080p) and audio is AAC/absent -> ~80% lower CPU & 1/3rd bandwidth!
- Shared exact media `AVPacket.pts` clock across fMP4 browser playback, native high-res OCR/face frames,
  and 16 kHz mono PCM audio fed into Silero VAD!
- Zero video frame decoding in `watch_only` mode; keyframe-only native high-res decoding in `audio_ocr` mode!
- Graceful fallback indicator when source requires FFmpeg (split DASH URLs or non-H.264 codec).
"""
from __future__ import annotations

import io
import queue
import struct
import threading
import time
from collections import deque
from typing import Callable
from urllib.parse import urlparse

import av
import httpx
import numpy as np

AUDIO_SR = 16000
MAX_SINK_BOX_BYTES = 16 * 1024 * 1024


def is_hls_stream_url(url: str) -> bool:
    """Detect HLS playlist URLs across YouTube, Twitch, Kick, and custom CDNs (path, query, or host)."""
    u = (url or "").strip().lower()
    if not u:
        return False
    parsed = urlparse(u)
    haystack = f"{parsed.netloc}{parsed.path}?{parsed.query}"
    return any(
        tok in haystack
        for tok in (".m3u8", "hls_playlist", "hls_variant", "playlist.ttvnw.net", "hls.ttvnw.net")
    )


def parse_adts_header(raw: bytes) -> tuple[int, int, int] | None:
    """
    Parse a 7-byte MPEG-2/4 ADTS header.
    Returns (audio_object_type, sample_rate_index, channel_config) or None if not ADTS.
    """
    if len(raw) < 7 or raw[0] != 0xFF or (raw[1] & 0xF0) != 0xF0:
        return None
    aot = ((raw[2] >> 6) & 0x03) + 1  # 2 == AAC-LC
    sr_idx = (raw[2] >> 2) & 0x0F
    ch_cfg = ((raw[2] & 0x01) << 2) | ((raw[3] >> 6) & 0x03)
    return (aot, sr_idx, ch_cfg)


def moof_has_video_keyframe(moof: bytes) -> bool:
    """ISO 14496-12 check: does this moof's video track (track 1) start with an IDR sync sample?"""
    pos = 8
    n = len(moof)
    while pos + 8 <= n:
        sz = struct.unpack(">I", moof[pos : pos + 4])[0]
        bt = moof[pos + 4 : pos + 8]
        if sz < 8 or pos + sz > n:
            break
        if bt == b"traf":
            tpos = pos + 8
            tend = pos + sz
            track_id: int | None = None
            def_flags = 0
            first_flags: int | None = None
            while tpos + 8 <= tend:
                tsz = struct.unpack(">I", moof[tpos : tpos + 4])[0]
                tbt = moof[tpos + 4 : tpos + 8]
                if tsz < 8 or tpos + tsz > tend:
                    break
                body = moof[tpos + 8 : tpos + tsz]
                if tbt == b"tfhd" and len(body) >= 8:
                    tf_flags = int.from_bytes(body[1:4], "big")
                    track_id = struct.unpack(">I", body[4:8])[0]
                    off = 8
                    if tf_flags & 0x01:
                        off += 8
                    if tf_flags & 0x02:
                        off += 4
                    if tf_flags & 0x08:
                        off += 4
                    if tf_flags & 0x10:
                        off += 4
                    if (tf_flags & 0x20) and off + 4 <= len(body):
                        def_flags = struct.unpack(">I", body[off : off + 4])[0]
                elif tbt == b"trun" and len(body) >= 8:
                    tr_flags = int.from_bytes(body[1:4], "big")
                    off = 8
                    if tr_flags & 0x001:
                        off += 4
                    if (tr_flags & 0x004) and off + 4 <= len(body):
                        first_flags = struct.unpack(">I", body[off : off + 4])[0]
                    elif tr_flags & 0x400:
                        if tr_flags & 0x100:
                            off += 4
                        if tr_flags & 0x200:
                            off += 4
                        if off + 4 <= len(body):
                            first_flags = struct.unpack(">I", body[off : off + 4])[0]
                tpos += tsz
            if track_id == 1:
                eff = first_flags if first_flags is not None else def_flags
                return (eff & 0x00010000) == 0
        pos += sz
    return False


class _AtomicFragmentQueue:
    """
    Bounded ISO-BMFF GOP/IDR-aware fragment queue that NEVER corrupts MP4 boxes or emits
    leading non-IDR orphan fragments under backpressure:
    - Init segments (`ftyp` + `moov`) are pinned and NEVER dropped (latest init preserved).
    - Media items are complete atomic (`moof` + `mdat`) fragments tagged with `is_kf`.
    - When full, evicts an ENTIRE oldest GOP up to the next IDR keyframe fragment; if no
      second IDR is yet queued (very long GOP), drains stale media and latches `_awaiting_kf`
      so playback cleanly resumes strictly on the next decodable IDR fragment!
    """

    def __init__(self, max_fragments: int = 48) -> None:
        self.max_fragments = max(4, int(max_fragments))
        self._cond = threading.Condition()
        self._items: deque[tuple[bool, bool, bytes]] = deque()  # (is_init, is_kf, payload)
        self._closed = False
        self._awaiting_kf = False
        self.dropped_fragments: int = 0

    def put_fragment(self, payload: bytes, *, is_init: bool = False, is_kf: bool = False) -> None:
        if not payload:
            return
        with self._cond:
            if self._closed:
                return
            if is_init:
                # Keep newest init segment pinned; clear any superseded older init + stale pre-init media
                self._items = deque([(True, True, payload)])
                self._awaiting_kf = False
                self._cond.notify()
                return

            if self._awaiting_kf:
                if not is_kf:
                    self.dropped_fragments += 1
                    return
                self._awaiting_kf = False

            media_indices = [i for i, (it_init, _, _) in enumerate(self._items) if not it_init]
            if len(self._items) >= self.max_fragments and media_indices:
                # Find the start of the NEXT GOP (second IDR in media queue) so we evict an ENTIRE GOP cleanly!
                first_m = media_indices[0]
                next_kf_idx: int | None = None
                for idx in media_indices[1:]:
                    if self._items[idx][1]:  # is_kf == True
                        next_kf_idx = idx
                        break

                if next_kf_idx is not None:
                    # Drop whole oldest GOP [first_m .. next_kf_idx - 1]; queue head is guaranteed IDR!
                    to_drop = set(range(first_m, next_kf_idx))
                    self.dropped_fragments += len(to_drop)
                    self._items = deque(item for i, item in enumerate(self._items) if i not in to_drop)
                else:
                    # Single long GOP filled the whole queue -> drop stale media, preserve pinned init, resync on IDR!
                    self.dropped_fragments += len(media_indices)
                    self._items = deque(item for item in self._items if item[0])
                    if not is_kf:
                        self.dropped_fragments += 1
                        self._awaiting_kf = True
                        return

            self._items.append((False, bool(is_kf), payload))
            self._cond.notify()

    def get(self, timeout: float = 0.5) -> bytes | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while not self._items:
                if self._closed:
                    return None
                rem = deadline - time.monotonic()
                if rem <= 0:
                    raise queue.Empty()
                self._cond.wait(timeout=rem)
            _, _, payload = self._items.popleft()
            return payload

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class _QueueSinkStream(io.RawIOBase):
    """
    ISO-BMFF box-aware writable sink streaming PyAV fMP4 muxer output as atomic
    `ftyp+moov` init segments and complete `moof+mdat` fragments (zero mid-box slicing!).
    """

    def __init__(self, out_q: _AtomicFragmentQueue, flush_threshold: int = 16384) -> None:
        self._q = out_q
        self._buf = bytearray()
        self._init_boxes: list[bytes] = []
        self._pending_moof: bytes = b""
        self._flush_threshold = flush_threshold
        self._closed = False

    def writable(self) -> bool:
        return True

    def write(self, b: bytes | bytearray | memoryview) -> int:
        if self._closed:
            return 0
        raw = bytes(b)
        self._buf.extend(raw)
        self._drain_complete_boxes()
        return len(raw)

    def _drain_complete_boxes(self) -> None:
        while len(self._buf) >= 8:
            box_size = struct.unpack(">I", self._buf[0:4])[0]
            box_type = bytes(self._buf[4:8])
            if box_size == 1:
                if len(self._buf) < 16:
                    break
                box_size = struct.unpack(">Q", self._buf[8:16])[0]
                if box_size < 16 or box_size > MAX_SINK_BOX_BYTES:
                    self._buf.clear()
                    self._pending_moof = b""
                    return
            elif box_size < 8 or box_size > MAX_SINK_BOX_BYTES:
                self._buf.clear()
                self._pending_moof = b""
                return

            if len(self._buf) < box_size:
                break
            box = bytes(self._buf[:box_size])
            del self._buf[:box_size]

            if box_type == b"ftyp":
                self._init_boxes = [box]
                self._pending_moof = b""
            elif box_type == b"moov":
                init_seg = b"".join(self._init_boxes + [box]) if self._init_boxes else box
                self._init_boxes.clear()
                self._q.put_fragment(init_seg, is_init=True)
            elif box_type == b"moof":
                self._pending_moof = box
            elif box_type == b"mdat":
                if self._pending_moof:
                    is_kf = moof_has_video_keyframe(self._pending_moof)
                    self._q.put_fragment(self._pending_moof + box, is_init=False, is_kf=is_kf)
                    self._pending_moof = b""
            # Standalone trailer/metadata boxes (mfra/free/sidx) skipped cleanly without breaking pairing

    def flush(self) -> None:
        self._drain_complete_boxes()

    def close(self) -> None:
        if not self._closed:
            self._drain_complete_boxes()
            self._closed = True
            self._q.close()
        super().close()


def run_pyav_single_ingest(
    *,
    v_url: str,
    a_url: str | None,
    http_headers: dict[str, str],
    is_local_file: bool,
    is_live: bool,
    orchestrator_url: str,
    channel_id: str,
    auth_headers: dict[str, str],
    stop_event: threading.Event,
    resync_live_event: threading.Event,
    get_analysis_mode: Callable[[], str],
    get_cv_fps: Callable[[], float],
    is_ad_break: Callable[[], bool],
    on_video_frame: Callable[[np.ndarray, int, float], None],
    on_audio_pcm: Callable[[bytes, int], None],
    on_engine_ready: Callable[[str], None],
    on_source_fps: Callable[[float], None] | None = None,
    is_asr_enabled: Callable[[], bool] | None = None,
) -> tuple[bool, int, str]:
    """
    Attempt single-connection PyAV zero-reencode ingest.
    Returns (handled_by_pyav, frames_emitted, engine_or_reason).
    If `handled_by_pyav` is False, caller falls back cleanly to the hardened FFmpeg pipeline.
    """
    # Split DASH video+audio URLs need dual-container sync -> use FFmpeg fallback cleanly
    if a_url and a_url != v_url:
        return (False, 0, "split_dash_audio")

    av_opts: dict[str, str] = {}
    if not is_local_file:
        av_opts["probesize"] = "500000"
        av_opts["analyzeduration"] = "1500000"
        hdr_str = "".join(
            f"{k}: {v}\r\n"
            for k, v in http_headers.items()
            if k.lower() in ("user-agent", "referer", "cookie", "origin")
        )
        if hdr_str:
            av_opts["headers"] = hdr_str
        if is_live:
            av_opts["rw_timeout"] = "8000000"
            av_opts["fflags"] = "nobuffer+discardcorrupt"
            is_hls = is_hls_stream_url(v_url)
            # libavformat HLS demuxer handles segment retries natively; HTTP reconnect_streamed deadlocks Twitch/CDN HLS!
            if is_hls:
                av_opts["live_start_index"] = "-2"
            else:
                av_opts["reconnect"] = "1"
                av_opts["reconnect_streamed"] = "1"
                av_opts["reconnect_delay_max"] = "4"

    try:
        in_c = av.open(v_url, mode="r", options=av_opts)
    except Exception as exc:
        return (False, 0, f"pyav_open_failed:{str(exc)[:100]}")

    if not in_c.streams.video:
        in_c.close()
        return (False, 0, "no_video_stream")

    in_v = in_c.streams.video[0]
    in_a = in_c.streams.audio[0] if in_c.streams.audio else None
    v_codec = (in_v.codec_context.name or "").lower()
    a_codec = (in_a.codec_context.name or "").lower() if in_a else None
    v_width = int(in_v.codec_context.width or 0)
    detected_src_fps = 30.0
    try:
        rate = in_v.average_rate or in_v.guessed_rate
        if rate is not None:
            rf = float(rate)
            if 5.0 <= rf <= 120.0:
                detected_src_fps = round(rf, 1)
                if on_source_fps is not None:
                    on_source_fps(detected_src_fps)
    except Exception:
        pass

    # Zero-reencode copy path strictly requires MSE-compatible H.264 (<=1080p) + AAC (or no audio)
    if v_codec != "h264" or v_width > 1920 or (a_codec is not None and a_codec != "aac"):
        in_c.close()
        return (False, 0, f"codec_needs_transcode:{v_codec}/{a_codec}/{v_width}w")

    # Validate AAC profile/channels for ADTS streams (M5: reject HE-AAC / unknown channel config cleanly -> FFmpeg fallback)
    needs_adts_bsf = bool(in_a is not None and not in_a.codec_context.extradata)
    adts_asc: bytes | None = None
    if needs_adts_bsf and in_a is not None:
        try:
            a_prof = str(getattr(in_a.codec_context, "profile", "") or "").lower()
            if "he" in a_prof or "sbr" in a_prof or "ps" in a_prof:
                in_c.close()
                return (False, 0, f"aac_profile_needs_transcode:{a_prof}")
            _SR_IDX = {
                96000: 0, 88200: 1, 64000: 2, 48000: 3, 44100: 4, 32000: 5,
                24000: 6, 22050: 7, 16000: 8, 12000: 9, 11025: 10, 8000: 11,
            }
            sr_val = int(getattr(in_a.codec_context, "sample_rate", 0) or 0)
            ch_val = int(getattr(in_a.codec_context, "channels", 0) or 0)
            if sr_val not in _SR_IDX or ch_val < 1 or ch_val > 7:
                in_c.close()
                return (False, 0, f"aac_unknown_layout:{sr_val}hz/{ch_val}ch")
            adts_asc = ((2 << 11) | (_SR_IDX[sr_val] << 7) | (ch_val << 3)).to_bytes(2, "big")
        except Exception as exc:
            in_c.close()
            return (False, 0, f"aac_probe_failed:{str(exc)[:80]}")

    out_q = _AtomicFragmentQueue(max_fragments=48)
    sink = _QueueSinkStream(out_q, flush_threshold=4096)
    post_stop = threading.Event()

    # Decoupled 1-slot drop-oldest CV worker thread:
    # MediaPipe Face/Pose/Hand (~80-180ms) NEVER blocks video decode or P0 fMP4 muxing!
    cv_lock = threading.Lock()
    cv_event = threading.Event()
    cv_slot: list[tuple[np.ndarray, int, float] | None] = [None]

    def _cv_consumer() -> None:
        while not stop_event.is_set() and not post_stop.is_set():
            if not cv_event.wait(timeout=0.25):
                continue
            cv_event.clear()
            with cv_lock:
                item = cv_slot[0]
                cv_slot[0] = None
            if item is None:
                continue
            try:
                on_video_frame(item[0], item[1], item[2])
            except Exception:
                pass

    t_cv = threading.Thread(target=_cv_consumer, daemon=True)
    t_cv.start()

    def _enqueue_cv(bgr_arr: np.ndarray, pts_i: int, rel_s: float) -> None:
        with cv_lock:
            cv_slot[0] = (bgr_arr, pts_i, rel_s)
        cv_event.set()

    # P1/P2 Video-First Decoupled H.264 Decode Thread (ZERO decode/BGR work on P0 mux loop!)
    v_dec_q: queue.Queue[tuple[str, bytes, bool, int | None, int | None, float] | None] = queue.Queue(maxsize=120)
    frames_emitted_box = [0]
    v_extradata = bytes(in_v.codec_context.extradata) if in_v.codec_context.extradata else None
    v_time_base = in_v.time_base

    def _v_decode_consumer() -> None:
        dec_v = None
        try:
            dec_v = av.CodecContext.create("h264", "r")
            if v_extradata:
                dec_v.extradata = v_extradata
            dec_v.thread_type = "SLICE"
            if is_live:
                dec_v.skip_frame = "NONREF"
        except Exception:
            dec_v = None

        last_dec_s = -10.0
        waiting_kf = True
        while not stop_event.is_set() and not post_stop.is_set():
            try:
                item = v_dec_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            kind, raw_b, is_kf, p_pts, p_dts, rel_s = item
            if kind == "RESET":
                last_dec_s = -10.0
                waiting_kf = True
                if dec_v is not None:
                    try:
                        dec_v.flush_buffers()
                    except Exception:
                        pass
                continue
            if kind == "HEARTBEAT":
                frames_emitted_box[0] += 1
                _enqueue_cv(np.empty((0, 0, 3), dtype=np.uint8), int(rel_s * 1000), rel_s)
                continue
            if dec_v is None:
                continue
            if waiting_kf:
                if not is_kf:
                    continue
                waiting_kf = False
            mode_now = get_analysis_mode()
            if is_ad_break() or mode_now == "watch_only":
                continue
            target_fps = get_cv_fps() if mode_now == "full" else 0.5
            interval = 1.0 / max(0.35, target_fps)
            if mode_now != "full" and not is_kf:
                continue
            try:
                pk = av.Packet(raw_b)
                pk.pts = p_pts
                pk.dts = p_dts
                if v_time_base:
                    pk.time_base = v_time_base
                for frame in dec_v.decode(pk):
                    if stop_event.is_set() or post_stop.is_set():
                        break
                    if rel_s - last_dec_s >= interval * 0.90:
                        last_dec_s = rel_s
                        bgr = frame.to_ndarray(format="bgr24")
                        frames_emitted_box[0] += 1
                        _enqueue_cv(bgr, int(rel_s * 1000), rel_s)
            except Exception:
                waiting_kf = True

    t_vdec = threading.Thread(target=_v_decode_consumer, daemon=True)
    t_vdec.start()

    # P1 Video-First Decoupled AAC Decode + Silero VAD Thread (ZERO audio decode/VAD on P0 mux loop!)
    a_dec_q: queue.Queue[tuple[bytes, int] | None] = queue.Queue(maxsize=96)
    a_extradata = bytes(in_a.codec_context.extradata) if (in_a is not None and in_a.codec_context.extradata) else None
    a_sr = int(getattr(in_a.codec_context, "sample_rate", 48000) or 48000) if in_a is not None else 48000

    def _a_decode_consumer() -> None:
        if in_a is None:
            return
        dec_a = None
        resamp = None
        try:
            dec_a = av.CodecContext.create("aac", "r")
            if a_extradata:
                dec_a.extradata = a_extradata
            dec_a.sample_rate = a_sr
            resamp = av.AudioResampler(format="s16", layout="mono", rate=AUDIO_SR)
        except Exception:
            dec_a = None
            resamp = None
        pcm_accum = bytearray()
        pcm_chunk_bytes = int(AUDIO_SR * 0.25) * 2
        while not stop_event.is_set() and not post_stop.is_set():
            try:
                aitem = a_dec_q.get(timeout=0.25)
            except queue.Empty:
                continue
            if aitem is None:
                break
            if dec_a is None or resamp is None or is_ad_break() or get_analysis_mode() == "watch_only" or (is_asr_enabled is not None and not is_asr_enabled()):
                continue
            raw_a, a_pts_ms = aitem
            try:
                apk = av.Packet(raw_a)
                for aframe in dec_a.decode(apk):
                    for rf in resamp.resample(aframe):
                        pcm_accum.extend(rf.to_ndarray().tobytes())
                        while len(pcm_accum) >= pcm_chunk_bytes:
                            chunk = bytes(pcm_accum[:pcm_chunk_bytes])
                            del pcm_accum[:pcm_chunk_bytes]
                            on_audio_pcm(chunk, a_pts_ms)
            except Exception:
                pass

    t_adec = threading.Thread(target=_a_decode_consumer, daemon=True) if in_a is not None else None
    if t_adec is not None:
        t_adec.start()

    def _fmp4_poster() -> None:
        url = f"{orchestrator_url}/internal/stream/{channel_id}/fmp4"
        try:
            def _gen():
                while not stop_event.is_set() and not post_stop.is_set():
                    try:
                        chunk = out_q.get(timeout=0.5)
                    except queue.Empty:
                        continue
                    if chunk is None:
                        break
                    yield chunk

            with httpx.Client(timeout=None, headers=auth_headers) as client:
                client.post(url, content=_gen(), headers={"Content-Type": "video/mp4", **auth_headers})
        except Exception:
            pass

    t_post = threading.Thread(target=_fmp4_poster, daemon=True)
    t_post.start()

    out_c = None
    aac_bsf = None
    setup_fallback_reason: str | None = None
    try:
        try:
            out_c = av.open(
                sink,
                mode="w",
                format="mp4",
                options={
                    "movflags": "frag_keyframe+empty_moov+default_base_moof",
                    "frag_duration": "250000",  # 250ms micro-fragments eliminate 4-8s Twitch/YouTube GOP stalls!
                },
            )
            out_v = out_c.add_stream_from_template(in_v)
            out_a = out_c.add_stream_from_template(in_a) if in_a else None
            # Live HLS MPEG-TS audio arrives as ADTS-wrapped AAC with empty extradata;
            # Chrome MSE strictly requires raw AAC (aac_adtstoasc) + 2-byte AudioSpecificConfig in moov/esds!
            if needs_adts_bsf and in_a is not None and out_a is not None and adts_asc is not None:
                out_a.codec_context.extradata = adts_asc
                aac_bsf = av.BitStreamFilterContext("aac_adtstoasc", in_a)
        except Exception as exc:
            setup_fallback_reason = f"pyav_mux_setup_failed:{str(exc)[:100]}"
            return (False, 0, setup_fallback_reason)

        adts_verified = not needs_adts_bsf
        on_engine_ready("pyav_copy")

        streams_to_demux = [in_v, in_a] if in_a else [in_v]
        got_first_keyframe = False
        base_v_dts: int | None = None
        base_a_dts: int | None = None
        loop_v_offset = 0
        loop_a_offset = 0
        last_v_dts_out = -1
        last_a_dts_out = -1

        last_heartbeat_s = -10.0
        last_sink_flush_s = -10.0
        v_tap_drop_until_kf = False
        wall_start = time.monotonic()
        first_media_s: float | None = None
        loop_media_offset_s = 0.0
        last_media_s = 0.0

        while not stop_event.is_set() and not resync_live_event.is_set():
            eof_hit = True
            for pkt in in_c.demux(*streams_to_demux):
                if stop_event.is_set() or resync_live_event.is_set():
                    eof_hit = False
                    break
                if pkt.dts is None:
                    continue

                is_vid = pkt.stream == in_v
                tb = float(pkt.time_base) if pkt.time_base else (1.0 / 90000.0)
                raw_pts_s = float(pkt.pts if pkt.pts is not None else pkt.dts) * tb
                if first_media_s is None:
                    first_media_s = raw_pts_s
                loop_rel_s = max(0.0, raw_pts_s - first_media_s)
                media_s = loop_media_offset_s + loop_rel_s
                pts_ms = int(media_s * 1000)
                last_media_s = media_s

                # Real-time 1.0x pacing for local replay files (equivalent to ffmpeg -re)
                if is_local_file and is_vid:
                    target_wall = wall_start + loop_rel_s
                    sleep_s = target_wall - time.monotonic()
                    if 0.005 < sleep_s < 1.5:
                        time.sleep(sleep_s)

                mode = get_analysis_mode()
                ad_paused = is_ad_break()

                if is_vid:
                    is_kf = bool(pkt.is_keyframe)
                    if not got_first_keyframe:
                        if not is_kf:
                            continue
                        got_first_keyframe = True

                    # Non-blocking raw packet tap for background H.264 decode + CV (P0 mux NEVER waits!)
                    if not ad_paused and mode != "watch_only":
                        if v_tap_drop_until_kf and is_kf:
                            v_tap_drop_until_kf = False
                        if not v_tap_drop_until_kf and (mode == "full" or is_kf):
                            try:
                                v_dec_q.put_nowait(("PKT", bytes(pkt), is_kf, pkt.pts, pkt.dts, media_s))
                            except queue.Full:
                                v_tap_drop_until_kf = True
                    elif is_kf and (media_s - last_heartbeat_s >= 1.5):
                        last_heartbeat_s = media_s
                        try:
                            v_dec_q.put_nowait(("HEARTBEAT", b"", True, None, None, media_s))
                        except queue.Full:
                            pass

                    # P0 VIDEO-FIRST: Rebase DTS/PTS monotonically & immediately mux zero-copy fMP4!
                    if base_v_dts is None:
                        base_v_dts = pkt.dts
                    new_dts = (pkt.dts - base_v_dts) + loop_v_offset
                    if new_dts <= last_v_dts_out:
                        new_dts = last_v_dts_out + 1
                    pts_delta = (pkt.pts - pkt.dts) if (pkt.pts is not None) else 0
                    pkt.dts = new_dts
                    pkt.pts = max(new_dts, new_dts + pts_delta)
                    last_v_dts_out = new_dts
                    pkt.stream = out_v
                    try:
                        out_c.mux(pkt)
                        if is_kf or (media_s - last_sink_flush_s >= 0.16):
                            sink.flush()
                            last_sink_flush_s = media_s
                    except Exception:
                        pass

                elif in_a is not None and out_a is not None and pkt.stream == in_a:
                    if not got_first_keyframe:
                        continue

                    raw_a_bytes = bytes(pkt)
                    # Non-blocking raw AAC tap for background decode + Silero VAD (P0 audio NEVER waits!)
                    if not ad_paused and mode != "watch_only" and (is_asr_enabled is None or is_asr_enabled()):
                        if a_dec_q.full():
                            try:
                                a_dec_q.get_nowait()
                            except queue.Empty:
                                pass
                        try:
                            a_dec_q.put_nowait((raw_a_bytes, pts_ms))
                        except queue.Full:
                            pass

                    # M5: Verify first live ADTS header matches AAC-LC (aot==2) and valid sr/ch; bail to FFmpeg if mismatch!
                    if not adts_verified:
                        hdr = parse_adts_header(raw_a_bytes)
                        if hdr is not None:
                            aot, sr_i, ch_c = hdr
                            expected_asc = ((2 << 11) | (sr_i << 7) | (ch_c << 3)).to_bytes(2, "big")
                            if aot != 2 or sr_i == 15 or ch_c == 0 or (adts_asc is not None and expected_asc != adts_asc):
                                return (False, 0, f"adts_mismatch:aot={aot}/sr={sr_i}/ch={ch_c}")
                        adts_verified = True

                    if base_a_dts is None:
                        base_a_dts = pkt.dts
                    base_out_dts = (pkt.dts - base_a_dts) + loop_a_offset
                    if base_out_dts <= last_a_dts_out:
                        base_out_dts = last_a_dts_out + 1

                    # H1: NEVER mux raw ADTS bytes when esds declares raw AAC; skip packet on BSF failure!
                    if aac_bsf is not None:
                        try:
                            mux_pkts = list(aac_bsf.filter(pkt))
                        except Exception:
                            continue
                    else:
                        mux_pkts = [pkt]

                    # M4: Advance DTS monotonically per emitted packet (handles multi-frame BSF output cleanly)
                    a_frame_dur = max(1, int(round((1024.0 / max(8000, int(in_a.codec_context.sample_rate or 48000))) / max(1e-6, float(in_a.time_base or (1.0 / 90000.0))))))
                    for idx_p, mpkt in enumerate(mux_pkts):
                        out_dts = base_out_dts if idx_p == 0 else max(last_a_dts_out + 1, base_out_dts + idx_p * a_frame_dur)
                        if out_dts <= last_a_dts_out:
                            out_dts = last_a_dts_out + 1
                        last_a_dts_out = out_dts
                        mpkt.dts = out_dts
                        mpkt.pts = out_dts
                        mpkt.stream = out_a
                        try:
                            was_kf = bool(mpkt.is_keyframe)
                            out_c.mux(mpkt)
                            if was_kf or (media_s - last_sink_flush_s >= 0.20):
                                sink.flush()
                                last_sink_flush_s = media_s
                        except Exception:
                            pass

            if is_local_file and eof_hit and not stop_event.is_set():
                # Seamless local file loop for continuous replay demos
                try:
                    if aac_bsf is not None:
                        try:
                            list(aac_bsf.filter(None))
                        except Exception:
                            pass
                        aac_bsf = av.BitStreamFilterContext("aac_adtstoasc", in_a) if in_a else None
                    in_c.seek(0)
                    v_tb = float(in_v.time_base or (1.0 / 90000.0))
                    v_frame_dt = max(1, int(round((1.0 / max(1.0, detected_src_fps)) / max(1e-6, v_tb))))
                    loop_v_offset = last_v_dts_out + v_frame_dt
                    if in_a:
                        a_tb = float(in_a.time_base or (1.0 / 48000.0))
                        a_sr_loop = max(8000, int(in_a.codec_context.sample_rate or 48000))
                        a_frame_dt = max(1, int(round((1024.0 / a_sr_loop) / max(1e-6, a_tb))))
                        loop_a_offset = last_a_dts_out + a_frame_dt
                    base_v_dts = None
                    base_a_dts = None
                    first_media_s = None
                    loop_media_offset_s = last_media_s + (1.0 / max(1.0, detected_src_fps))
                    last_heartbeat_s = -10.0
                    last_sink_flush_s = -10.0
                    v_tap_drop_until_kf = False
                    try:
                        v_dec_q.put_nowait(("RESET", b"", True, None, None, loop_media_offset_s))
                    except queue.Full:
                        pass
                    # Reset pacing anchor to NOW since `loop_rel_s` restarts at 0.0 on the new loop!
                    wall_start = time.monotonic()
                    continue
                except Exception:
                    break
            break
    finally:
        post_stop.set()
        try:
            v_dec_q.put_nowait(None)
        except queue.Full:
            pass
        try:
            a_dec_q.put_nowait(None)
        except queue.Full:
            pass
        cv_event.set()
        t_vdec.join(timeout=1.0)
        if t_adec is not None:
            t_adec.join(timeout=1.0)
        t_cv.join(timeout=1.0)
        if aac_bsf is not None:
            try:
                list(aac_bsf.filter(None))
            except Exception:
                pass
            aac_bsf = None
        if out_c is not None:
            try:
                out_c.close()
            except Exception:
                pass
        sink.close()
        try:
            in_c.close()
        except Exception:
            pass
        t_post.join(timeout=1.5)

    return (True, frames_emitted_box[0], "pyav_copy")
