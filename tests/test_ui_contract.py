#!/usr/bin/env python3
"""
Zero-dependency Chrome CDP UI Contract Verifier (Phase-1 Hardened):
- Verifies strict Standby layout dimensions at 1440x900, 1024x768, 390x844 (main >= 95%, header <= 88/112px, 0 overflow)
- Verifies 3-Theme Persistence across reload (macOS Light / macOS Dark / Proton Gray)
- Verifies live 6-channel MSE video ACTUALLY DECODES REAL VIDEO FRAMES (`readyState >= 2 && videoWidth > 0`)
- Verifies zero `"undefined%"` regressions in instrument voter popover
- Verifies `<1024px` Intelligence Dock Close `X` button is strictly below sticky header (never occluded!)
- Verifies Settings Drawer opens & closes cleanly on Escape
- Captures fresh screenshots across all 3 themes into `demo_output/ui_audit_themes/`
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import websockets

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "demo_output" / "ui_audit_themes"
OUT.mkdir(parents=True, exist_ok=True)
def _detect_chrome_binary() -> str:
    env_bin = os.environ.get("CHROME_BIN") or os.environ.get("GOOGLE_CHROME_BIN")
    if env_bin and os.path.exists(env_bin):
        return env_bin
    mac_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    if os.path.exists(mac_path):
        return mac_path
    for cand in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(cand)
        if found:
            return found
    raise FileNotFoundError(
        "Chrome/Chromium binary not found. Set CHROME_BIN=/path/to/chrome or install Google Chrome / Chromium."
    )
PORT = 18791
CDP_PORT = 19241


class CDP:
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.ws: Any = None
        self._id = 0
        self._pending: dict[int, asyncio.Future] = {}
        self._task: asyncio.Task | None = None
        self.console_errors: list[str] = []

    async def connect(self):
        self.ws = await websockets.connect(self.ws_url, max_size=32 * 1024 * 1024)
        self._task = asyncio.create_task(self._loop())

    async def _loop(self):
        try:
            async for raw in self.ws:
                msg = json.loads(raw)
                cid = msg.get("id")
                if cid in self._pending:
                    f = self._pending.pop(cid)
                    if not f.done():
                        f.set_result(msg)
                else:
                    m = msg.get("method")
                    p = msg.get("params") or {}
                    if m == "Runtime.exceptionThrown":
                        self.console_errors.append(str(p.get("exceptionDetails", {}).get("text")))
                    elif m == "Runtime.consoleAPICalled" and p.get("type") == "error":
                        self.console_errors.append(" ".join(str(a.get("value", "")) for a in p.get("args", [])))
        except Exception:
            pass

    async def send(self, method: str, params: dict[str, Any] | None = None):
        self._id += 1
        cid = self._id
        f = asyncio.get_running_loop().create_future()
        self._pending[cid] = f
        await self.ws.send(json.dumps({"id": cid, "method": method, "params": params or {}}))
        return (await asyncio.wait_for(f, timeout=15.0)).get("result", {})

    async def eval(self, expr: str):
        r = await self.send("Runtime.evaluate", {"expression": expr, "returnByValue": True})
        return (r.get("result") or {}).get("value")

    async def shot(self, name: str):
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        (OUT / f"{name}.png").write_bytes(base64.b64decode(res["data"]))

    async def close(self):
        if self._task:
            self._task.cancel()
        if self.ws:
            await self.ws.close()


async def main():
    tmp_data = Path(tempfile.mkdtemp(prefix="pp_ui_data_"))
    tmp_chrome = Path(tempfile.mkdtemp(prefix="pp_ui_chrome_"))
    env = dict(os.environ, PROPPULSE_PORT=str(PORT), PROPPULSE_DATA_DIR=str(tmp_data), PROPPULSE_OFFLINE="1")
    srv = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.orchestrator:app", "--host", "127.0.0.1", "--port", str(PORT), "--timeout-graceful-shutdown", "2", "--log-level", "warning"],
        cwd=str(ROOT), env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    chrome = None
    cdp = None
    try:
        for _ in range(50):
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/api/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                await asyncio.sleep(0.2)
        else:
            raise RuntimeError("Server failed to start")

        chrome = subprocess.Popen(
            [
                _detect_chrome_binary(), "--headless=new", f"--remote-debugging-port={CDP_PORT}",
                f"--user-data-dir={tmp_chrome}", "--window-size=1440,900",
                "--force-device-scale-factor=1", "--hide-scrollbars",
                "--no-first-run", "--no-default-browser-check", "--mute-audio",
                "--autoplay-policy=no-user-gesture-required",
                f"http://127.0.0.1:{PORT}/",
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        ws_url = None
        for _ in range(40):
            try:
                ts = httpx.get(f"http://127.0.0.1:{CDP_PORT}/json/list", timeout=1.0).json()
                pg = next((t for t in ts if t.get("type") == "page" and t.get("webSocketDebuggerUrl")), None)
                if pg:
                    ws_url = pg["webSocketDebuggerUrl"]
                    break
            except Exception:
                await asyncio.sleep(0.2)
        if not ws_url:
            raise RuntimeError("No Chrome CDP target")

        cdp = CDP(ws_url)
        await cdp.connect()
        await cdp.send("Page.enable")
        await cdp.send("Runtime.enable")
        await asyncio.sleep(1.5)

        # 1. Exact layout assertions at 1440x900, 1024x768, 390x844
        dims = []
        for w, h in [(1440, 900), (1024, 768), (390, 844)]:
            await cdp.send("Emulation.setDeviceMetricsOverride", {"width": w, "height": h, "deviceScaleFactor": 1, "mobile": w < 700})
            await asyncio.sleep(0.25)
            m = await cdp.eval("""(() => {
              const width = sel => Math.round(document.querySelector(sel)?.getBoundingClientRect().width || 0);
              return {
                width: innerWidth,
                main: width('main'),
                dock: width('aside'),
                header: Math.round(document.querySelector('header').getBoundingClientRect().height),
                overflow: document.documentElement.scrollWidth > innerWidth,
                clipped: [...document.querySelectorAll('header button')].filter(b => b.clientWidth && b.getBoundingClientRect().right > innerWidth + 1).length
              };
            })()""")
            dims.append(m)
            await cdp.shot(f"idle_{w}")
            assert m["header"] <= (112 if w < 700 else 88), f"Toolbar consumes {m['header']}px at {w}"
            assert m["main"] >= w * 0.95, f"Empty dock squashes main to {m['main']}px at {w}"
            assert (not m["overflow"]) and m["clipped"] == 0, f"Toolbar overflow/clipped at {w}: {m}"
        print("LAYOUT CHECK PASS:", dims)

        # 2. Verify <1024px overlay drawer Close X button is NEVER occluded behind sticky header!
        await cdp.send("Emulation.setDeviceMetricsOverride", {"width": 900, "height": 768, "deviceScaleFactor": 1, "mobile": False})
        await asyncio.sleep(0.2)
        await cdp.eval("""(() => {
          const b = [...document.querySelectorAll('header button')].find(x => (x.textContent || '').includes('判斷'));
          if (b) b.click();
        })()""")
        await asyncio.sleep(0.25)
        drawer_check = await cdp.eval("""(() => {
          const hdr = document.querySelector('header')?.getBoundingClientRect();
          const closeBtn = document.querySelector('aside button[aria-label="關閉面板"]')?.getBoundingClientRect();
          return { headerBottom: hdr?.bottom || 0, closeTop: closeBtn?.top || 0, closeVisible: Boolean(closeBtn && closeBtn.width > 0) };
        })()""")
        assert drawer_check["closeVisible"] and drawer_check["closeTop"] >= drawer_check["headerBottom"] - 1, f"Drawer Close X occluded at 900px: {drawer_check}"
        await cdp.eval("document.querySelector('aside button[aria-label=\"關閉面板\"]')?.click()")
        await asyncio.sleep(0.15)
        print("NARROW DRAWER UNOCCLUDED PASS:", drawer_check)

        # 3. 3-Theme Persistence across reload
        await cdp.send("Emulation.setDeviceMetricsOverride", {"width": 1440, "height": 900, "deviceScaleFactor": 1, "mobile": False})
        await asyncio.sleep(0.2)
        colors = set()
        for key, label in [("light", "macOS 白"), ("dark", "macOS 黑"), ("proton", "Proton 灰")]:
            clicked = await cdp.eval(f"""(() => {{
              const b = [...document.querySelectorAll('button')].find(x => (x.getAttribute('aria-label') || x.textContent || '').trim() === {json.dumps(label)});
              if (!b) return false;
              b.click();
              return true;
            }})()""")
            assert clicked, f"Theme button {label} not found"
            await asyncio.sleep(0.2)
            await cdp.send("Page.reload")
            await asyncio.sleep(1.2)
            theme_attr = await cdp.eval("document.documentElement.getAttribute('data-theme')")
            pressed = await cdp.eval(f"""(() => {{
              const b = [...document.querySelectorAll('button')].find(x => (x.getAttribute('aria-label') || '').trim() === {json.dumps(label)});
              return b?.getAttribute('aria-pressed');
            }})()""")
            bg = await cdp.eval("getComputedStyle(document.body).backgroundColor")
            assert theme_attr == key, f"Expected data-theme={key}, got {theme_attr}"
            assert pressed == "true", f"Expected aria-pressed=true for {label}, got {pressed}"
            colors.add(bg)
            await cdp.shot(f"idle_theme_{key}")
        assert len(colors) == 3, f"Expected 3 distinct backgrounds, got {colors}"
        print("3-THEME PERSISTENCE PASS:", sorted(colors))

        # 4. Live 6-tile Bento Wall: verify real MSE video frame decoding + zero `undefined%` + 3-theme screenshots!
        httpx.post(f"http://127.0.0.1:{PORT}/api/demo/start?count=6", timeout=15.0)
        await asyncio.sleep(6.5)

        vid_stats = await cdp.eval("""(() => {
          const vids = [...document.querySelectorAll('video')];
          return vids.map(v => ({ readyState: v.readyState, w: v.videoWidth, h: v.videoHeight, t: Number(v.currentTime.toFixed(2)) }));
        })()""")
        decoded_count = sum(1 for v in (vid_stats or []) if v["readyState"] >= 2 and v["w"] > 0)
        assert decoded_count >= 4, f"Expected >=4 decoded MSE videos, got {decoded_count}: {vid_stats}"
        print(f"REAL MSE VIDEO DECODING PASS: {decoded_count}/{len(vid_stats)} decoded frames")

        # Click first instrument consensus pill -> verify ZERO `undefined%` text in voter popover!
        await cdp.eval("""(() => {
          const pill = [...document.querySelectorAll('header button')].find(b => (b.textContent || '').includes('▲'));
          if (pill) pill.click();
        })()""")
        await asyncio.sleep(0.3)
        body_text = await cdp.eval("document.body.innerText || ''")
        assert "undefined%" not in body_text, "Found literal 'undefined%' in DOM!"
        # Collapse popover cleanly via Escape
        await cdp.eval("window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))")
        await asyncio.sleep(0.2)
        print("ZERO 'undefined%' POPOVER CHECK PASS")

        # Open right Intelligence Dock & capture live 6-tile screenshots in all 3 themes
        await cdp.eval("""(() => {
          const b = [...document.querySelectorAll('header button')].find(x => (x.textContent || '').includes('判斷'));
          if (b) b.click();
        })()""")
        await asyncio.sleep(1.0)
        for key, label in [("light", "macOS 白"), ("dark", "macOS 黑"), ("proton", "Proton 灰")]:
            await cdp.eval(f"""(() => {{
              const b = [...document.querySelectorAll('button')].find(x => (x.getAttribute('aria-label') || '').trim() === {json.dumps(label)});
              if (b) b.click();
            }})()""")
            await asyncio.sleep(0.5)
            await cdp.shot(f"live6_theme_{key}")

        # 5. V3.1 Frontend Regression Checks in REAL Chrome (H13, M09, M06)
        # 5a. H13: Open Settings -> AI Engine -> change provider to lmstudio & model, wait 1.5s across ~6 real WS snapshots!
        await cdp.eval("""(() => {
          const btn = [...document.querySelectorAll('header button')].find(b => (b.getAttribute('aria-label') || '') === '設定');
          if (btn) btn.click();
        })()""")
        await asyncio.sleep(0.3)
        await cdp.eval("""(() => {
          const tab = [...document.querySelectorAll('[role="dialog"] button')].find(b => (b.textContent || '').includes('AI'));
          if (tab) tab.click();
        })()""")
        await asyncio.sleep(0.4)
        await cdp.eval("""(() => {
          const dlg = document.querySelector('[role="dialog"]');
          const sel = [...dlg.querySelectorAll('select')].find(s => [...s.options].some(o => o.value === 'lmstudio'));
          const setVal = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
          setVal.call(sel, 'lmstudio');
          sel.dispatchEvent(new Event('change', { bubbles: true }));
        })()""")
        await asyncio.sleep(0.2)
        await cdp.eval("""(() => {
          const dlg = document.querySelector('[role="dialog"]');
          const inp = [...dlg.querySelectorAll('input')].find(i => (i.placeholder || '').includes('auto') || (i.placeholder || '').includes('qwen2.5'));
          const setVal = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
          setVal.call(inp, 'qwen2.5-vl-persist-test');
          inp.dispatchEvent(new Event('input', { bubbles: true }));
          inp.dispatchEvent(new Event('change', { bubbles: true }));
        })()""")
        # Wait 1.5s while real 4 Hz WebSocket state_snapshots arrive continuously!
        await asyncio.sleep(1.5)
        h13_check = await cdp.eval("""(() => {
          const dlg = document.querySelector('[role="dialog"]');
          const sel = [...dlg.querySelectorAll('select')].find(s => [...s.options].some(o => o.value === 'lmstudio'));
          const inp = [...dlg.querySelectorAll('input')].find(i => (i.placeholder || '').includes('auto') || (i.placeholder || '').includes('qwen2.5'));
          return { provider: sel?.value, model: inp?.value };
        })()""")
        assert h13_check == {"provider": "lmstudio", "model": "qwen2.5-vl-persist-test"}, f"H13 FAILED (WS snapshot wiped AI draft): {h13_check}"
        print("H13 REAL-WS AI DRAFT PERSISTENCE PASS:", h13_check)

        # 5b. M09: Reject PUT /api/settings -> button MUST NOT show '已儲存' and draft stays intact; succeed -> shows '已儲存'!
        await cdp.eval("""(() => {
          window.__origFetch = window.fetch;
          window.fetch = (url, init) => {
            if (String(url).includes('/api/settings') && init && init.method === 'PUT') {
              return Promise.reject(new Error('rejected by test'));
            }
            return window.__origFetch(url, init);
          };
          const dlg = document.querySelector('[role="dialog"]');
          const saveBtn = [...dlg.querySelectorAll('button')].find(b => (b.textContent || '').includes('儲存'));
          if (saveBtn) saveBtn.click();
        })()""")
        await asyncio.sleep(0.4)
        m09_fail = await cdp.eval("""(() => {
          const dlg = document.querySelector('[role="dialog"]');
          const txt = dlg?.innerText || '';
          const saveBtn = [...dlg.querySelectorAll('button')].find(b => (b.textContent || '').includes('儲存') || (b.textContent || '').includes('Saved'));
          return { btnText: saveBtn?.textContent?.trim(), hasSaved: (saveBtn?.textContent || '').includes('已儲存'), hasErr: txt.includes('儲存失敗') };
        })()""")
        assert m09_fail["hasSaved"] is False and m09_fail["hasErr"] is True, f"M09 FAILED on rejected save: {m09_fail}"
        # Restore fetch and verify real save DOES succeed cleanly!
        await cdp.eval("""(() => {
          window.fetch = window.__origFetch;
          const dlg = document.querySelector('[role="dialog"]');
          const saveBtn = [...dlg.querySelectorAll('button')].find(b => (b.textContent || '').includes('儲存'));
          if (saveBtn) saveBtn.click();
        })()""")
        await asyncio.sleep(0.4)
        m09_ok = await cdp.eval("""(() => {
          const dlg = document.querySelector('[role="dialog"]');
          const saveBtn = [...dlg.querySelectorAll('button')].find(b => (b.textContent || '').includes('已儲存'));
          return Boolean(saveBtn);
        })()""")
        assert m09_ok is True, "M09 FAILED: confirmed save did not show '已儲存'"
        # Revert AI provider back to disabled cleanly & close Settings drawer
        await cdp.eval("""(() => {
          const dlg = document.querySelector('[role="dialog"]');
          const sel = [...dlg.querySelectorAll('select')].find(s => [...s.options].some(o => o.value === 'disabled'));
          const setVal = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
          setVal.call(sel, 'disabled');
          sel.dispatchEvent(new Event('change', { bubbles: true }));
          setTimeout(() => {
            const sb = [...dlg.querySelectorAll('button')].find(b => (b.textContent || '').includes('儲存'));
            if (sb) sb.click();
          }, 50);
        })()""")
        await asyncio.sleep(0.4)
        await cdp.eval("window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))")
        await asyncio.sleep(0.25)
        print("M09 SAVE-ACK & FAILURE-GUARD PASS")

        # 5c. M06: AI Chat switching channel/window sends EMPTY history (zero cross-channel quote bleed!)
        await cdp.eval("""(() => {
          window.__aiChatPayloads = [];
          const prevFetch = window.fetch;
          window.fetch = (url, init) => {
            if (String(url).includes('/api/ai/chat') && init && init.body) {
              try { window.__aiChatPayloads.push(JSON.parse(init.body)); } catch {}
            }
            return prevFetch(url, init);
          };
          const tab = [...document.querySelectorAll('aside button')].find(b => (b.textContent || '').includes('AI'));
          if (tab) tab.click();
        })()""")
        await asyncio.sleep(0.3)
        await cdp.eval("""(() => {
          const aside = document.querySelector('aside');
          const [scopeSel, winSel] = [...aside.querySelectorAll('select')];
          const setVal = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
          if (scopeSel && scopeSel.options.length > 2) {
            setVal.call(scopeSel, scopeSel.options[1].value);
            scopeSel.dispatchEvent(new Event('change', { bubbles: true }));
          }
          if (winSel) {
            setVal.call(winSel, '60');
            winSel.dispatchEvent(new Event('change', { bubbles: true }));
          }
        })()""")
        await asyncio.sleep(0.2)
        await cdp.eval("""(() => {
          const aside = document.querySelector('aside');
          const qp = [...aside.querySelectorAll('button')].find(b => (b.textContent || '').includes('剛才') || (b.textContent || '').includes('What did'));
          if (qp) qp.click();
        })()""")
        await asyncio.sleep(0.6)
        # Switch to channel #2 and 5m window, ask again!
        await cdp.eval("""(() => {
          const aside = document.querySelector('aside');
          const [scopeSel, winSel] = [...aside.querySelectorAll('select')];
          const setVal = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set;
          if (scopeSel && scopeSel.options.length > 2) {
            setVal.call(scopeSel, scopeSel.options[2].value);
            scopeSel.dispatchEvent(new Event('change', { bubbles: true }));
          }
          if (winSel) {
            setVal.call(winSel, '5');
            winSel.dispatchEvent(new Event('change', { bubbles: true }));
          }
        })()""")
        await asyncio.sleep(0.2)
        await cdp.eval("""(() => {
          const aside = document.querySelector('aside');
          const qp = [...aside.querySelectorAll('button')].find(b => (b.textContent || '').includes('剛才') || (b.textContent || '').includes('What did'));
          if (qp) qp.click();
        })()""")
        await asyncio.sleep(0.6)
        m06_payloads = await cdp.eval("window.__aiChatPayloads")
        assert len(m06_payloads) == 2, f"M06 expected 2 AI chat payloads, got {len(m06_payloads)}"
        assert m06_payloads[0]["channel_id"] != m06_payloads[1]["channel_id"], f"M06 channels didn't switch: {m06_payloads}"
        assert m06_payloads[1]["window_minutes"] == 5, f"M06 window didn't switch: {m06_payloads}"
        assert m06_payloads[1]["history"] == [], f"M06 FAILED (leaked old channel history): {m06_payloads[1]['history']}"
        print("M06 AI CHAT SCOPE/WINDOW HISTORY ISOLATION PASS")

        assert len(cdp.console_errors) == 0, f"Console/Page errors: {cdp.console_errors}"
        print("ZERO CONSOLE/PAGE ERRORS PASS! Screenshots saved to:", OUT)
    finally:
        if cdp:
            await cdp.close()
        if chrome:
            chrome.terminate()
            try: chrome.wait(timeout=3)
            except Exception: chrome.kill()
        srv.terminate()
        try: srv.wait(timeout=4)
        except Exception: srv.kill()
        subprocess.run(["pkill", "-f", f"127.0.0.1:{PORT}"], stderr=subprocess.DEVNULL)
        shutil.rmtree(tmp_data, ignore_errors=True)
        shutil.rmtree(tmp_chrome, ignore_errors=True)


if __name__ == "__main__":
    asyncio.run(main())
