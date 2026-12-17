// Use Playwright Core + local Chrome. No accounts or network fixtures.
// Default checks are read-only. --lab opts in to writes on a disposable offline instance.
const assert = require('node:assert/strict');
const { chromium } = require('playwright-core');
const path = require('node:path');
const fs = require('node:fs');
const url = process.env.PROP_UI_URL || 'http://127.0.0.1:18765/';
const out = process.env.PROP_UI_SHOTS;
if (out) fs.mkdirSync(out, { recursive: true });

async function test() {
  const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--mute-audio'] });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 900 }, colorScheme: 'light', reducedMotion: 'reduce' });
    const errors = [];
    p.on('pageerror', e => errors.push(String(e)));
    p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
    const shot = async name => { if (out) await p.screenshot({ path: path.join(out, name + '.png') }); };
    const button = name => p.getByRole('button', { name, exact: true }).first();
    const dimensions = () => p.evaluate(() => {
      const width = sel => Math.round(document.querySelector(sel)?.getBoundingClientRect().width || 0);
      return { width: innerWidth, main: width('main'), dock: width('aside'),
        header: Math.round(document.querySelector('header').getBoundingClientRect().height),
        overflow: document.documentElement.scrollWidth > innerWidth,
        clipped: [...document.querySelectorAll('header button')].filter(b => b.clientWidth && b.getBoundingClientRect().right > innerWidth + 1).length };
    });
    p.setDefaultTimeout(4000);
    await p.goto(url);
    await p.locator('main').waitFor();
    const dims = [];
    for (const [width, height] of [[1440,900],[1024,768],[390,844]]) {
      await p.setViewportSize({width, height});
      await p.waitForTimeout(180);
      dims.push(await dimensions());
      await shot('idle-' + width);
    }
    console.log('layout', dims);
    if (!process.argv.includes('--theme-only')) for (const m of dims) {
      assert(m.header <= (m.width < 700 ? 112 : 88), `Toolbar consumes ${m.header}px at ${m.width}`);
      assert(m.main >= m.width * .95, `Empty dock squashes main to ${m.main}px at ${m.width}`);
      assert(!m.overflow && !m.clipped, 'Toolbar clipped');
    }
    await p.setViewportSize({width:1440,height:900});
    const colors = new Set();
    for (const [key, name] of [['light','macOS 白'],['dark','macOS 黑'],['proton','Proton 灰']]) {
      await button(name).click();
      await p.reload();
      await p.locator('main').waitFor();
      assert.equal(await p.locator('html').getAttribute('data-theme'),key);
      assert.equal(await button(name).getAttribute('aria-pressed'),'true');
      colors.add(await p.locator('body').evaluate(el=>getComputedStyle(el).backgroundColor));
      await shot(key);
    }
    assert.equal(colors.size, 3);
    console.log('persisted palettes', [...colors]);
    assert.deepEqual(errors, []);
  } finally { await browser.close(); }
}
test().catch(e => { console.error(e); process.exitCode = 1; });
