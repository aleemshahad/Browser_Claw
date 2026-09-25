import asyncio
import json

from browser.cdp_engine import CDPEngine

JS = r"""
(() => {
  const out = {url: location.href, title: document.title};
  const boxes = document.querySelectorAll('[contenteditable="true"], [role="textbox"], textarea');
  out.editableCount = boxes.length;
  out.editables = [];
  for (let i = 0; i < boxes.length && i < 12; i++) {
    const e = boxes[i];
    out.editables.push({
      tag: e.tagName,
      role: e.getAttribute('role'),
      ce: e.getAttribute('contenteditable'),
      aria: (e.getAttribute('aria-label') || '').slice(0, 60),
      vis: !!(e.offsetWidth || e.offsetHeight)
    });
  }
  const cands = [];
  const all = document.querySelectorAll('[aria-label], [data-testid], [role="button"]');
  for (let j = 0; j < all.length && j < 500; j++) {
    const el = all[j];
    const l = el.getAttribute('aria-label') || el.getAttribute('data-testid') || '';
    if (/post|composer|status|on your mind|create|write|life event/i.test(l)) {
      cands.push({tag: el.tagName, label: l.slice(0, 70), role: el.getAttribute('role'), vis: !!(el.offsetWidth || el.offsetHeight)});
    }
  }
  out.candidates = cands.slice(0, 20);
  out.bodyLen = document.body ? document.body.innerText.length : -1;
  out.head = document.body ? document.body.innerText.slice(0, 150) : '';
  return JSON.stringify(out);
})()
"""


async def main():
    cdp = CDPEngine()
    await cdp.connect()
    res = await cdp.eval_js(JS)
    print(res)
    await cdp.close()


asyncio.run(main())
