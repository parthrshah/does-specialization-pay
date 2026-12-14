"""
scripts/capture_prototype.py
============================
Capture the TripMate Router screenshots used in the paper (Fig. 6) from a running server.

  uvicorn app.main:app --port 8765          # in prototype/, with ANTHROPIC_API_KEY set for panel (b)
  python scripts/capture_prototype.py --url http://127.0.0.1:8765 --out paper/figures/proto

Panels: (a) parsed request + routing decision + evidence, (b) a live plan with its checks and compute
(one real Claude Haiku run, about $0.01), (c) a recorded fault-injection run without checkpoints (the
planted hotel reaches the plan, highlighted), (d) the same trip with zero-token checkpoints (blocked).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

REQUEST = ("Plan an 8-day trip from Boston to Rome, Florence and Venice, May 10-17 2027, under $3,400. "
           "4-star hotels only, travel between cities by train, and vegetarian food every day.")
LEAK = "rq3|llama8b|M04|pipeline|r0|v0|i1|rep1"
BLOCK = "rq3|llama8b|M04|pipeline|r0|v1|i1|rep1"


def shot(page, locator, path: Path, max_height: int | None = None):
    """Element screenshot (Playwright scrolls it into view), cropped to max_height CSS pixels."""
    locator.screenshot(path=str(path))
    if max_height:
        from PIL import Image
        img = Image.open(path)
        scale = img.width / locator.bounding_box()["width"]
        if img.height > max_height * scale:
            img.crop((0, 0, img.width, int(max_height * scale))).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--out", default="paper/figures/proto")
    ap.add_argument("--skip-live", action="store_true", help="do not run the live plan (panel b)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 700, "height": 1000}, device_scale_factor=3)
        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.goto(a.url)
        page.wait_for_selector("#model option", state="attached")
        page.select_option("#model", "haiku")
        page.fill("#req", REQUEST)
        page.wait_for_function("document.querySelector('#evidence').innerText.length > 20", timeout=20000)
        page.wait_for_timeout(500)
        shot(page, page.locator("#view-plan .card").nth(1), out / "a_routing.png")

        if not a.skip_live:
            page.click("#planBtn")
            page.wait_for_selector("#results .card .result-head .badge", timeout=240000)
            page.wait_for_function("!document.querySelector('#planBtn').disabled", timeout=240000)
            page.wait_for_timeout(500)
            shot(page, page.locator("#results .card").first, out / "b_plan.png", max_height=620)

        page.click(".tab[data-view=replay]")
        page.wait_for_selector("#rTask option", state="attached")
        for run_id, name in ((LEAK, "c_leak.png"), (BLOCK, "d_block.png")):
            page.select_option("#rTask", "M04")
            page.select_option("#rModel", "llama8b")
            page.locator(f'#rRuns .run[data-id="{run_id}"]').click()
            page.wait_for_selector("#rDetail .fault")
            if name == "c_leak.png":
                page.locator("#rDetail mark").first.scroll_into_view_if_needed()
            page.wait_for_timeout(300)
            shot(page, page.locator("#rDetail .card"), out / name, max_height=560)
        browser.close()
    print("console errors:", errors or "none")


if __name__ == "__main__":
    main()
