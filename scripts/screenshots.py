"""Capture the documentation screenshots from a running app.

Run the app without prepared WM-811K data, so that no real wafer map ends up in an image.

Needs Playwright with Chromium: ``pip install playwright && playwright install chromium``.
"""

import os
import sys

from playwright.sync_api import sync_playwright

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8050"
PAGES = {
    "overview": "/",
    "explorer": "/wafers",
    "classifier": "/classifier",
    "yield": "/yield",
    "spc": "/spc",
    "variation": "/variation",
    "about": "/about",
}

with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH"))
    page = browser.new_page(viewport={"width": 1400, "height": 900}, device_scale_factor=2)
    errors = []
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(str(e)))
    for name, path in PAGES.items():
        page.goto(BASE + path)
        page.wait_for_selector(".panel")
        page.wait_for_load_state("networkidle")
        page.wait_for_timeout(1500)
        page.screenshot(path=f"docs/images/{name}.png", full_page=True)
        real = page.locator("#real-results")
        if name == "classifier" and real.count():
            real.screenshot(path="docs/images/classifier-wm811k.png")
    browser.close()
if errors:
    sys.exit("browser errors:\n" + "\n".join(errors))
