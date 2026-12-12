"""Optional compute-server acceptance check for an actual report, served from file://.

Requires a separate environment with Python Playwright and Chromium. The report itself
has no dependency on either. No HTTP server, GPU acceleration or persistent profile.
"""
import argparse
from pathlib import Path


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def check(page, path, width, shots):
    page.set_viewport_size({"width": width, "height": 960})
    page.goto(path.as_uri(), wait_until="load")
    page.evaluate("() => document.fonts.ready")
    require(page.locator("h1").count() == 1, "missing document heading")
    require(page.evaluate("document.fonts.check('400 20px Literata') && "
                          "document.fonts.check('400 16px \"Fira Sans\"')"), "offline fonts unavailable")
    require(page.evaluate("Array.from(document.images).every(i => i.complete && i.naturalWidth > 0)"),
            "a capture or identity asset did not decode")
    require(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),
            f"page overflow at {width}px")
    require(page.evaluate("""() => [...document.querySelectorAll('a[href^="#"]')].every(
        a => document.getElementById(a.hash.slice(1)))"""), "unresolved fragment link")
    require(page.evaluate("""() => [...document.querySelectorAll('input,select')].every(
        control => control.labels.length || control.getAttribute('aria-label'))"""), "unlabelled control")
    require(page.evaluate("""() => [...document.querySelectorAll('button')].every(
        b => b.innerText.trim() || b.getAttribute('aria-label'))"""), "unlabelled button")
    page.keyboard.press("Tab")
    require(page.locator(".skip").evaluate("el => document.activeElement === el"), "skip link tab order")
    page.keyboard.press("Enter")
    if shots:
        page.evaluate("window.scrollTo(0,0)")
        page.screenshot(path=str(shots / f"overview-{width}.png"))

    scenes = page.locator(".scenes")
    for i, plate in enumerate(page.locator(".plate").all()):
        if scenes.count():
            scenes.select_option(index=i)
        require(plate.is_visible(), f"scene {i + 1} hidden")
        same = plate.locator("img").evaluate_all("""items => items.length === 2 &&
            items[0].naturalWidth === items[1].naturalWidth &&
            items[0].naturalHeight === items[1].naturalHeight""")
        slider = plate.get_by_role("slider")
        require(slider.count() == int(same), f"bad split availability on scene {i + 1}")
        if same:
            slider.focus()
            for key, value in (("Home", "0"), ("ArrowRight", "1"), ("End", "100")):
                page.keyboard.press(key)
                require(slider.input_value() == value, f"native range failed {key}")
                require(slider.get_attribute("aria-valuetext").startswith(value + "% before"),
                        "stale accessible position")
            plate.get_by_role("button", name="Split", exact=True).click()
            require(slider.input_value() == "50", "split did not recenter")
        require(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),
                f"scene {i + 1} overflow at {width}px")
    enlarge = page.locator(".expand")
    if enlarge.is_visible():
        enlarge.click()
        require(enlarge.get_attribute("aria-pressed") == "true", "enlarge state")
        enlarge.click()

    for chart in page.locator(".chart").all():
        form = chart.locator(".filters")
        if form.count():
            require(form.is_visible(), "interactive chart did not initialize")
        stat = chart.locator('[data-filter="stat"]')
        if stat.count():
            stat.select_option("p95")
            require(chart.locator('.result[data-stat="p95"]:visible').count() > 0, "p95 missing")
            require(not chart.locator('.result[data-stat="value"]:visible').count(), "primary still visible")
            stat.select_option("both")
        search = chart.locator('input[type="search"]')
        if search.count():
            search.fill("__offline_test_string_no_match_42a9bd__")
            require(not chart.locator(".row:visible").count(), "unmatched rows remain")
            require("No matching rows" in chart.get_by_role("status").inner_text(), "missing filter feedback")
        if form.count():
            form.get_by_role("button", name="Reset", exact=True).click()
        row = chart.locator(".row:visible").first
        summary = row.locator("summary").first
        summary.focus()
        page.keyboard.press("Enter")
        require(row.evaluate("el => el.open"), "row did not expand with keyboard")
        require(page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"),
                f"expanded chart overflow at {width}px")
        if shots:
            chart.scroll_into_view_if_needed()
            page.screenshot(path=str(shots / f'{chart.locator("..").get_attribute("id")}-{width}.png'))
        page.keyboard.press("Enter")
    ref = page.locator("a.ref:visible").first
    if ref.count():
        dest = ref.get_attribute("href")
        ref.click()
        page.wait_for_function("s => document.querySelector(s).open", arg=dest)
        require(page.locator(dest + " > summary").evaluate("el => document.activeElement === el"),
                "citation didn't focus its source")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--shots", type=Path, help="optional output directory for inspection captures")
    parser.add_argument("--chromium", help="path to an existing Chromium executable")
    args = parser.parse_args()
    if args.shots:
        args.shots.mkdir(parents=True, exist_ok=True)
    from playwright.sync_api import sync_playwright

    errors = []
    with sync_playwright() as sync:
        browser = sync.chromium.launch(headless=True, executable_path=args.chromium, args=["--disable-gpu"])
        try:
            for width in (1440, 768, 390, 320):
                context = browser.new_context(offline=True, reduced_motion="reduce")
                try:
                    page = context.new_page()
                    page.set_default_timeout(8000)
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
                    page.on("request", lambda req: errors.append("Unexpected URL " + req.url[:120])
                            if not req.url.startswith(("file:", "data:")) else None)
                    check(page, args.report.resolve(), width, args.shots)
                    require(not errors, errors)
                    print(f"PASS {width}px")
                finally:
                    context.close()
            context = browser.new_context(offline=True, java_script_enabled=False)
            page = context.new_page()
            page.goto(args.report.resolve().as_uri())
            require(page.locator("#evidence").is_visible(), "no-script evidence missing")
            require(not page.locator(".interactive:visible").count(), "inert controls visible")
            require(not page.locator(".plate:not(:visible)").count(), "no-script capture hidden")
            print("PASS static disclosure without JavaScript")
        finally:
            browser.close()


if __name__ == "__main__":
    main()
