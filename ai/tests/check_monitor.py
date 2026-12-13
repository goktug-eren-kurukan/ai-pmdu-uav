"""Optional browser checks. Run with Playwright and Chrome, without a serial device."""
from pathlib import Path

from playwright.sync_api import sync_playwright

UI = Path(__file__).resolve().parents[2] / "ui"
SERIAL = """
Object.defineProperty(navigator, 'serial', {value: {
    requestPort: async () => ({
        open: async () => {},
        close: async () => {},
        writable: new WritableStream(),
        readable: new ReadableStream({
            start(c) {
                window.feed = t => c.enqueue(new TextEncoder().encode(t+"\\n"));
                window.disconnect = () => c.close();
            }
        })
    })
}})
"""


def check(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("https://**/*", lambda route: route.abort())
    # Keep the 1 s boundary deterministic even on a slow test machine.
    page.clock.install(time="2026-01-01T12:00:00Z")
    page.clock.pause_at("2026-01-01T12:00:30Z")
    page.add_init_script(SERIAL)
    page.goto((UI / "index.html").as_uri())
    # The initial replay is paused at an ESC warning.
    assert page.locator("#play").get_attribute("aria-label") == "Play"
    assert page.locator(".ch.hot").count() == 1
    page.click("#more")
    assert page.locator("#breakdown > div").count() == 9
    page.click("#closeE")
    page.click("#limits")
    assert page.locator("#limits").get_attribute("aria-pressed") == "true"
    page.click("#settings")
    assert page.locator("#pbody tr").count() == 7
    page.click("#params summary")
    assert "latched" in page.locator("#fmt").inner_text()
    page.click("#close")
    for width in (360, 768, 1366):
        page.set_viewport_size({"width": width, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")

    flights = page.evaluate("window.PMDU_DEMO.flights")
    assert len(flights) == 7

    def seek(flight, seconds):
        page.evaluate("""([flight, seconds]) => {
            const select = document.getElementById('flight');
            if (+select.value !== flight) {
                select.value = flight;
                select.dispatchEvent(new Event('change'));
                document.getElementById('play').click();
            }
            const slider = document.getElementById('scrub');
            slider.value = seconds;
            slider.dispatchEvent(new Event('input'));
        }""", [flight, seconds])

    def state():
        return page.evaluate("""() => [
            document.querySelector('#stTxt').innerText,
            document.querySelector('#stSub').innerText,
            Array.from(document.querySelectorAll('.an.w'), el => el.id)
        ]""")

    def focused(level):
        return page.locator(f'.ch[data-focus="{level}"] .pill').evaluate_all(
            "items => items.map(el => el.id)"
        )

    for i, flight in enumerate(flights):
        row = next((r for r in flight["rec"] if r[17]), flight["rec"][0])
        seek(i, row[0])
        title, _, lights = state()
        assert (title == "WARNING") == bool(row[17])
        assert lights == (["an" + str(row[18])] if row[17] else [])

    for expected in ("NOMINAL", "CAUTION"):
        row = next(r for r in flights[0]["rec"]
                   if not r[21] and (r[16] > 0.6) == (expected == "CAUTION"))
        seek(0, row[0])
        assert state()[0] == expected
        assert page.locator("body").get_attribute("data-health") == expected
        assert not focused("alarm")
        outputs = {2: "t0", 3: "t1", 5: "t2", 6: "t3", 7: "t4"}
        watch = outputs.get(row[18]) if expected == "CAUTION" else None
        assert focused("watch") == ([watch] if watch else [])

    seek(5, 0)
    page.click("#nextEvent")
    assert state()[2] == ["an0"] and "voltage dips" in state()[1]
    assert page.locator("#clock").inner_text() == "01:26.3"
    seek(6, 216.1)
    assert state()[2] == [] and "uncertain" in state()[1]
    seek(6, 215.9)
    assert "uncertain" not in state()[1]

    page.click("#mLive")
    page.click("#connect")
    page.wait_for_function("typeof window.feed === 'function'")

    page.clock.fast_forward(1001)
    assert page.locator("#link").inner_text() == "NO DATA"
    assert page.locator("#apply").is_disabled()

    def send(t, alarm, group, rule, latched=None, armed=0):
        row = flights[0]["rec"][0].copy()
        row[0] = t
        row[16] = 1.1 if alarm else 0.1
        row[17:22] = [alarm, group, rule, armed, alarm if latched is None else latched]
        if latched == "legacy":
            del row[21]
        line = ",".join(str(x if x is not None else 0) for x in row[:-1] + row[-1])
        page.evaluate("t => feed(t)", line)

    # Joining a held episode without its alarm must not invent a source.
    send(0, 0, 2, 3, latched=1)
    assert state()[0] == "WARNING" and not state()[2]
    assert not focused("alarm")
    for i, group in enumerate((2, 3, 5, 6, 7)):
        send((i + 1) / 100, 1, group, -1)
        assert focused("alarm") == [f"t{i}"]
    send(0.06, 1, 4, -1)  # A shared ESC estimate cannot identify one motor branch.
    assert not focused("alarm")
    send(0.07, 1, 7, 10)
    assert focused("alarm") == ["t4"]
    assert "camera" in state()[1]
    send(0.1, 1, -1, -2)
    assert not state()[2] and "uncertain" in state()[1]
    assert "ISOLATE" not in page.locator("#t4").inner_text()
    send(0.2, 1, 2, -2)
    assert state()[2] == ["an2"] and "recent evidence" in state()[1]
    send(0.3, 0, 3, 3, latched=1)
    assert "Last warning" in state()[1] and state()[2] == ["an2"]
    assert not focused("alarm") and not focused("watch")
    # A local 10-second timer would get both these transitions wrong.
    send(12, 0, 2, 3, latched=1)
    assert state()[2] == ["an2"]
    send(12.1, 1, 3, 4)
    assert focused("alarm") == ["t1"]
    page.evaluate("feed('T,missing')")
    assert not focused("alarm") and page.locator("#t1").inner_text() == "HELD"
    send(12.2, 0, 2, 3, latched=0)
    assert state()[0] != "WARNING"
    page.evaluate("feed('T,missing')")
    page.set_viewport_size({"width": 1170, "height": 780})
    assert page.locator("#apply").is_disabled()
    assert "unavailable" in page.locator("#liveMsg").inner_text()
    send(12.3, 1, 33, 3)
    assert state()[0] != "WARNING"
    send(12.4, 1, 3, -1, latched=2)
    assert state()[0] != "WARNING"
    send(12.5, 1, 3, -1, latched="legacy")
    assert state()[0] != "WARNING"
    send(12.6, 1, 3, -1)
    assert state()[2] == ["an3"]
    # A silent link must not leave a current request on an output.
    page.clock.fast_forward(1001)
    assert page.locator("body").get_attribute("data-alert") == "held"
    assert not focused("alarm") and page.locator("#t1").inner_text() == "HELD"
    assert page.locator("#apply").is_disabled()

    send(13, 0, 2, 3)
    page.clock.fast_forward(800)
    send(13.1, 0, 2, 3)
    page.clock.fast_forward(800)
    page.evaluate("feed('A,ok'); feed('broken,row')")
    page.clock.fast_forward(199)
    assert state()[0] == "NOMINAL" and page.locator("#apply").is_enabled()
    page.clock.fast_forward(2)
    assert state()[0] == "WAITING"
    assert page.locator("#link").inner_text() == "DATA HELD"
    assert "timeout" in page.locator("#liveMsg").inner_text()
    assert page.locator("#apply").is_disabled()
    assert not page.locator("#pbody :enabled").count()
    page.evaluate("feed('A,ok'); feed('broken,row')")
    assert state()[0] == "WAITING" and page.locator("#apply").is_disabled()

    send(14, 0, 2, 3, armed=1)
    assert state()[0] == "NOMINAL" and page.locator("#apply").is_disabled()
    send(14.1, 0, 2, 3)
    assert page.locator("#apply").is_enabled()
    page.click("#mDemo")
    page.clock.fast_forward(1100)
    assert page.locator("#link").inner_text() == "REPLAY"
    page.click("#mLive")
    send(15, 0, 2, 3)
    page.evaluate("disconnect()")
    page.wait_for_function("!document.querySelector('#connect').disabled")
    page.clock.fast_forward(1100)
    assert page.locator("#link").inner_text() == "NO DATA"
    assert page.locator("#apply").is_disabled()
    assert "closed" in page.locator("#liveMsg").inner_text()
    page.click("#mDemo")
    assert "undefined" not in page.locator("body").inner_text()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        check(browser.new_page(viewport={"width": 1410, "height": 860}))
        browser.close()
    print("Seven replays and simulated serial input passed.")
