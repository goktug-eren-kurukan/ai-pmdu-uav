"""Optional browser checks. Run with Playwright and Chrome, without a serial device."""
from pathlib import Path

from playwright.sync_api import sync_playwright

UI = Path(__file__).resolve().parents[2] / "ui"
SERIAL = """
Object.defineProperty(navigator, 'serial', {value: {
    requestPort: async () => ({
        open: async () => {},
        writable: new WritableStream(),
        readable: new ReadableStream({
            start(c) { window.feed = t => c.enqueue(new TextEncoder().encode(t+"\\n")); }
        })
    })
}})
"""


def check(page):
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.route("https://**/*", lambda route: route.abort())
    page.add_init_script(SERIAL)
    page.goto((UI / "index.html").as_uri())
    page.click("#play")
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

    for i, flight in enumerate(flights):
        row = next((r for r in flight["rec"] if r[17]), flight["rec"][0])
        seek(i, row[0])
        title, _, lights = state()
        assert (title == "WARNING") == bool(row[17])
        assert lights == (["an" + str(row[18])] if row[17] else [])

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

    def send(t, alarm, group, rule, latched=None):
        row = flights[0]["rec"][0].copy()
        row[0] = t
        row[17:22] = [alarm, group, rule, 0, alarm if latched is None else latched]
        line = ",".join(str(x if x is not None else 0) for x in row[:-1] + row[-1])
        page.evaluate("t => feed(t)", line)

    send(0, 1, 7, 10)
    assert "camera" in state()[1]
    send(0.1, 1, -1, -2)
    assert not state()[2] and "uncertain" in state()[1]
    assert "ISOLATE" not in page.locator("#t4").inner_text()
    send(0.2, 1, 2, -2)
    assert state()[2] == ["an2"] and "recent evidence" in state()[1]
    send(0.3, 0, 3, 3, latched=1)
    assert "Last warning" in state()[1] and state()[2] == ["an2"]
    send(10.4, 0, 2, 3, latched=0)
    assert state()[0] != "WARNING"
    page.evaluate("feed('T,missing')")
    page.set_viewport_size({"width": 1170, "height": 780})
    assert page.locator("#apply").is_disabled()
    assert "unavailable" in page.locator("#liveMsg").inner_text()
    send(10.5, 1, 33, 3)
    assert state()[0] != "WARNING"
    send(10.6, 1, 3, -1)
    assert state()[2] == ["an3"]
    page.click("#mDemo")
    assert "undefined" not in page.locator("body").inner_text()
    assert not errors, errors


if __name__ == "__main__":
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        check(browser.new_page(viewport={"width": 1410, "height": 860}))
        browser.close()
    print("Seven replays and simulated serial input passed.")
