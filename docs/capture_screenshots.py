import argparse
import io
import json
import os
import urllib.request

from PIL import Image
from playwright.sync_api import sync_playwright

CHROME_ARGS = ["--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
               "--ignore-gpu-blocklist"]
SIMS = {  # key: (geometry name prefix, simulation name prefix)
    "cr1": ("Coupled rooms, door open 30.4°", "BRAS measurement positions"),
    "cr2": ("Seminar room (BRAS CR2)", "BRAS measurement positions"),
    "cr3": ("Chamber music hall (BRAS CR3)", "BRAS measurement positions"),
    "cr4": ("Auditorium (BRAS CR4)", "BRAS measurement positions"),
    "paris": ("Réaumur Street", "Walk to Sébastopol Boulevard"),
    "meeting": ("Meeting room", "Talk at the table"),
}
# screenshot -> the example simulations it needs
NEEDS = {"example-paris": ["paris"], "editor-bras": ["cr4"], "sources-bras": ["cr3"],
         "example-bras": ["cr1"], "materials-tab": ["cr2"], "material-library": ["cr2"],
         "settings-tab": ["cr2"], "model-check": ["cr2"], "results-model": ["cr2"],
         "results-report": ["cr2"], "results-grid-map": ["cr2"], "results-reflections": ["cr2"],
         "auralizer": ["cr2"], "animated-render": ["paris"], "points-import": ["meeting"]}
SHOTS = ["app-home", "tour", "help-menu", "points-import"] + [
    k for k in NEEDS if k != "points-import"]
TOUR_KEY = "auralis.tour"          # the app's localStorage key: set once the tour was seen
IMPORT_SAMPLE = ("x, y, z, name, group\n1.5, 1.2, 1.2, Seat 1, Left side\n"
                 "1.5, 3.3, 1.2, Seat 2, Right side\n4.5, 1.2, 1.2, Seat 3, Left side\n"
                 "4.5, 3.3, 1.2, Seat 4, Right side")
PNG_SHOTS = {"app-home", "results-report", "tour", "help-menu", "points-import"}


def find_simulations(url, keys):
    """Map each key of `keys` to the id of the first simulation whose geometry and simulation
    names start with the prefixes of SIMS."""
    with urllib.request.urlopen(url + "/api/projects") as r:
        projects = json.load(r)
    found = {}
    for p in projects:
        for s in p["spaces"]:
            for g in s["geometries"]:
                for m in g["simulations"]:
                    for key in keys:
                        gname, mname = SIMS[key]
                        if key not in found and g["name"].startswith(gname) and \
                                m["name"].startswith(mname):
                            found[key] = m["id"]
    missing = sorted(set(keys) - set(found))
    if missing:
        raise SystemExit("simulations not found in the store: %s" % ", ".join(missing))
    return found


class Shooter:
    """Drives one browser page through the app and saves compressed screenshots."""

    def __init__(self, page, url, sims, out):
        self.pg, self.url, self.sims, self.out = page, url, sims, out

    def go(self, route, key=None, wait=9000):
        self.pg.goto(self.url + ("/#/%s/%s" % (route, self.sims[key]) if key else "/#/"))
        self.pg.wait_for_timeout(wait)

    def button(self, text, exact=True):
        self.pg.get_by_role("button", name=text, exact=exact).first.click()
        self.pg.wait_for_timeout(800)

    def tab(self, text):
        self.pg.locator("button", has_text=text).first.click()
        self.pg.wait_for_timeout(1200)

    def view(self, text, wait=6000):
        self.pg.get_by_role("radio", name=text, exact=True).first.click()
        self.pg.wait_for_timeout(wait)

    def zoom(self, x, y, steps, dy=-240):
        self.pg.mouse.move(x, y)
        for _ in range(steps):
            self.pg.mouse.wheel(0, dy)
            self.pg.wait_for_timeout(120)
        self.pg.wait_for_timeout(1500)

    def pan(self, x, y, dx, dy, steps=10):
        self.pg.mouse.move(x, y)
        self.pg.mouse.down(button="right")
        for k in range(1, steps + 1):
            self.pg.mouse.move(x + dx * k / steps, y + dy * k / steps)
            self.pg.wait_for_timeout(40)
        self.pg.mouse.up(button="right")
        self.pg.wait_for_timeout(800)

    def shot(self, name):
        img = Image.open(io.BytesIO(self.pg.screenshot())).convert("RGB")
        if name in PNG_SHOTS:
            path = os.path.join(self.out, name + ".png")
            img.save(path, optimize=True)
        else:
            path = os.path.join(self.out, name + ".jpg")
            img.save(path, quality=90, subsampling=0, optimize=True)
        print("%-24s %4d kB" % (name, os.path.getsize(path) // 1024))


def capture(s, only):
    """Take the screenshots of `only` (every one used in the documentation by default)."""
    def want(*names):
        return any(n in only for n in names)

    if want("app-home"):
        s.go("", wait=3000)
        s.shot("app-home")

    if want("tour"):
        # a first visit: the tour starts by itself on the home page
        s.pg.evaluate("k => localStorage.removeItem(k)", TOUR_KEY)
        s.pg.reload()
        s.pg.wait_for_timeout(7000)
        s.shot("tour")
        s.pg.keyboard.press("Escape")
        s.pg.evaluate("k => localStorage.setItem(k, 'done')", TOUR_KEY)
        s.pg.wait_for_timeout(500)

    if want("help-menu"):
        s.go("", wait=3000)
        s.pg.locator(".help-menu button").first.click()
        s.pg.wait_for_timeout(600)
        s.shot("help-menu")
        s.pg.keyboard.press("Escape")

    if want("points-import"):
        s.go("editor", "meeting", 9000)
        s.tab("Receivers")
        s.button("Import…")
        s.pg.locator(".modal textarea, textarea").last.fill(IMPORT_SAMPLE)
        s.pg.wait_for_timeout(1000)
        s.shot("points-import")

    if want("example-paris"):
        s.go("editor", "paris", 14000)
        s.tab("Sources")
        s.shot("example-paris")

    if want("editor-bras"):
        s.go("editor", "cr4", 12000)
        s.button("Iso")
        s.shot("editor-bras")

    if want("sources-bras"):
        s.go("editor", "cr3", 12000)
        s.button("Iso")
        s.tab("Sources")
        s.shot("sources-bras")

    if want("example-bras"):
        s.go("editor", "cr1", 12000)
        s.button("Iso")
        s.shot("example-bras")

    if want("materials-tab", "material-library", "settings-tab", "model-check"):
        cr2_editor(s)
    if want("results-model", "results-report", "results-grid-map", "results-reflections"):
        s.go("results", "cr2")
        s.shot("results-model")
        s.view("Report")
        s.shot("results-report")
        s.view("Grid maps")
        s.shot("results-grid-map")
        s.view("Reflections")
        s.shot("results-reflections")
    if want("auralizer"):
        s.go("auralizer", "cr2", 7000)
        s.shot("auralizer")
    if want("animated-render"):
        s.go("auralizer", "paris")
        s.shot("animated-render")


def cr2_editor(s):
    """The editor shots of the BRAS seminar room."""
    s.go("editor", "cr2")
    s.button("Iso")
    s.zoom(740, 560, 3)
    s.shot("materials-tab")
    s.pg.locator("text=mat_CR2_plaster").first.click()
    s.pg.wait_for_timeout(600)
    s.button("Assign…", exact=False)
    s.pg.wait_for_timeout(2000)
    s.shot("material-library")
    s.pg.locator("button[aria-label='Close library']").first.click()
    s.pg.wait_for_timeout(800)
    s.tab("Settings")
    s.shot("settings-tab")
    s.pg.locator("button[aria-haspopup=menu]").first.click()
    s.pg.wait_for_timeout(500)
    s.pg.locator(".menu-list button", has_text="Geometry check").first.click()
    s.pg.wait_for_timeout(3000)
    s.shot("model-check")


def main():
    ap = argparse.ArgumentParser(
        description="Take the web app screenshots of the documentation. Needs a running "
                    "test server whose store holds the example project, with the BRAS CR2 "
                    "example run in the Default mode with the FABIAN head and a receiver grid. "
                    "Never point it at your own projects: it opens dialogs but saves nothing "
                    "on purpose.")
    ap.add_argument("--url", default="http://127.0.0.1:8766")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "images"))
    ap.add_argument("--chrome", default="/usr/bin/google-chrome")
    ap.add_argument("--only", nargs="+", choices=SHOTS, default=SHOTS, metavar="SHOT",
                    help="take only these screenshots (%s)" % ", ".join(SHOTS))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sims = find_simulations(a.url, sorted({k for n in a.only for k in NEEDS.get(n, [])}))
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=a.chrome, headless=False, args=CHROME_ARGS)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1.25)
        page.goto(a.url + "/#/")
        page.evaluate("k => localStorage.setItem(k, 'done')", TOUR_KEY)   # no tour on the shots
        capture(Shooter(page, a.url, sims, a.out), set(a.only))
        browser.close()


if __name__ == "__main__":
    main()
