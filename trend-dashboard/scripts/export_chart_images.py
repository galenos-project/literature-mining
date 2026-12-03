"""Export the home page's charts as static SVG images for embedding elsewhere.

The charts are rendered by the site itself: this script serves the app on a
local port, opens the home page in a headless browser, and has Plotly export
each chart in its default presentation (so the images always match the live
page, with no second copy of the chart code). Each image gets a title and a
source line, a white background, and a width of at most 1320px.

Output: static/exports/<name>.svg, served by the live site at
/static/exports/<name>.svg (listed in README.md). Run after every database
reload -- update_data_monthly.py does this automatically.

Requires Playwright (pip install playwright) and a browser for it: either
run `playwright install chromium` once, or have Google Chrome installed.

Usage:
    python scripts/export_chart_images.py [--site-url https://...]

--site-url (default: the GALENOS_PUBLIC_URL environment variable) is printed
in each image's source line so readers can find the live site.
"""
import argparse
import logging
import os
import sqlite3
import sys
import threading
from datetime import date
from urllib.parse import unquote

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BASE_DIR)

OUT_DIR = os.path.join(BASE_DIR, "static", "exports")
MAX_WIDTH = 1320
VIEWPORT_WIDTH = 1400  # wide enough for the desktop (side-by-side) layout
LOAD_ATTEMPTS = 3

# (file name, chart element id on the home page, image title, width in px,
# minimum chart height in px or None to keep the page's). The two bar charts
# are half-width panels on the page, so they're exported narrower to keep
# their proportions; the trend chart's legend takes much of its page height,
# so it's exported taller.
CHARTS = [
    ("topic-mentions-over-time", "trend-chart", "Monthly mentions of the 10 top trending topics", MAX_WIDTH, 620),
    ("top-trending-topics", "rank-bars", "Top 10 trending topics by trendiness score", 800, None),
    ("largest-topics", "size-bars", "10 largest topics by number of papers", 800, None),
    ("compare-topics", "compare-chart", None, MAX_WIDTH, None),  # title from the default topic shown
    ("topic-evidence-map", "evidence-map-chart", "Topic evidence map: trials and reviews vs pre-clinical work", MAX_WIDTH, None),
    ("study-types", "study-type-chart", "All papers by study type, published and grey literature", MAX_WIDTH, None),
]

# Runs in the page: re-lay out one rendered chart with a title/source header
# and white background, and return it as an SVG data URL.
EXPORT_JS = """
async ({id, title, subtitle, width, minHeight}) => {
  const gd = document.getElementById(id);
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  if (!title) {
    const chip = document.querySelector("#selected-topics-chips a");
    title = "Monthly mentions, actual vs predicted: " + (chip ? chip.textContent.replace(/^\\u25B2 /, "") : "");
  }
  const HEADER = 74;
  const layout = JSON.parse(JSON.stringify(gd.layout));
  const margin = Object.assign({}, gd._fullLayout.margin);
  margin.t += HEADER;
  margin.l = Math.max(margin.l, 20);
  margin.r = Math.max(margin.r, 20);
  const height = Math.max(gd._fullLayout.height, minHeight || 0) + HEADER;
  Object.assign(layout, {
    width, height, margin, autosize: false,
    paper_bgcolor: "#FFFFFF", plot_bgcolor: "#FFFFFF",
    title: {
      text: "<b>" + esc(title) + "</b><br><span style=\\"font-size:12px;color:#6B7280\\">" + esc(subtitle) + "</span>",
      x: 0, xref: "container", xanchor: "left", y: 1, yref: "container", yanchor: "top",
      pad: { t: 18, l: 20 },
      font: { family: "Georgia, serif", size: 19, color: "#1B2233" },
    },
  });
  return Plotly.toImage({ data: gd.data, layout }, { format: "svg", width, height });
}
"""

# True once every chart has been drawn (the trend and compare charts fetch
# their data after page load).
READY_JS = """
(ids) => typeof Plotly !== "undefined" && ids.every((id) => {
  const gd = document.getElementById(id);
  return gd && gd._fullLayout && gd.data && gd.data.length > 0;
})
"""


def last_data_month(db_path):
    """'October 2026' for the latest complete month in the database."""
    with sqlite3.connect(db_path) as conn:
        month = conn.execute("SELECT MAX(month) FROM monthly_counts").fetchone()[0]
    if not month:
        return None
    y, m = (int(x) for x in month[:7].split("-"))
    return date(y, m, 1).strftime("%B %Y")


def serve_app():
    """Start the dashboard on a free local port in a background thread."""
    from werkzeug.serving import make_server
    from app import create_app

    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # no per-request lines

    server = make_server("127.0.0.1", 0, create_app(), threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_port}/"


def launch_browser(playwright):
    """Playwright's own Chromium if installed, else the system Chrome."""
    try:
        return playwright.chromium.launch()
    except Exception as first_error:
        try:
            return playwright.chromium.launch(channel="chrome")
        except Exception:
            raise SystemExit(
                "No browser for Playwright. Run `playwright install chromium` "
                f"(or install Google Chrome).\n{first_error}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--site-url", default=os.environ.get("GALENOS_PUBLIC_URL", ""),
                        help="live site URL for the images' source line (default: $GALENOS_PUBLIC_URL)")
    args = parser.parse_args()

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise SystemExit("Playwright is required: pip install playwright && playwright install chromium")
    from config import Config

    month = last_data_month(Config.DATABASE_PATH)
    subtitle = " · ".join(
        part for part in [
            "GALENOS Trends in the Mental Health Literature",
            f"data to {month}" if month else None,
            args.site_url.strip() or None,
        ] if part
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    server, url = serve_app()
    try:
        with sync_playwright() as p:
            browser = launch_browser(p)
            page = browser.new_page(viewport={"width": VIEWPORT_WIDTH, "height": 1200})
            # The page loads Plotly and fonts from CDNs, which are
            # occasionally slow: retry a couple of times before giving up.
            for attempt in range(1, LOAD_ATTEMPTS + 1):
                try:
                    page.goto(url, wait_until="load", timeout=60_000)
                    page.wait_for_function(READY_JS, arg=[c[1] for c in CHARTS], timeout=60_000)
                    break
                except Exception as error:
                    if attempt == LOAD_ATTEMPTS:
                        raise
                    print(f"  page load attempt {attempt} failed ({type(error).__name__}); retrying")
            for name, element_id, title, width, min_height in CHARTS:
                data_url = page.evaluate(EXPORT_JS, {
                    "id": element_id, "title": title, "subtitle": subtitle,
                    "width": min(width, MAX_WIDTH), "minHeight": min_height,
                })
                svg = unquote(data_url.split(",", 1)[1])
                path = os.path.join(OUT_DIR, f"{name}.svg")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(svg)
                print(f"  wrote static/exports/{name}.svg ({len(svg) // 1024} KB)")
            browser.close()
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
