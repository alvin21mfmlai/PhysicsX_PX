"""Build alf-brief.html: the two four-page guides on ALF (MLOps, and FastAPI), in the portal's page template.

Usage (from the repository folder):   python _tools/build_alf_brief.py
Sources: _tools/alf_brief/ALF_MLOps_in_four_pages.md and ALF_FastAPI_in_four_pages.md (edit these, then rebuild).
The page template (CSS, sidebar, filter script, Home button) is copied from study-guide.html, like the other pages.
Needs: pip install markdown
"""
import html
import re
from pathlib import Path

import markdown

SITE = Path(__file__).resolve().parent.parent
SOURCES = SITE / "_tools" / "alf_brief"
GUIDES = [("ALF_MLOps_in_four_pages.md", "mlops", "ALF_MLOps_in_four_pages.pdf"),
          ("ALF_FastAPI_in_four_pages.md", "fastapi", "ALF_FastAPI_in_four_pages.pdf")]

EXTRA_CSS = """
main blockquote { border-left:3px solid var(--accent); margin:12px 0; padding:4px 14px; background:var(--card);
                  border-radius:0 8px 8px 0; }
main pre, main pre code { white-space:pre-wrap; overflow-wrap:anywhere; }
.lead { color:var(--muted); font-style:italic; }
.downloads a { display:inline-block; margin:4px 10px 4px 0; padding:6px 12px; border:1px solid var(--line);
               border-radius:8px; background:var(--card); text-decoration:none; }
"""

INTRO = """# ALF in four pages: MLOps and FastAPI

Two short guides on my ALF work, written to be read in ten minutes each and said out loud naturally. Each one
focuses on the machine learning that answers the problem (forecasting normal behaviour, turning residuals into
events, localising with the hydraulic model) and on the engineering that puts it into production.

- **Part 1 · MLOps**: the problem and the ML formulation, the production pipeline, monitoring and retraining,
  honest evaluation, deployment and release.
- **Part 2 · FastAPI**: where the API sits, the endpoints mapped to the ML steps, the design decisions, deployment.

Each part ends with a one-minute spoken answer, likely follow-up questions and a bridge to PhysicsX.
"""


def template_parts():
    """CSS and the closing script (Home button, sidebar filter) from the existing study-guide page."""
    page = (SITE / "study-guide.html").read_text(encoding="utf-8")
    css = page[page.index("<style>") + len("<style>"): page.index("</style>")]
    tail = page[page.index("<script>"):]
    return css, tail


def slug(text, prefix):
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return prefix + "-" + re.sub(r"[\s_]+", "-", text).strip("-")


def render(markdown_text, prefix, toc):
    """Markdown -> HTML with ids on h1/h2/h3; h1 and h2 go into the sidebar."""
    body = markdown.markdown(markdown_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = re.sub(r"(<table>.*?</table>)", r'<div class="tw">\1</div>', body, flags=re.S)

    def heading(match):
        level, inner = match.group(1), match.group(2)
        hid = slug(inner, prefix)
        if level in ("1", "2"):
            toc.append((f"h{level}", hid, re.sub(r"<[^>]+>", "", html.unescape(inner))))
        return f"<h{level} id='{hid}'>{inner}</h{level}>"
    return re.sub(r"<h([123])>(.*?)</h\1>", heading, body)


def main():
    css, tail = template_parts()
    toc = []
    sections = [render(INTRO, "intro", toc)]
    links = []
    for source, prefix, pdf in GUIDES:
        if (SITE / "downloads" / pdf).exists():
            links.append(f"<a href='downloads/{pdf}'>⬇ {pdf}</a>")
    if links:
        sections.append("<p class='downloads'>Printable versions: " + " ".join(links) + "</p>")
    for source, prefix, pdf in GUIDES:
        text = (SOURCES / source).read_text(encoding="utf-8")
        sections.append(render(text, prefix, toc))  # the template draws a line above each h1
    aside = "".join(f"<a class='{level}' href='#{hid}'>{html.escape(text)}</a>" for level, hid, text in toc)
    page = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta name=\"robots\" content=\"noindex, nofollow\">"
            "<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>ALF in four pages: MLOps and FastAPI</title><style>" + css + EXTRA_CSS + "</style></head>\n"
            "<body><button class=\"menu\" id=\"menu\">Contents</button>\n<div class=\"layout\"><aside>"
            "<input id=\"filter\" type=\"search\" placeholder=\"Filter the contents…\" aria-label=\"Filter the contents\">\n"
            + aside + "</aside><main>" + "\n".join(sections) + "</main></div>" + tail)
    (SITE / "alf-brief.html").write_text(page, encoding="utf-8")
    print(f"alf-brief.html: {len(page) / 1e3:.0f} kB, {sum(1 for t in toc if t[0] == 'h2')} sections")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------------------------------------------
# Printable PDFs (optional):   python _tools/build_alf_brief.py --pdf
# Needs: pip install playwright pypdf && python -m playwright install chromium
# Each guide is printed on A4 on its own, then the page is rebuilt so its download links appear.
# ---------------------------------------------------------------------------------------------------------------
PRINT_CSS = """
@page { size:A4; margin:15mm 16mm 15mm 16mm; }
body { font:10.4pt/1.42 "Segoe UI", system-ui, -apple-system, Helvetica, Arial, sans-serif; color:#111; margin:0; }
h1 { font-size:16pt; margin:0 0 4px; }  h2 { font-size:12.2pt; margin:13px 0 4px; color:#0b4a8f; }
p, li { margin:3px 0; }  ul { margin:3px 0 3px 18px; padding:0; }
em { color:#444; }  code { font:8.9pt/1.3 Consolas, "DejaVu Sans Mono", monospace; background:#f2f4f7; padding:0 2px; }
pre { background:#f6f8fa; border:1px solid #dde3ea; border-radius:5px; padding:6px 8px; margin:5px 0;
      white-space:pre-wrap; break-inside:avoid; }  pre code { background:none; padding:0; font-size:8.3pt; }
blockquote { border-left:3px solid #1f6fd0; margin:6px 0; padding:2px 10px; background:#f3f7fd; break-inside:avoid; }
table { border-collapse:collapse; width:100%; font-size:9pt; margin:5px 0; break-inside:avoid; }
th, td { border:1px solid #d0d7de; padding:3px 5px; text-align:left; vertical-align:top; }  th { background:#eef2f6; }
h2 { break-after:avoid; }
"""


def build_pdfs():
    from playwright.sync_api import sync_playwright
    from pypdf import PdfReader
    (SITE / "downloads").mkdir(exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for source, prefix, pdf in GUIDES:
            body = markdown.markdown((SOURCES / source).read_text(encoding="utf-8"),
                                     extensions=["tables", "fenced_code", "sane_lists"])
            page = browser.new_page()
            page.set_content("<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + PRINT_CSS
                             + "</style></head><body>" + body + "</body></html>")
            out = SITE / "downloads" / pdf
            page.pdf(path=str(out), format="A4", print_background=True, prefer_css_page_size=True)
            page.close()
            print(f"{pdf}: {len(PdfReader(str(out)).pages)} pages")
        browser.close()


if __name__ == "__main__" and "--pdf" in __import__("sys").argv:
    build_pdfs()
    main()
