"""Build alf-deep-dive.html, four printable PDFs and a zip of the runnable code.

Usage (from the repository folder):
    python _tools/build_alf_deep_dive.py          # page + expanded markdown + code zip
    python _tools/build_alf_deep_dive.py --pdf    # also the four PDFs (needs playwright + pypdf)

Sources:  _tools/alf_deep/src/*.md  (a line "<!-- code: name.py -->" pulls in _tools/alf_deep/code/name.py)
          _tools/alf_deep/code/     (the tested examples; run them before rebuilding)
Outputs:  alf-deep-dive.html, downloads/ALF_Deep_Dive_*.pdf, downloads/alf_deep_dive_code.zip,
          _tools/alf_deep/expanded/*.md (the guides with the code inlined, for notes and the project docs)
The page template (CSS, sidebar, filter script, Home button) is copied from study-guide.html, like the other pages.
"""
import html
import re
import sys
import zipfile
from pathlib import Path

import markdown

SITE = Path(__file__).resolve().parent.parent
BASE = SITE / "_tools" / "alf_deep"
GUIDES = [("ALF_Deep_Dive_1_Models.md", "p1"),
          ("ALF_Deep_Dive_2_MLOps.md", "p2"),
          ("ALF_Deep_Dive_3_FastAPI.md", "p3"),
          ("ALF_Deep_Dive_4_MLOps_and_FastAPI_General.md", "p4")]

INTRO = """# ALF deep dive: models, MLOps and FastAPI

The detailed companion to the four-page brief. Four parts, each readable on its own:

| Part | What it covers |
|---|---|
| **1 · The models** | EKF–DBN piece by piece (RBM pretraining, the EKF update, the genetic algorithm), the forecasting library and where random forests fit, the STL + SPC branch, the event rules, the physics, the results |
| **2 · MLOps in ALF** | Every component: data contracts, cleaning, features, the training pipeline, three speeds of model updating, the catalogue, SAGA orchestration, Kubernetes on Azure, DEV/QA/PROD, monitoring, evaluation, maturity |
| **3 · FastAPI in ALF** | Every FastAPI component mapped to an ALF need, the endpoint map, a runnable service with seven tests, deployment with probes |
| **4 · MLOps + FastAPI in general** | What MLOps is made of, maturity levels, testing, serving patterns, drift, FastAPI for ML, three ways to combine them (tested with MLflow), the PhysicsX bridge |

Tags used throughout: 📄 published · ✅ confirmed by me · 🛠️ my design or teaching example · ✏️ check before saying it.
"""

EXTRA_CSS = """
main blockquote { border-left:3px solid var(--accent); margin:12px 0; padding:4px 14px; background:var(--card);
                  border-radius:0 8px 8px 0; }
main pre, main pre code { white-space:pre-wrap; overflow-wrap:anywhere; }
.downloads a { display:inline-block; margin:4px 10px 4px 0; padding:6px 12px; border:1px solid var(--line);
               border-radius:8px; background:var(--card); text-decoration:none; }
"""

PRINT_CSS = """
@page { size:A4; margin:12.5mm 15mm 12.5mm 15mm; }
body { font:10.1pt/1.4 "Segoe UI", system-ui, -apple-system, Helvetica, Arial, sans-serif; color:#111; margin:0; }
h1 { font-size:16pt; margin:0 0 4px; }  h2 { font-size:12.4pt; margin:14px 0 4px; color:#0b4a8f; }
h3 { font-size:10.8pt; margin:10px 0 3px; }  h2, h3 { break-after:avoid; }
p, li { margin:3px 0; }  ul, ol { margin:3px 0 3px 18px; padding:0; }
em { color:#444; }  code { font:8.6pt/1.3 "DejaVu Sans Mono", Consolas, monospace; background:#f2f4f7; padding:0 2px; }
pre { background:#f6f8fa; border:1px solid #dde3ea; border-radius:5px; padding:5px 7px; margin:5px 0;
      white-space:pre-wrap; }  pre code { background:none; padding:0; font-size:7.3pt; line-height:1.28; }
blockquote { border-left:3px solid #1f6fd0; margin:6px 0; padding:2px 10px; background:#f3f7fd; break-inside:avoid; }
table { border-collapse:collapse; width:100%; font-size:8.6pt; margin:5px 0; }
tr { break-inside:avoid; }  th, td { border:1px solid #d0d7de; padding:3px 5px; text-align:left; vertical-align:top; }
th { background:#eef2f6; }  a { color:#0b4a8f; overflow-wrap:anywhere; }
"""


def expand(text):
    """Replace each <!-- code: name.py --> line with the file's content in a fenced block."""
    def code(match):
        name = match.group(1)
        lang = "python" if name.endswith(".py") else ""
        body = (BASE / "code" / name).read_text(encoding="utf-8").rstrip("\n")
        return f"```{lang}\n{body}\n```"
    return re.sub(r"<!--\s*code:\s*([\w.]+)\s*-->", code, text)


def template_parts():
    page = (SITE / "study-guide.html").read_text(encoding="utf-8")
    css = page[page.index("<style>") + len("<style>"): page.index("</style>")]
    tail = page[page.index("<script>"):]
    return css, tail


def slug(text, prefix):
    text = html.unescape(re.sub(r"<[^>]+>", "", text)).lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    return prefix + "-" + re.sub(r"[\s_]+", "-", text).strip("-")


def render(md_text, prefix, toc):
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    body = re.sub(r"(<table>.*?</table>)", r'<div class="tw">\1</div>', body, flags=re.S)
    seen = set()

    def heading(match):
        level, inner = match.group(1), match.group(2)
        hid = slug(inner, prefix)
        while hid in seen:
            hid += "-x"
        seen.add(hid)
        if level in ("1", "2"):
            toc.append((f"h{level}", hid, re.sub(r"<[^>]+>", "", html.unescape(inner))))
        return f"<h{level} id='{hid}'>{inner}</h{level}>"
    return re.sub(r"<h([123])>(.*?)</h\1>", heading, body)


def build_page():
    css, tail = template_parts()
    toc = []
    sections = [render(INTRO, "intro", toc)]
    links = [f"<a href='downloads/{Path(s).stem}.pdf'>⬇ Part {i + 1} (PDF)</a>"
             for i, (s, _) in enumerate(GUIDES) if (SITE / "downloads" / f"{Path(s).stem}.pdf").exists()]
    links.append("<a href='downloads/alf_deep_dive_code.zip'>⬇ Runnable code (zip)</a>")
    sections.append("<p class='downloads'>" + " ".join(links) + "</p>")
    (BASE / "expanded").mkdir(exist_ok=True)
    for source, prefix in GUIDES:
        full = expand((BASE / "src" / source).read_text(encoding="utf-8"))
        (BASE / "expanded" / source).write_text(full, encoding="utf-8")
        sections.append(render(full, prefix, toc))
    aside = "".join(f"<a class='{lvl}' href='#{hid}'>{html.escape(text)}</a>" for lvl, hid, text in toc)
    page = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta name=\"robots\" content=\"noindex, nofollow\">"
            "<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>ALF deep dive: models, MLOps and FastAPI</title><style>" + css + EXTRA_CSS + "</style></head>\n"
            "<body><button class=\"menu\" id=\"menu\">Contents</button>\n<div class=\"layout\"><aside>"
            "<input id=\"filter\" type=\"search\" placeholder=\"Filter the contents…\" aria-label=\"Filter the contents\">\n"
            + aside + "</aside><main>" + "\n".join(sections) + "</main></div>" + tail)
    (SITE / "alf-deep-dive.html").write_text(page, encoding="utf-8")
    print(f"alf-deep-dive.html: {len(page) / 1e3:.0f} kB, {sum(1 for t in toc if t[0] == 'h2')} sections")


def build_code_zip():
    out = SITE / "downloads" / "alf_deep_dive_code.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((BASE / "code").iterdir()):
            if f.is_file() and f.suffix in (".py", ".txt", ".md"):
                z.write(f, f"alf_deep_dive_code/{f.name}")
    print(f"{out.name}: {out.stat().st_size / 1e3:.0f} kB")


def build_pdfs():
    from playwright.sync_api import sync_playwright
    from pypdf import PdfReader
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for source, _ in GUIDES:
            body = markdown.markdown(expand((BASE / "src" / source).read_text(encoding="utf-8")),
                                     extensions=["tables", "fenced_code", "sane_lists"])
            page = browser.new_page()
            page.set_content("<!DOCTYPE html><html><head><meta charset='utf-8'><style>" + PRINT_CSS
                             + "</style></head><body>" + body + "</body></html>")
            out = SITE / "downloads" / f"{Path(source).stem}.pdf"
            page.pdf(path=str(out), format="A4", print_background=True, prefer_css_page_size=True)
            page.close()
            print(f"{out.name}: {len(PdfReader(str(out)).pages)} pages")
        browser.close()


if __name__ == "__main__":
    if "--pdf" in sys.argv:
        build_pdfs()
    build_code_zip()
    build_page()
