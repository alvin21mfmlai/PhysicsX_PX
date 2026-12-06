"""Build the portal pages for the wing-mesh exercise pack, in the same template as study-guide.html.

Usage: python build_portal_pages.py <notebook_folder> <portal_repo_folder> [<pipeline_project_folder>]
Writes: wing-exercises.html, img/wing/*.png (diagrams from the notebooks' study guides), and, when the pipeline
project is given, alf-wing-pipeline.html (from its docs/GUIDE.md), img/alf/*.png and
downloads/px_alf_wing_pipeline.zip.
The page template (CSS, sidebar, filter script, Home button) is copied from the repo's study-guide.html,
so the new page looks exactly like the existing ones.
"""
import base64
import html
import re
import sys
from pathlib import Path

import markdown
import nbformat

NB_DIR = Path(sys.argv[1])
SITE = Path(sys.argv[2])
IMG_DIR = SITE / "img" / "wing"
IMG_DIR.mkdir(parents=True, exist_ok=True)

EXTRA_CSS = """
main img { display:block; max-width:100%; height:auto; margin:12px 0; border:1px solid var(--line); border-radius:8px;
           background:#ffffff; padding:6px; }
details { border:1px solid var(--line); border-radius:8px; padding:6px 12px; margin:8px 0; background:var(--card); }
details > summary { cursor:pointer; font-weight:600; }
details[open] > summary { margin-bottom:6px; }
.lead { color:var(--muted); font-style:italic; }
.tag { display:inline-block; font-size:0.78rem; padding:1px 8px; border-radius:999px; border:1px solid var(--line);
       color:var(--muted); margin-left:6px; vertical-align:middle; }
.say { border-left:3px solid var(--accent); padding:4px 12px; margin:8px 0; }
.say .from { color:var(--muted); font-size:0.85rem; }
"""


def template_parts():
    """Head CSS and closing script from the existing study-guide page."""
    s = (SITE / "study-guide.html").read_text(encoding="utf-8")
    css = s[s.index("<style>") + len("<style>"): s.index("</style>")]
    tail = s[s.index("<script>"):]
    return css, tail


def slug(text, prefix=""):
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).lower()
    text = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    text = re.sub(r"[\s_]+", "-", text).strip("-")
    return (prefix + "-" + text) if prefix else text


def ensure_list_breaks(text):
    """Notebook markdown often starts a list straight after a line of text; python-markdown needs a blank line."""
    out, prev = [], ""
    for line in text.split("\n"):
        is_item = bool(re.match(r"^(\d+\.|[-*]) ", line))
        prev_item = bool(re.match(r"^(\d+\.|[-*]) ", prev)) or prev.startswith("   ") or prev.startswith("  ")
        if is_item and prev.strip() and not prev_item and not prev.startswith("|"):
            out.append("")
        out.append(line)
        prev = line
    return "\n".join(out)


def md_to_html(text):
    return markdown.markdown(ensure_list_breaks(text), extensions=["tables", "fenced_code", "sane_lists"])


def wrap_tables(h):
    return re.sub(r"(<table>.*?</table>)", r'<div class="tw">\1</div>', h, flags=re.S)


def strip_hashes(source):
    """Notebook markdown -> plain markdown with headings demoted by one level relative to the page."""
    return source


def save_attachments(cell):
    names = []
    for name, data in (cell.get("attachments") or {}).items():
        if "image/png" in data:
            (IMG_DIR / name).write_bytes(base64.b64decode(data["image/png"]))
            names.append(name)
    return names


def fix_images(text):
    return re.sub(r"!\[([^\]]*)\]\(attachment:([^)]+)\)", lambda m: f"![{m.group(1)}](img/wing/{m.group(2)})", text)


def split_parts(nb):
    """Return indices of the Part A / B / C marker cells."""
    marks = {}
    for i, c in enumerate(nb.cells):
        if c.cell_type != "markdown":
            continue
        if "# Part A" in c.source:
            marks["A"] = i
        if "# Part B" in c.source:
            marks["B"] = i
        if "# Part C" in c.source:
            marks["C"] = i
    return marks


def without_first_table(text):
    """Drop the heading and the first table (the 'Part / What's in it / What you do' table) of the How-to-use cell."""
    lines = text.split("\n")
    out, in_table, table_done = [], False, False
    for line in lines:
        if line.startswith("## How to use"):
            continue
        if not table_done and line.startswith("|"):
            in_table = True
            continue
        if in_table and not line.startswith("|"):
            in_table, table_done = False, True
        out.append(line)
    return "\n".join(out).strip()


def checks_table(nb, start, stop):
    rows = []
    for c in nb.cells[start:stop]:
        if c.cell_type != "markdown":
            continue
        first = c.source.split("\n")[0].strip()
        if not re.match(r"^(\d+\.|\d+–\d+ min)", first):
            continue
        m = re.search(r"\*\*Check:\*\*(.*?)(?=\n\n|\Z)", c.source, flags=re.S)
        if m:
            check = " ".join(m.group(1).split())
            rows.append((first, check))
    if not rows:
        return ""
    md = "| Step | What you should see |\n|---|---|\n"
    for step, check in rows:
        md += f"| {step} | {check.replace('|', '&#124;')} |\n"
    return md


def say_boxes(nb, start):
    boxes, section = [], ""
    for c in nb.cells[start:]:
        if c.cell_type != "markdown":
            continue
        first = c.source.split("\n")[0].strip()
        if re.match(r"^(##\s*)?S\d+", first):
            section = re.sub(r"^#+\s*", "", first)
        if c.source.lstrip().startswith("**Say:**"):
            boxes.append((section, c.source.strip()))
    return boxes


def heading_ids(body_html, prefix, toc):
    """Give h2/h3 ids with a per-notebook prefix; add h2s to the sidebar."""
    def repl(m):
        level, inner = m.group(1), m.group(2)
        hid = slug(inner, prefix)
        if level == "2":
            toc.append(("h2", hid, re.sub(r"<[^>]+>", "", inner)))
        return f"<h{level} id='{hid}'>{inner}</h{level}>"
    return re.sub(r"<h([23])>(.*?)</h\1>", repl, body_html)


# ----------------------------------------------------------------------------------------------------------
def say_lines(cell):
    """The full '# Say: ...' comment block at the top of a code cell (continuation lines included)."""
    out, on = [], False
    for line in cell.source.split("\n"):
        t = line.strip()
        if t.startswith("# Say"):
            on = True
            out.append(t.split(":", 1)[1].strip())
        elif on and t.startswith("#") and not t.startswith("##"):
            out.append(t.lstrip("#").strip())
        else:
            on = False
    return " ".join(out).strip()


def stream_text(cell):
    return "".join(o.get("text", "") for o in cell.get("outputs", []) if o.output_type == "stream")


def output_images(cell):
    return [o["data"]["image/png"] for o in cell.get("outputs", []) if "data" in o and "image/png" in o.get("data", {})]


def notebook00_section(path):
    """Alvin's own 2D-A notebook: numbered sections, study-note cells with diagrams, Say lines in the code cells."""
    nb = nbformat.read(path, as_version=4)
    prefix = "e00"
    title = "Exercise 00 · 2D-A · Triangle (STL) wings → predict lift CL (your own notebook)"
    summary = nb.cells[0].source.strip().strip('"')
    parts = []

    # talk track: every numbered section with the Say lines of its code cells
    rows, section, says, results = [], None, [], {}
    for c in nb.cells:
        first = c.source.strip().split("\n")[0] if c.source.strip() else ""
        if c.cell_type == "markdown" and re.match(r"^\d+\. ", first):
            if section:
                rows.append((section, says))
            section, says = first, []
        elif c.cell_type == "code":
            line = say_lines(c)
            if line:
                says.append(line)
    rows.append((section, says))
    md = ("## Your 11-step workflow, with what you say at each step\n\nThe numbered sections of the notebook and the "
          "`# Say:` lines in their code cells: your talk track, in order.\n\n| Step | What you say |\n|---|---|\n")
    for sec, ss in rows:
        md += f"| {sec} | {' · '.join(chr(34) + x.strip(chr(34)) + chr(34) for x in ss) if ss else '—'} |\n"
    parts.append(md)

    # study notes: the detailed cells (big picture + V/E/F, then Checks 1-5 with their diagrams)
    check = 0
    detailed = [c for c in nb.cells if c.cell_type == "markdown" and "📘 Study notes: the 5 mesh checks" in c.source]
    start = nb.cells.index(detailed[0]) if detailed else None
    if start is not None:
        parts.append(nb.cells[start].source.strip().lstrip("-").strip())
        for c in nb.cells[start + 1:]:
            if c.cell_type != "markdown" or not c.source.strip().startswith("### Check"):
                break
            check += 1
            text = c.source.strip()
            for name, data in (c.get("attachments") or {}).items():
                if "image/png" in data:
                    new = f"e00_check{check}.png"
                    (IMG_DIR / new).write_bytes(base64.b64decode(data["image/png"]))
                    text = text.replace(f"attachment:{name}", f"img/wing/{new}")
            parts.append(text.replace("### Check", "## Check", 1))
    for c in nb.cells:
        if c.cell_type == "markdown" and c.source.strip().startswith("### Do the checks apply"):
            parts.append(c.source.strip().replace("###", "##", 1))
    short = [c for c in nb.cells if c.cell_type == "markdown" and c.source.strip().startswith("### Check 1")
             and "Check 2" in c.source]
    if short:
        parts.append(("DETAILS", "The five checks on one page", "Show the one-page quick review", short[0].source.strip()))

    # results, read from the notebook's own outputs
    qa = cv = cleaning = new = worst = ""
    corr_png = parity_png = None
    for c in nb.cells:
        if c.cell_type != "code":
            continue
        text = stream_text(c)
        if "edge use counts" in text:
            qa = text.strip()
        if "RMSE" in text and "MAE" in text and "R2" in text:
            cv = text.strip()
        if "after removing duplicates" in text:
            cleaning = text.strip()
        if "predicted CL at 5 deg" in text:
            new = text.strip()
        if "average_miss" in text:
            worst = text.strip()
        if "times the median" in text:
            results["units"] = text.strip()
        imgs = output_images(c)
        if imgs and "Correlation" in c.source:
            corr_png = imgs[0]
        elif imgs and "parity" in (say_lines(c) or "").lower():
            parity_png = imgs[0]
    md = "## Results in your notebook\n\n"
    if qa:
        md += "**Mesh checks on one wing:**\n\n```text\n" + qa + "\n```\n\n"
    if results.get("units"):
        md += "**The millimetre wing, caught by comparing spans:**\n\n```text\n" + results["units"] + "\n```\n\n"
    if cleaning:
        md += "**Cleaning the cases table:**\n\n```text\n" + cleaning + "\n```\n\n"
    if corr_png:
        (IMG_DIR / "e00_correlation.png").write_bytes(base64.b64decode(corr_png))
        md += "**Correlation of each input with CL:**\n\n![Correlation with CL](img/wing/e00_correlation.png)\n\n"
    if cv:
        md += "**Grouped cross-validation (5 folds by wing):**\n\n```text\n" + cv + "\n```\n\n"
    if parity_png:
        (IMG_DIR / "e00_parity.png").write_bytes(base64.b64decode(parity_png))
        md += "**Parity plot and errors against the inputs:**\n\n![Parity and errors](img/wing/e00_parity.png)\n\n"
    if worst:
        md += "**The hardest wings:**\n\n```text\n" + worst + "\n```\n\n"
    if new:
        md += "**The new wing:**\n\n```text\n" + new + "\n```\n"
    parts.append(md)
    parts.append(FIXES_00)
    return title, summary, parts, prefix


FIXES_00 = """## Two things to fix before the mock (found in review)

| What the notebook shows | Why it happens | The fix | Result after the fix (reviewed copy) |
|---|---|---|---|
| "linear (no helper)" and "linear + helper" score **exactly the same** (RMSE 0.0411) | the helper column `alpha_x_k` is never created, so `FEATURES` and `FEATURES_NO_HELPER` are the same list | in Section 8, add `alpha_x_k = radians(alpha_deg) × AR / (AR + 2)` and put it in `FEATURES` only | linear + helper becomes the best model: **RMSE ≈ 0.016** (R² ≈ 0.998) |
| `best = "random forest"` is typed by hand, although linear scored lower (0.0411 vs 0.0468) | the choice isn't read from the scores | `best = results_df.loc[results_df["RMSE"].idxmin(), "model"]` | the new wing comes out at **CL ≈ 0.580 at 5°** (true ≈ 0.595), instead of 0.520 |

**Say:** *"Two models giving identical scores is a clue, not a coincidence: it usually means they received the same
inputs. And I never type the winner by hand; I read it from the validation table, so the choice can't drift from the
evidence."*
"""


def notebook_section(path, number):
    nb = nbformat.read(path, as_version=4)
    marks = split_parts(nb)
    prefix = f"e{number}"
    title_cell = nb.cells[0].source.strip().split("\n")
    title = re.sub(r"^#\s*", "", title_cell[0]).replace("**", "")
    summary = " ".join(l.strip() for l in title_cell[1:] if l.strip())
    parts = []

    if number == "08":
        # how to use + how to answer
        parts.append("## How to use these questions\n\n" + without_first_table(nb.cells[1].source))
        parts.append(re.sub(r"^---\s*\n#\s*Part A · ", "## ", nb.cells[marks["A"]].source.strip()))
        # model answers as collapsible questions
        c_start = marks["C"]
        block, current = [], None
        for c in nb.cells[c_start + 1:]:
            if c.cell_type != "markdown":
                continue
            s = c.source.strip()
            if s.startswith("## Code quick-fires"):
                break
            if s.startswith("## "):
                if block:
                    parts.append(("RAW", current, block))
                current, block = s[3:], []
                continue
            m = re.match(r"\*\*(Q\d+\. .*?)\*\*\s*\n+(.*)", s, flags=re.S)
            if m:
                block.append((m.group(1), m.group(2)))
        if block:
            parts.append(("RAW", current, block))
        # code quick-fires: task + solution code
        tasks = []
        code_cells = [c for c in nb.cells[c_start:] if c.cell_type == "code"]
        sol_iter = iter(code_cells[1:])  # skip the imports cell
        for c in nb.cells[marks["B"]:c_start]:
            if c.cell_type == "markdown" and re.match(r"\*\*C\d", c.source.strip()):
                sol = next(sol_iter).source
                next(sol_iter)  # its check cell
                tasks.append((c.source.strip(), sol))
        parts.append(("CODE", "Code quick-fires (task, then a solution)", tasks))
        parts.append(nb.cells[-1].source.strip())
        return title, summary, parts, prefix

    if number == "07":
        parts.append(nb.cells[1].source.strip())
        parts.append(nb.cells[2].source.strip())
        talking = []
        for c in nb.cells[marks["C"] + 1:]:
            if c.cell_type == "markdown":
                talking.append(c.source.strip())
        parts.append(("DETAILS", "Worked-solution talking points", "Worked-solution talking points: open only after your timed attempt", "\n\n".join(talking)))
        return title, summary, parts, prefix

    # notebooks 01-06
    parts.append("## The brief, the questions to ask, and the plan\n\n" + without_first_table(nb.cells[1].source))
    for c in nb.cells[marks["A"] + 1: marks["B"]]:
        if c.cell_type == "markdown":
            save_attachments(c)
            parts.append(fix_images(c.source.strip()))
    table = checks_table(nb, marks["B"], marks["C"])
    if table:
        parts.append("## Checkpoints: what each step should show\n\nThe **Check** line of every task in Part B, in one table.\n\n" + table)
    boxes = say_boxes(nb, marks["C"])
    if boxes:
        parts.append(("SAY", f"The Say boxes from the worked solution ({len(boxes)})", boxes))
    for c in nb.cells[marks["C"]:]:
        if c.cell_type == "markdown" and "**Deployment in 20 seconds:**" in c.source:
            parts.append("## Deployment, the 60-second wrap-up, and follow-up questions\n\n" + c.source.strip())
    return title, summary, parts, prefix


def render_section(title, summary, parts, prefix, toc):
    h1_id = slug(title, prefix)
    toc.append(("h1", h1_id, title))
    out = [f"<h1 id='{h1_id}'>{html.escape(title)}</h1>", f"<p class='lead'>{html.escape(summary)}</p>"]
    for p in parts:
        if isinstance(p, str):
            out.append(heading_ids(wrap_tables(md_to_html(p)), prefix, toc))
            continue
        kind = p[0]
        if kind == "SAY":
            _, label, boxes = p
            hid = slug(label, prefix)
            toc.append(("h2", hid, label))
            inner = "".join(
                f"<div class='say'><div class='from'>{html.escape(sec)}</div>{md_to_html(text)}</div>" for sec, text in boxes)
            out.append(f"<h2 id='{hid}'>{html.escape(label)}</h2><details><summary>Show all Say boxes</summary>{inner}</details>")
        elif kind == "DETAILS":
            _, heading, label, text = p
            hid = slug(label, prefix)
            toc.append(("h2", hid, heading))
            body = wrap_tables(md_to_html(text))
            body = re.sub(r"<h([23])>(.*?)</h\1>", r"<h4>\2</h4>", body)
            out.append(f"<h2 id='{hid}'>{html.escape(heading)}</h2><details><summary>{html.escape(label)}</summary>{body}</details>")
        elif kind == "RAW":
            _, label, qa = p
            hid = slug(label, prefix)
            toc.append(("h2", hid, label))
            items = "".join(f"<details><summary>{md_to_html(q)[3:-4]}</summary>{md_to_html(a)}</details>" for q, a in qa)
            out.append(f"<h2 id='{hid}'>{html.escape(label)}</h2>{items}")
        elif kind == "CODE":
            _, label, tasks = p
            hid = slug(label, prefix)
            toc.append(("h2", hid, label))
            items = ""
            for task, sol in tasks:
                items += md_to_html(task)
                items += f"<details><summary>Solution</summary><pre><code>{html.escape(sol)}</code></pre></details>"
            out.append(f"<h2 id='{hid}'>{html.escape(label)}</h2>{items}")
    return "\n".join(out)


INTRO = """# Wing mesh exercises: the study guides (00–08)

*Built on 6 December 2026 from your own 2D-A notebook (00) and the eight exercise notebooks in
`PhysicsX_Wing_Mesh_Exercises.zip` (01–08). Each section below is that notebook's study guide: the brief and plan, the 📘 notes with their diagrams, the checkpoint numbers
for every task, the Say boxes from the worked solution, and the deployment answer, 60-second wrap-up and follow-up
questions. The code itself stays in the notebooks.*

| # | Notebook | Mesh or skill | What it trains |
|---|---|---|---|
| 00 | 2D-A triangles (your notebook) | Triangle surface from STL "soup", welded | The five mesh checks (edges, Euler, valence, bounding box, normals), shape features, the millimetre wing, cleaning and joining, grouped validation |
| 01 | 2D-B quads | Quad surface, structured 16 × 48 grid, VTK | Structured vs unstructured, quad checks, point ↔ cell, lift check, point-wise GBM vs PCA field model |
| 02 | 2D-C triangles | Free-form triangles, every wing a different size | Open seam (weld), inward normals (flip), mesh-independent point features, area weights, common grid and its floor |
| 03 | Mixed cells | Quads + triangles in one file, capped tip | Cell blocks, Euler 1, duplicate cells, enclosed-volume normals check, GP, conformal intervals, out-of-range flag |
| 04 | Volume mesh | Hexahedra + wedges around an aerofoil, VTU, Cp per cell | Cell volumes, face counting, finding the wall, lift from wall cells, a physics helper feature |
| 05 | Big mesh | 1M points, 2M triangles | Memory, vectorising, int64 edge keys, bincount, float32 vs float64, chunks, sampling for ML, KD-tree |
| 06 | FastAPI | STL wings (2D-A data) | Shared feature module, model card, FastAPI, TestClient, pytest, uvicorn, Docker, monitoring |
| 07 | Cold-start mock | npz geometry + pressure in Pa | A timed 60-minute mock with a self-scorecard |
| 08 | Quick-fire | — | 30 spoken questions with model answers, 8 code quick-fires with solutions |

## Key numbers to expect

| # | Lift check (mesh vs table) | Best validated model | Headline result |
|---|---|---|---|
| 00 | — (no pressure field in STL) | linear (CV RMSE 0.041 as is; ≈ 0.016 once the helper is added) | New wing CL 0.520 as is; ≈ 0.580 after the two fixes (true ≈ 0.595) |
| 01 | ≈ 0.002 | PCA + linear (CV CL MAE ≈ 0.014) | Test CL MAE ≈ 0.011 for both models |
| 02 | ≈ 0.002 (after weld + flip) | Common grid + PCA (CV CL MAE ≈ 0.014) | New wing CL ≈ 0.51 at 5° (true ≈ 0.53) |
| 03 | — (geometry only) | GP (CV RMSE ≈ 0.008) | ± 0.014 interval held; wing B flagged outside the range |
| 04 | ≈ 0.4% low (cell centres sit off the wall) | Linear + thin-aerofoil helper (CV RMSE ≈ 0.0015) | New aerofoil Cl ≈ 0.55 at 4° |
| 05 | 0.45838 (float64 and chunks) | — | ~100× (areas), ~50× (edges), ~1000× (KD-tree) faster |
| 06 | — | Linear + helper (CV RMSE ≈ 0.016) | New wing CL ≈ 0.58 at 5°; 7 tests pass |
| 07 | ≈ 0.002 | Linear + helper (CV RMSE ≈ 0.011) | 4 predictions within ± 0.02 |

## Five findings worth telling as stories

- **03:** the GP wins inside the training range; outside it, the linear model with the physics helper extrapolates
  best and the random forest goes flat. The best model inside the range is not always the best outside it.
- **04:** a plain linear model left an arch in its errors across the angles; a thin-aerofoil helper removed it and cut
  the error about 8×.
- **05:** uniform sampling beat area-weighted sampling, even on the area-weighted score, because the mesher crowds
  points where the pressure is hardest to learn. Sample for learning, score for the engineer.
- **06:** a model card that rounded the training range made a training wing look "outside the range". Store ranges at
  full precision.
- **07:** one new geometry is a little outside the training range on aspect ratio: give the number, with a flag.
"""


def page_html(title, css, tail, toc, sections):
    aside = "".join(f"<a class='{lvl}' href='#{hid}'>{html.escape(text)}</a>" for lvl, hid, text in toc)
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta name=\"robots\" content=\"noindex, nofollow\"><meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            f"<title>{html.escape(title)}</title><style>" + css + EXTRA_CSS + "</style></head>\n"
            "<body><button class=\"menu\" id=\"menu\">Contents</button>\n<div class=\"layout\"><aside>"
            "<input id=\"filter\" type=\"search\" placeholder=\"Filter the contents…\" aria-label=\"Filter the contents\">\n"
            + aside + "</aside><main>" + "\n".join(sections) + "</main></div>" + tail)


def pipeline_page(project, css, tail):
    import shutil
    import zipfile
    project = Path(project)
    (SITE / "img" / "alf").mkdir(parents=True, exist_ok=True)
    for png in (project / "docs" / "img").glob("*.png"):
        shutil.copy(png, SITE / "img" / "alf" / png.name)
    downloads = SITE / "downloads"
    downloads.mkdir(exist_ok=True)
    zip_path = downloads / "px_alf_wing_pipeline.zip"
    skip = {"workspace", "__pycache__", ".pytest_cache", ".ruff_cache"}
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(project.rglob("*")):
            rel = f.relative_to(project)
            if f.is_file() and not (set(rel.parts) & skip):
                z.write(f, Path("px_alf_wing_pipeline") / rel)
    text = (project / "docs" / "GUIDE.md").read_text()
    text = text.replace("](img/", "](img/alf/")
    first, rest = text.split("\n", 1)
    note = ("\n\n*The full project (code, data, tests, Kubernetes files) is here: "
            f"[px_alf_wing_pipeline.zip](downloads/px_alf_wing_pipeline.zip) ({zip_path.stat().st_size / 1e6:.1f} MB). "
            "Unzip it, then `pip install -r requirements.txt` and `pytest`.*\n")
    body = wrap_tables(md_to_html(first + note + rest))
    toc = []
    def h1(m):
        hid = slug(m.group(1))
        toc.append(("h1", hid, re.sub(r"<[^>]+>", "", m.group(1))))
        return f"<h1 id='{hid}'>{m.group(1)}</h1>"
    body = re.sub(r"<h1>(.*?)</h1>", h1, body, count=1)
    body = heading_ids(body, "", toc)
    page = page_html("Wing surrogate on the ALF pattern: MLOps and FastAPI end to end", css, tail, toc, [body])
    (SITE / "alf-wing-pipeline.html").write_text(page, encoding="utf-8")
    print(f"alf-wing-pipeline.html: {len(page) / 1e3:.0f} kB, {sum(1 for t in toc if t[0] == 'h2')} sections; "
          f"download {zip_path.stat().st_size / 1e6:.1f} MB")


def main():
    css, tail = template_parts()
    if len(sys.argv) > 3:
        pipeline_page(sys.argv[3], css, tail)
    toc = []
    intro_html = wrap_tables(md_to_html(INTRO))
    intro_html = intro_html.replace("<h1>", "<h1 id='wing-mesh-exercises'>", 1)
    toc.append(("h1", "wing-mesh-exercises", "Wing mesh exercises: the study guides (00–08)"))
    intro_html = heading_ids(intro_html.replace("<h1 id='wing-mesh-exercises'>", "<h1 id='wing-mesh-exercises'>"), "intro", toc)
    sections = [intro_html]
    for path in sorted(NB_DIR.glob("0[0-8]_*.ipynb")):
        number = path.name[:2]
        if number == "00":
            title, summary, parts, prefix = notebook00_section(path)
        else:
            title, summary, parts, prefix = notebook_section(path, number)
        sections.append(render_section(title, summary, parts, prefix, toc))
    aside = "".join(f"<a class='{lvl}' href='#{hid}'>{html.escape(text)}</a>" for lvl, hid, text in toc)
    page = ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta name=\"robots\" content=\"noindex, nofollow\"><meta charset=\"utf-8\">\n"
            "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
            "<title>Wing mesh exercises: study guides 00–08</title><style>" + css + EXTRA_CSS + "</style></head>\n"
            "<body><button class=\"menu\" id=\"menu\">Contents</button>\n<div class=\"layout\"><aside>"
            "<input id=\"filter\" type=\"search\" placeholder=\"Filter the contents…\" aria-label=\"Filter the contents\">\n"
            + aside + "</aside><main>" + "\n".join(sections) + "</main></div>" + tail)
    (SITE / "wing-exercises.html").write_text(page, encoding="utf-8")
    print(f"wing-exercises.html: {len(page) / 1e3:.0f} kB, {sum(1 for t in toc if t[0] == 'h1')} parts, "
          f"{sum(1 for t in toc if t[0] == 'h2')} sections, {len(list(IMG_DIR.glob('*.png')))} images")


if __name__ == "__main__":
    main()
