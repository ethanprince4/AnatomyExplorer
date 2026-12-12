"""Write a portable, script-optional Layered Human performance report from reviewed JSON."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile

if __package__:
    from .charts import chart, conditions, featured, h, links, paragraph
    from .measurements import SERIES, SIDES, require, validate
else:
    from charts import chart, conditions, featured, h, links, paragraph
    from measurements import SERIES, SIDES, require, validate

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RESOURCES = ROOT / "app/ui/resources"
FONTS = ROOT / "docs/design/2026-10-14-layered-human/assets/fonts"
SECTIONS = {
    "metrics": "Measurements",
    "passes": "GPU passes",
    "changes": "Changes",
    "regressions": "Regressions & limits",
    "storage": "Storage",
    "security": "Security",
    "tests": "Verification",
    "timeline": "Timeline",
    "conditions": "Conditions",
    "evidence": "Evidence",
}


def read(path):
    return path.read_text(encoding="utf-8-sig")


def encode(data):
    return base64.b64encode(data).decode("ascii")


def assets():
    """Use the same local mark, fonts and notices as the Specimen design."""
    css = []
    for family, weight, name in (
        ("Fira Sans", "400", "FiraSans-latin-normal-400"),
        ("Fira Sans", "600", "FiraSans-latin-normal-600"),
        ("Literata", "200 900", "Literata-latin-normal-200_900"),
    ):
        data = encode((FONTS / (name + ".woff2")).read_bytes())
        css.append(f'@font-face{{font-family:"{family}";font-weight:{weight};'
                   f'font-display:swap;src:url(data:font/woff2;base64,{data}) format("woff2")}}')
    notices = "".join(f'<h3>{name}</h3><pre tabindex="0">{h(read(RESOURCES / "fonts/Specimen" / file))}</pre>'
                      for name, file in (("Fira Sans", "OFL-FiraSans.txt"), ("Literata", "OFL-Literata.txt")))
    mark = encode((RESOURCES / "studio/brand/symbol.svg").read_bytes())
    return {"fonts": "\n".join(css), "notices": notices, "mark": "data:image/svg+xml;base64," + mark}


def image(path, parent):
    require(isinstance(path, str) and not path.replace("\\", "/").startswith("//") and "://" not in path,
            "Screenshot must be a local file path")
    file = parent / path
    require(file.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"),
            f"Unsupported screenshot format: {file}")
    contents = file.read_bytes()
    if contents.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif contents.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif contents.startswith(b"RIFF") and contents[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise ValueError(f"Unrecognized image signature: {file}")
    return f"data:{mime};base64," + encode(contents)


def gallery(rows, parent, index):
    if not rows:
        return ""
    figures, options = [], []
    for i, row in enumerate(rows):
        name = h(row["name"])
        alt = h(row.get("alt") or row["name"])
        pictures = []
        for side in SIDES:
            if row.get(side):
                src = image(row[side], parent)
                pictures.append(f'<div class="capture {side}"><span>{side.capitalize()}</span>'
                                f'<img alt="{side.capitalize()} · {alt}" src="{src}"></div>')
        controls = ""
        if len(pictures) == 2:
            controls = (f'<div class="split" hidden><label class="sr" for="divider-{i}">'
                        f'Show percentage of before image for {name}</label>'
                        f'<input id="divider-{i}" type="range" min="0" max="100" value="50" '
                        'aria-valuetext="50% before, 50% after"><div class="positions">'
                        '<button type="button" data-split="100">Before</button>'
                        '<button type="button" data-split="50">Split</button>'
                        '<button type="button" data-split="0">After</button></div></div>')
        options.append(f'<option value="{i}">{i + 1} / {len(rows)} · {name}</option>')
        figures.append(f'<figure class="plate"><figcaption><strong>{name}</strong>'
                       f'{links(row, index)}</figcaption><div class="captures">{"".join(pictures)}</div>'
                       f'{controls}<p class="dimensions muted" role="status"></p>{paragraph(row.get("note"))}</figure>')
    selector = ""
    if len(options) > 1:
        selector = f'<label>Scene<select class="scenes">{"".join(options)}</select></label>'
    return ('<section id="captures" class="gallery" aria-label="Application screenshots">'
            f'<div class="gallery-tools interactive">{selector}'
            '<button type="button" aria-pressed="false" class="expand">Enlarge</button></div>'
            + "".join(figures) + '</section>')


def pre(value):
    if value is None:
        return ""
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    return f'<pre tabindex="0">{h(value)}</pre>'


def listing(rows, section, index):
    entries = []
    for row in rows:
        meta = h(row.get("area"))
        if section == "timeline":
            meta = f'<time>{h(row["at"])}</time>'
            if row.get("end"):
                meta += f' to <time>{h(row["end"])}</time>'
        status = h(row.get("status"))
        if status:
            style = {"pass": "better", "fail": "worse", "pending": "warning"}.get(status.lower(), "")
            meta += f'<span class="{style}">{status}</span>'
        text = paragraph(row.get("detail"))
        command = pre(row.get("command"))
        title = h(row.get("title") or row.get("name"))
        entries.append(f'<li><div class="meta">{meta}</div><div><h3>{title} {links(row, index)}</h3>'
                       f'{text}{command}</div></li>')
    return '<ol class="entries">' + "".join(entries) + "</ol>"


def evidence(doc, index):
    results = []
    for record in doc.get("evidence", []):
        i = index[record["id"]]
        label = h(record.get("title") or record["id"])
        path = f'<code>{h(record["path"])}</code>' if record.get("path") else ""
        results.append(f'<details id="source-{i}" class="source"><summary>[{i}] {label}</summary>'
                       f'{path}{paragraph(record.get("note"))}{pre(record.get("command"))}'
                       f'{pre(record.get("raw"))}</details>')
    results.append(f'<details class="source"><summary>Report input · JSON</summary>{pre(doc)}</details>')
    return "".join(results)


def introduction(doc):
    sides = []
    for key, side in zip(("baseline", "candidate"), SIDES):
        if doc.get(key) and doc[key].lower() != side:
            sides.append(f'<div class="{side}"><dt>{side.capitalize()}</dt><dd>{h(doc[key])}</dd></div>')
    return (f'<h1>{h(doc.get("title") or "Performance study")}</h1>'
            + paragraph(doc.get("subtitle"), "subtitle") + paragraph(doc.get("summary"), "abstract")
            + ('<dl class="versions">' + "".join(sides) + '</dl>' if sides else ""))


def render(doc, parent):
    series = validate(doc)
    index = {item["id"]: i for i, item in enumerate(doc.get("evidence", []), 1)}
    nav, sections = [], []
    for key, name in SECTIONS.items():
        items = doc.get(key)
        if key == "evidence":
            body = evidence(doc, index)
        elif not items:
            continue
        elif key in SERIES:
            body = chart(series[key], key, index)
        elif key == "conditions":
            body = conditions(items)
        else:
            body = listing(items, key, index)
        nav.append(f'<a href="#{key}">{h(name)}</a>')
        sections.append(f'<section class="chapter" id="{key}" aria-labelledby="title-{key}">'
                        f'<h2 id="title-{key}">{h(name)}</h2>{body}</section>')
    shots = gallery(doc.get("screenshots"), parent, index)
    lead = featured(series["metrics"])
    if shots:
        intro = f'<div>{introduction(doc)}{lead}</div>{shots}'
    else:
        intro = f'<div>{introduction(doc)}</div>{lead}'
    js = read(HERE / "report.js")
    digest = encode(hashlib.sha256(js.encode("utf-8")).digest())
    return Template(read(HERE / "template.html")).substitute(
        **assets(), title=h(doc.get("title") or "Performance study"),
        date=h(doc.get("generated_at")), status=h(doc.get("status")),
        nav="".join(nav), hero=intro, sections="".join(sections),
        css=read(HERE / "report.css"), js=js, digest=digest)


def unique(items):
    data = dict(items)
    require(len(data) == len(items), "Duplicate JSON field")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    target = args.output
    try:
        require(target.suffix.lower() in (".html", ".htm") and target.resolve() != args.input.resolve(),
                "Choose a separate .html destination")
        doc = json.loads(read(args.input), object_pairs_hook=unique)
        html = render(doc, args.input.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Never replace a readable report with a partially written one.
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            tmp = Path(temp.name)
            try:
                temp.write(html.encode("utf-8"))
                temp.close()
                os.replace(tmp, target)
            finally:
                temp.close()
                tmp.unlink(missing_ok=True)
    except (ValueError, OSError, TypeError, OverflowError) as exc:
        parser.error(str(exc))
    print(target.resolve())


if __name__ == "__main__":
    main()
