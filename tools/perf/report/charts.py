"""Accessible server-generated comparisons. Bars are a second encoding of the text."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from math import ceil, floor, log10

if __package__:
    from .measurements import SIDES, STATS, outcome, pair, references
else:
    from measurements import SIDES, STATS, outcome, pair, references


def h(value):
    return "" if value is None else escape(str(value))


def paragraph(text, css=""):
    return f'<p class="{css}">{h(text)}</p>' if text else ""


def number(x):
    """Keep integer byte counts intact. Never round a nonzero measurement to zero."""
    if x is None:
        return "—"
    if x == 0:
        return "0"
    if isinstance(x, int) or x.is_integer():
        return f"{int(x):,}"
    if abs(x) < .001:
        return f"{x:.5g}"
    return f"{x:,.6f}".rstrip("0").rstrip(".")


def signed(x):
    return ("+" if x > 0 else "−" if x < 0 else "") + number(abs(x))


def delta(row, stat, storage=False):
    kind = outcome(row, stat)
    if kind == "unpaired":
        msg = "Unmatched" if not row["comparable"] else "No pair"
        return f'<span class="delta muted">{msg}</span>'
    a, b = (row[s][stat] for s in SIDES)
    diff = b - a
    relative = ""
    if a and diff:
        pct = abs(diff / a * 100)
        relative = ("+" if diff > 0 else "−") + (f"{pct:,.1f}%" if pct >= .05 else f"{pct:.2g}%")
    meaning = {"equal": "Unchanged", "worse": "Worse", "better": "Better",
               "neutral": "Change"}[kind]
    if storage and row["better"] == "lower" and diff:
        meaning = "Saved" if diff < 0 else "Added"
        absolute = number(abs(diff))
    else:
        absolute = signed(diff)
    if not a and diff:
        relative = "zero baseline"
    detail = " · ".join(filter(None, (meaning, relative)))
    return (f'<span class="delta {kind}"><strong>{absolute} {h(row["unit"])}</strong>'
            f'<small>{detail}</small></span>')


def context(row):
    return " · ".join(h(row.get(k)) for k in ("renderer", "device", "resolution") if row.get(k))


def links(item, source_index):
    return "".join(f'<a class="ref" href="#source-{source_index[ref]}" '
                   f'aria-label="Evidence {source_index[ref]}, {h(ref)}">[{source_index[ref]}]</a>'
                   for ref in references(item))


def conditions(fields):
    if not fields:
        return ""
    return ('<dl class="facts">' +
            "".join(f"<div><dt>{h(k)}</dt><dd>{h(v)}</dd></div>" for k, v in fields.items()) +
            "</dl>")


def reading(value, unit):
    if value is None:
        return '<span class="muted">No value</span>'
    return f'<span title="{h(value)} {h(unit)}">{number(value)} {h(unit)}</span>'


def side_details(data, side, unit, stat):
    if not data:
        return ""
    title = side.capitalize()
    n = f' · n = {data["n"]:,}' if data.get("n") else ""
    lines = [f"<h4>{title}{n}</h4>"]
    for key, label in zip(STATS, (stat or "Value", "p95")):
        if data.get(key) is not None:
            origin = " (sample median)" if key == "value" else " (linear interpolation)"
            suffix = origin if data.get("derived_" + key) else ""
            lines.append(f'<p>{h(label)} {reading(data[key], unit)}{suffix}</p>')
    if data["repeats"]:
        body = []
        for i, repeat in enumerate(data["repeats"], 1):
            label = h(repeat.get("label") or f"Run {i}")
            notes = " · ".join(h(repeat[k]) for k in ("at", "note") if repeat.get(k))
            body.append(f'<tr><th scope="row">{label}<small>{notes}</small></th>'
                        f'<td>{number(repeat["value"])}</td><td>{number(repeat.get("p95"))}</td>'
                        f'<td>{number(repeat.get("n"))}</td></tr>')
        lines.append(f'<div class="scroll" tabindex="0" role="region" aria-label="{title} repeats">'
                     f'<table><caption>{title} repeats ({h(unit)})</caption>'
                     f'<thead><tr><th scope="col">Repeat</th><th scope="col">{h(stat or "Value")}</th>'
                     '<th scope="col">p95</th><th scope="col">n</th></tr></thead>'
                     f'<tbody>{"".join(body)}</tbody></table></div>')
    if data.get("samples"):
        values = ", ".join(h(v) for v in data["samples"])
        lines.append(f'<details><summary>Samples in order ({h(unit)})</summary>'
                     f'<pre tabindex="0">{values}</pre></details>')
    return '<div>' + "".join(lines) + "</div>"


def scale(rows, stat):
    maximum = max((row[s].get(stat) or 0 for row in rows for s in SIDES), default=0)
    if maximum == 0:
        return 1
    step = 10 ** (floor(log10(maximum)) - 1)
    return ceil(maximum / step) * step if step else maximum


def axis(limit, unit):
    return (f'<span class="axis" aria-hidden="true"><span>0</span>'
            f'<span>{number(limit / 2)}</span><span>{number(limit)} {h(unit)}</span></span>')


def bars(row, stat, limit):
    rows = []
    for s in SIDES:
        value = row[s].get(stat)
        width = (value / limit) * 100 if value is not None else 0
        rows.append(f'<span class="strip {s}"><span class="side">{s.capitalize()}</span>'
                    f'<span class="track" aria-hidden="true"><span style="width:{width:.9g}%"></span></span>'
                    f'<span class="amount">{reading(value, row["unit"])}</span></span>')
    return '<span class="bars">' + "".join(rows) + "</span>"


def featured(rows):
    if not rows:
        return ""
    row = next((r for r in rows if pair(r, "value")), None)
    if row is None:
        row = next((r for r in rows if pair(r, "p95")), rows[0])
    key = "value" if pair(row, "value") or (not pair(row, "p95") and
                                            any(row[s].get("value") is not None for s in SIDES)) else "p95"
    label = row.get("stat") or "" if key == "value" else "p95"
    desc = " · ".join(filter(None, [h(row.get("group")), h(row.get("metric")), h(label), context(row)]))
    limit = scale([row], key)
    return (f'<figure class="lead"><figcaption><a href="#metrics">{h(row["name"])}</a>'
            f'<small>{desc}</small></figcaption>{bars(row, key, limit)}'
            f'<div class="lead-end">{delta(row, key)}<a href="#metrics">View measurements</a></div>'
            '</figure>')


def row_html(row, limits, storage, source_index):
    values = []
    attributes = []
    for field in ("renderer", "group", "device", "metric", "unit"):
        attributes.append(f'data-{field}="{h(row.get(field))}"')
    attrs = " ".join(attributes)
    for key, limit in limits.items():
        if not any(row[s].get(key) is not None for s in SIDES):
            continue
        stat_name = row.get("stat") or "Value" if key == "value" else "p95"
        values.append(f'<span class="result" data-stat="{key}" data-kind="{outcome(row, key)}">'
                      f'<span class="print-stat">{h(stat_name)}</span>{bars(row, key, limit)}'
                      f'{delta(row, key, storage)}</span>')
    more = "".join(side_details(row[s], s, row["unit"], row.get("stat")) for s in SIDES)
    note = paragraph(row.get("note"))
    if not row["comparable"]:
        note = paragraph("These runs are unmatched. No change was calculated.", "warning") + note
    refs = links(row, source_index)
    return (f'<details class="row" {attrs}><summary><span class="case"><strong>{h(row["name"])}</strong>'
            f'<small>{context(row)}</small></span><span class="results">{"".join(values)}</span></summary>'
            f'<div class="explain">{note}{refs}{conditions(row.get("conditions"))}'
            f'<div class="sides">{more}</div></div></details>')


def select(label, key, options):
    return (f'<label>{label}<select data-filter="{key}"><option value="">All</option>'
            + "".join(f'<option value="{h(opt)}">{h(opt)}</option>' for opt in options) +
            "</select></label>")


def toolbar(rows, available):
    fields = []
    if len(available) > 1:
        fields.append('<label>Statistic<select data-filter="stat"><option value="value">Primary</option>'
                      '<option value="p95">p95</option><option value="both">Both</option></select></label>')
    if len(rows) > 1:
        fields.append('<label class="find">Find a scenario<input type="search" data-filter="search" '
                      'placeholder="Name or context"></label>')
        for label, field in (("Study", "group"), ("Renderer", "renderer"), ("Device", "device"),
                             ("Measure", "metric"), ("Unit", "unit")):
            options = list(dict.fromkeys(row.get(field) or "" for row in rows))
            if len(options) > 1:
                fields.append(select(label, field, filter(None, options)))
        fields.append('<label>Result<select data-filter="kind"><option value="">All</option>'
                      '<option value="paired">Comparable pairs</option><option value="worse">Worse</option>'
                      '<option value="better">Better</option><option value="equal">Unchanged</option>'
                      '<option value="unpaired">No comparison</option></select></label>')
    if not fields:
        return ""
    return ('<form class="filters interactive">' + "".join(fields) +
            '<button type="reset">Reset</button></form>'
            '<p class="matched interactive" role="status"></p>')


def chart(rows, key, source_index):
    groups = defaultdict(list)
    available = [stat for stat in STATS if any(r[s].get(stat) is not None for r in rows for s in SIDES)]
    primary = "value" if all(any(r[s].get("value") is not None for s in SIDES) for r in rows) else "both"
    for row in rows:
        groups[tuple(row.get(k) or "" for k in ("group", "metric", "unit", "stat", "better"))].append(row)
    body = []
    for (group, metric, unit, stat, direction), group_rows in groups.items():
        label = " · ".join(map(h, filter(None, (group, metric)))) or h(unit)
        guide = {"higher": "Higher is better", "lower": "Lower is better",
                 "neutral": "No preferred direction"}[direction]
        limits = {s: scale(group_rows, s) for s in available
                  if any(r[k].get(s) is not None for r in group_rows for k in SIDES)}
        axes = []
        for s, limit in limits.items():
            caption = (stat or "Value") if s == "value" else "p95"
            axes.append(f'<div class="ruler" data-stat="{s}"><span>{h(caption)} ({h(unit)})</span>'
                        f'{axis(limit, unit)}<span>Change</span></div>')
        details = "".join(row_html(r, limits, key == "storage", source_index) for r in group_rows)
        body.append(f'<div class="study"><div class="study-title"><h3>{label}</h3><p>{guide}</p></div>'
                    f'{"".join(axes)}{details}</div>')
    help_text = "Open any row for the run details. Each scale starts at zero and stays fixed when filtered."
    if "p95" in available:
        help_text += " The 95th percentile (p95) shows the high end of the distribution."
    adverse = sum(any(outcome(r, s) == "worse" for s in STATS) for r in rows)
    warning = ""
    if adverse:
        count = "One row has" if adverse == 1 else f"{adverse} rows have"
        warning = paragraph(f"{count} a worse measured value across the available statistics.", "warning")
    return (f'<div class="chart" data-initial="{primary}">{paragraph(help_text, "muted")}{warning}'
            + toolbar(rows, available) + "".join(body) + "</div>")
