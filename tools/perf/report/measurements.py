"""Validate the report's documented inputs and derive comparable statistics only."""
from __future__ import annotations

from math import isfinite
from statistics import median

SERIES = ("metrics", "passes", "storage")
RECORDS = {
    **{key: ("name", "unit") for key in SERIES},
    "screenshots": ("name",),
    "changes": ("title",),
    "regressions": ("title",),
    "security": ("name", "status"),
    "tests": ("name", "status"),
    "timeline": ("at", "title"),
    "evidence": ("id",),
}
SIDES = ("before", "after")
STATS = ("value", "p95")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_number(value, key):
    require(type(value) in (int, float) and isfinite(value) and value >= 0,
            f"{key} must be a finite nonnegative number")


def sample_summary(xs):
    """Sample median and inclusive p95, with no rounding before comparison."""
    ordered = sorted(xs)
    i, part = divmod(95 * (len(xs) - 1), 100)
    p95 = ordered[i]
    if part:
        p95 += (ordered[i + 1] - ordered[i]) * (part / 100)
    return median(ordered), p95


def side(value, key):
    if value is None:
        return {}
    data = dict(value) if isinstance(value, dict) else {"value": value}
    for stat in STATS:
        if data.get(stat) is not None:
            check_number(data[stat], f"{key}.{stat}")
    n = data.get("n")
    if n is not None:
        require(type(n) is int and n > 0, f"{key}.n must be a positive integer")
    xs = data.get("samples")
    if xs is not None:
        require(isinstance(xs, list) and xs, f"{key}.samples must be a nonempty array")
        require(n is None or n == len(xs), f"{key}.n does not match sample count")
        for x in xs:
            check_number(x, f"{key}.samples[]")
        data["n"] = len(xs)
        for name, result in zip(STATS, sample_summary(xs)):
            if data.get(name) is None:
                data[name] = result
                data["derived_" + name] = True
    require(any(data.get(stat) is not None for stat in STATS),
            f"{key} needs a value, p95 or samples")
    repeats = data.get("repeats", [])
    require(isinstance(repeats, list), f"{key}.repeats must be an array")
    data["repeats"] = []
    for i, entry in enumerate(repeats):
        repeat = entry if isinstance(entry, dict) else {"value": entry}
        location = f"{key}.repeats[{i}]"
        check_number(repeat.get("value"), location + ".value")
        if repeat.get("p95") is not None:
            check_number(repeat["p95"], location + ".p95")
        if repeat.get("n") is not None:
            require(type(repeat["n"]) is int and repeat["n"] > 0,
                    f"{location}.n must be a positive integer")
        data["repeats"].append(repeat)
    return data


def references(row):
    value = row.get("evidence", [])
    return [value] if isinstance(value, str) else value


def validate(doc):
    require(isinstance(doc, dict) and type(doc.get("version", 1)) is int
            and doc.get("version", 1) == 1, "Expected report object, version 1")
    require(isinstance(doc.get("conditions", {}), dict), "conditions must be an object")
    sources = set()
    for section, fields in RECORDS.items():
        items = doc.get(section, [])
        require(isinstance(items, list), f"{section} must be an array")
        for i, item in enumerate(items):
            key = f"{section}[{i}]"
            require(isinstance(item, dict), f"{key} must be an object")
            for field in fields:
                text = item.get(field)
                require(isinstance(text, str) and text.strip(), f"Missing {key}.{field}")
            if section == "evidence":
                require(item["id"] not in sources, f"Duplicate evidence ID in {key}")
                sources.add(item["id"])
            if section == "screenshots":
                require(any(item.get(s) for s in SIDES), f"{key} needs a local image")
    for section in RECORDS:
        if section == "evidence":
            continue
        for i, item in enumerate(doc.get(section, [])):
            refs = references(item)
            require(isinstance(refs, list) and all(isinstance(r, str) and r in sources for r in refs),
                    f"Unknown or invalid evidence reference in {section}[{i}]")
    return {key: [measurement(row, f"{key}[{i}]") for i, row in enumerate(doc.get(key, []))]
            for key in SERIES}


def measurement(row, key):
    result = dict(row)
    for name in SIDES:
        result[name] = side(row.get(name), f"{key}.{name}")
    require(any(result[name] for name in SIDES), f"{key} needs before or after")
    result.setdefault("better", "lower")
    result.setdefault("comparable", True)
    require(result["better"] in ("lower", "higher", "neutral"), f"{key}.better is invalid")
    require(type(result["comparable"]) is bool, f"{key}.comparable must be true or false")
    require(isinstance(result.get("conditions", {}), dict), f"{key}.conditions must be an object")
    for field in ("name", "group", "renderer", "device", "resolution", "metric", "stat"):
        require(isinstance(row.get(field, ""), str), f"{key}.{field} must be text")
    if any(result[s].get("derived_value") for s in SIDES):
        require(row.get("stat", "").strip().lower() in ("", "median", "p50", "median (p50)"),
                f"{key} derives a median from samples. Provide value explicitly for another stat.")
        result["stat"] = row.get("stat") or "Median"
    return result


def pair(row, stat):
    return row["comparable"] and all(row[s].get(stat) is not None for s in SIDES)


def outcome(row, stat):
    if not pair(row, stat):
        return "unpaired"
    a, b = (row[s][stat] for s in SIDES)
    if a == b:
        return "equal"
    if row["better"] == "neutral":
        return "neutral"
    return "better" if (a > b) == (row["better"] == "lower") else "worse"
