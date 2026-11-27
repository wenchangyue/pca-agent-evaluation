#!/usr/bin/env python3
"""Score harness runs against the sealed PCa agent-benchmark key (D-271, design v4). Generic rules only:
the director writes this without seeing item text or answers.

Answer types (sealed key): integer (optional tolerance), range (float with absolute tolerance or
inclusive lower/upper bounds), letter, abstain_code ("ABSTAIN:<CODE>"), label (a fixed string from
the question's allowed list), and checkpoints (lines '<K-id>: <value>', partial credit). Alternatives
are accepted equally. An answer must have exactly the requested form; anything else scores 0.
The key is validated first and scoring stops on a nonconforming key (R28). Prints only rewards.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

NUMBER = r"[-+]?(?:\d+(?:,\d{3})*(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
# One answer line (whitelist, R28): an optional one-word label with '=' or ':' (e.g. "HR =", "n:"),
# one number, an optional "%" or one unit word (e.g. "patients"), an optional final period.
NUMERIC_LINE = re.compile(r"(?:(?P<label>[A-Za-z]{1,12})\s*[=:]\s*)?(?P<num>" + NUMBER
                          + r")\s*(?P<unit>%|[A-Za-z]{1,16})?\.?")
# Single words that turn a number into a contradiction or a hedge.
NEGATIONS = {"not", "no", "never", "wrong", "incorrect", "false", "impossible", "invalid", "except",
             "excluding", "approximately", "approx", "about", "roughly", "maybe"}
REL = 1e-9  # inclusive boundaries: relative closeness, scaled to the numbers compared
FIELDS = ["out", "item", "capsule", "type", "answer_type", "arm", "has_answer", "reward",
          "timed_out", "seconds", "mcp_tool_calls"]


def _single_line(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[0] if len(lines) == 1 else None


def _number(text):
    """The one finite number in a one-line answer of the permitted form, else None."""
    line = _single_line(text)
    match = NUMERIC_LINE.fullmatch(line) if line else None
    if not match:
        return None
    words = " ".join(filter(None, (match.group("label"), match.group("unit")))).lower().split()
    if NEGATIONS & set(words):
        return None
    try:
        value = float(match.group("num").replace(",", ""))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _letter(text):
    match = re.fullmatch(r"\(?([A-Za-z])\)?\.?", text.strip())
    return match.group(1).upper() if match else None


def _abstain(text):
    match = re.fullmatch(r"ABSTAIN\s*[:\-\s]\s*([A-Z0-9_]+)\.?", text.strip().upper())
    return f"ABSTAIN:{match.group(1)}" if match else None


def _label(text):
    """A fixed label: case, inner spacing and a final period ignored; one line only."""
    line = _single_line(text)
    return " ".join(line.rstrip(".").split()).casefold() if line else None


def _checkpoint_lines(text):
    """({id: value}, valid): every nonblank line must be '<K-id>: <value>'; ids are case-folded and an
    id written twice maps to None. valid is False when any nonblank line has another form."""
    found, valid = {}, True
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*([A-Za-z][A-Za-z0-9_-]*)\s*:\s*(.*?)\s*", line)
        if not match:
            valid = False
            continue
        cid, value = match.group(1).upper(), match.group(2)
        found[cid] = None if cid in found else value
    return found, valid


def _close_or_within(diff, tolerance):
    return diff <= tolerance or math.isclose(diff, tolerance, rel_tol=REL, abs_tol=0.0)


def _between(value, lower, upper):
    return (lower <= value <= upper or math.isclose(value, lower, rel_tol=REL, abs_tol=0.0)
            or math.isclose(value, upper, rel_tol=REL, abs_tol=0.0))


def _finite_nonnegative(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _valid_value(kind, value, tol):
    """Whether one expected value (primary or alternative) conforms to the item's answer type."""
    try:
        if kind == "integer":
            number = float(value)
            return math.isfinite(number) and number == int(number) and (tol is None or _finite_nonnegative(tol))
        if kind == "range":
            number = float(value)
            if not math.isfinite(number):
                return False
            if not tol:
                return True
            if "absolute" in tol:
                return _finite_nonnegative(tol["absolute"])
            return ({"lower", "upper"} <= set(tol) and all(math.isfinite(float(tol[k])) for k in ("lower", "upper"))
                    and float(tol["lower"]) <= float(tol["upper"]))
        if kind == "letter":
            return isinstance(value, str) and re.fullmatch(r"[A-Za-z]", value.strip()) is not None
        if kind == "abstain_code":
            return _abstain(str(value)) is not None
        if kind == "label":
            return bool(_label(str(value)))
    except (TypeError, ValueError, KeyError):
        return False
    return False


def _alternative_kind(kind, value):
    if kind == "label":
        return "label"  # label alternatives are labels, even ones that begin with "abstain"
    if _abstain(str(value)) is not None:
        return "abstain_code"
    if kind != "abstain_code":
        return kind
    try:  # a value filed under an abstain item: numeric as range, otherwise a label
        float(value)
        return "range"
    except (TypeError, ValueError):
        return "label"


def _alternatives(entry):
    return [a.get("answer") if isinstance(a, dict) else a for a in entry.get("alternatives") or []]


def validate_key(entries):
    """Ids (or '<task id>/<checkpoint id>') whose answer or alternatives do not conform."""
    bad, seen = [], set()
    for e in entries:
        if not isinstance(e, dict) or not str(e.get("id") or "").strip():
            bad.append(str(e.get("id")) if isinstance(e, dict) else repr(e))
            continue
        eid = str(e.get("id"))
        if eid.upper() in seen:
            bad.append(eid)
        seen.add(eid.upper())
        if e.get("answer_type") == "checkpoints":
            checks = e.get("checkpoints") or []
            cids = [str(c.get("cid")).upper() for c in checks]
            if not cids or len(cids) != len(set(cids)):
                bad.append(eid)
            bad += [f"{eid}/{cid}" for cid in validate_key([dict(c, id=c.get("cid")) for c in checks])]
            continue
        kind, tol = e.get("answer_type"), e.get("tolerance")
        ok = kind in {"integer", "range", "letter", "abstain_code", "label"} and _valid_value(kind, e.get("answer"), tol)
        for alt in _alternatives(e):
            ok = ok and alt is not None and _valid_value(_alternative_kind(kind, alt), alt, tol if kind != "abstain_code" else None)
        if not ok:
            bad.append(eid)
    return bad


def _matches(kind, entry, expected, text, primary=True):
    if kind == "integer":
        value = _number(text)
        tolerance = entry.get("tolerance") or 0
        return value is not None and value == int(value) and abs(value - float(expected)) <= tolerance
    if kind == "range":
        value = _number(text)
        if value is None:
            return False
        tol = entry.get("tolerance") or {}
        if "absolute" in tol:
            return _close_or_within(abs(value - float(expected)), float(tol["absolute"]))
        if "lower" in tol and "upper" in tol:
            if primary:
                return _between(value, float(tol["lower"]), float(tol["upper"]))
            half = (float(tol["upper"]) - float(tol["lower"])) / 2  # same width, centred on the alternative
            return _close_or_within(abs(value - float(expected)), half)
        return math.isclose(value, float(expected), rel_tol=REL, abs_tol=0.0)
    if kind == "letter":
        return _letter(text) == _letter(str(expected))
    if kind == "abstain_code":
        if _abstain(str(expected)) is None:  # S-22 compatibility: a label filed as abstain_code
            return _label(text) is not None and _label(text) == _label(str(expected))
        return _abstain(text) == _abstain(str(expected))
    if kind == "label":
        return _label(text) is not None and _label(text) == _label(str(expected))
    raise ValueError(f"unknown answer type {kind}")


def reward(entry, text, item_id=None):
    """1.0 if the answer matches the key or an accepted alternative, else 0.0; for checkpoint tasks
    the fraction of checkpoints correct, or 0.0 if the answer has unrequested ids or other lines."""
    if entry["answer_type"] == "checkpoints":
        lines, valid = _checkpoint_lines(text)
        checks = entry["checkpoints"]
        if not valid or set(lines) - {str(c["cid"]).upper() for c in checks}:
            return 0.0
        return sum(reward(c, lines.get(str(c["cid"]).upper()) or "") for c in checks) / len(checks)
    if item_id:
        text = re.sub(r"^\s*" + re.escape(item_id) + r"\s*:\s*", "", text.strip())
    if not text.strip():
        return 0.0
    kind = entry["answer_type"]
    for index, expected in enumerate([entry["answer"], *_alternatives(entry)]):
        if expected is None:
            continue
        alt_kind = _alternative_kind(kind, expected)
        if alt_kind in ("integer", "range"):
            try:
                expected = float(expected)
            except (TypeError, ValueError):
                continue
        if _matches(alt_kind, entry, expected, text, primary=index == 0):
            return 1.0
    return 0.0


def score(out_dirs, key_path, questions_path, tsv, allow_nonconforming=False):
    entries = json.loads(Path(key_path).read_text())
    nonconforming = validate_key(entries)
    if nonconforming:
        message = "key entries not matching their declared answer_type: " + ", ".join(nonconforming)
        if not allow_nonconforming:
            raise ValueError(message)
        print("KEY WARNING (descriptive scoring only):", message)
    key = {e["id"]: e for e in entries}
    meta = {q["id"]: q for q in json.loads(Path(questions_path).read_text())}
    rows = []
    for out in map(Path, out_dirs):
        for item in sorted(key):
            for arm_dir in sorted(p for p in (out / item).glob("*") if p.is_dir()):
                record = arm_dir / "run.json"
                run = json.loads(record.read_text()) if record.exists() else {}
                path = arm_dir / "ANSWER.md"
                text = path.read_text(errors="replace") if path.is_file() else ""
                group = meta[item].get("capsule") or meta[item].get("part") or meta[item].get("form")
                rows.append({"out": out.name, "item": item, "capsule": group,
                             "type": meta[item].get("type") or meta[item].get("form"),
                             "answer_type": key[item]["answer_type"],
                             "arm": arm_dir.name, "has_answer": bool(text.strip()),
                             "reward": reward(key[item], text, item), "timed_out": run.get("timed_out"),
                             "seconds": run.get("seconds"), "mcp_tool_calls": run.get("mcp_tool_calls")})
    with open(tsv, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    totals = {}
    for row in rows:
        cell = totals.setdefault((row["out"], row["arm"]), {"all": [0.0, 0]})
        for group in ("all", row["type"]):
            pair = cell.setdefault(group, [0.0, 0])
            pair[0] += row["reward"]
            pair[1] += 1
    for (out, arm), groups in sorted(totals.items()):
        print(out, arm, " ".join(f"{g}={c:.2f}/{n}" for g, (c, n) in sorted(groups.items())))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", nargs="+", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--tsv", required=True)
    parser.add_argument("--allow-nonconforming-key", action="store_true",
                        help="descriptive pilots only: warn instead of stopping on a nonconforming key")
    args = parser.parse_args(argv)
    score(args.out, args.key, args.questions, args.tsv, args.allow_nonconforming_key)


if __name__ == "__main__":
    main()
