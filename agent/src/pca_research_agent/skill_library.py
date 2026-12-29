"""Read-only, deterministic retrieval of packaged instruction cards.

Frontmatter uses JSON objects, a YAML-compatible subset, avoiding a YAML runtime
dependency. Skill text is guidance, never an admission or execution decision.
"""
from __future__ import annotations

import json
import re
from typing import Any

from pca_research_agent.resources import package_directory

SECTIONS = (
    "When to use", "When not to use", "Data and release choice", "Steps",
    "Definitions the answer must state", "Pitfalls", "Must not claim", "Labelling",
)


def read_skill(text: str) -> dict[str, Any]:
    """Parse and validate the library's YAML-compatible JSON frontmatter."""
    parts = text.split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError("Skill requires YAML frontmatter")
    metadata = json.loads(parts[1])
    if not isinstance(metadata, dict):
        raise TypeError("Skill frontmatter must be an object")
    for field in ("name", "description"):
        if not isinstance(metadata.get(field), str) or not metadata[field].strip():
            raise ValueError(f"Skill requires {field}")
    if metadata.get("kind") not in {"task", "database"}:
        raise ValueError("Invalid skill kind")
    if metadata.get("status") not in {"VERIFIED_SOURCE", "UNVERIFIED_LEAD"}:
        raise ValueError("Invalid skill status")
    keywords = metadata.get("keywords")
    if not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords):
        raise ValueError("Skill keywords must be a list of strings")
    sections = SECTIONS
    if metadata["kind"] == "task":
        sections = SECTIONS[:3] + ("Default choices when unspecified",) + SECTIONS[3:]
    if tuple(re.findall(r"^## (.+)$", parts[2], re.MULTILINE)) != sections:
        raise ValueError("Skill sections missing or out of order")
    limit = 650 if metadata["kind"] == "task" else 600
    if len(text.split()) > limit:
        raise ValueError(f"Skill exceeds {limit} words")
    return metadata


STATIC_NOT_EXECUTABLE = "Admission: NOT_AGENT_EXECUTABLE"


def _admitted_index() -> dict[str, list[dict[str, Any]]]:
    """Accession -> every admitted assessment row, from the trusted catalog now (empty without trusted pins)."""
    try:
        from pca_research_agent.analysis.data_catalog import admitted_summaries

        rows = admitted_summaries()
    except Exception:  # no pins or unreadable evidence: cards keep their static text
        return {}
    index: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        index.setdefault(row["dataset_id"].split(":", 1)[-1].casefold(), []).append(row)
    return index


def _with_live_admission(metadata: dict[str, Any], text: str, admitted: dict[str, list[dict[str, Any]]]) -> str:
    """Cards were written before later admissions (S-26 diagnosis: the GSE70768 card read NOT_AGENT_EXECUTABLE after
    UA-0007 admitted it). Card keywords include related releases, so the card's own status is kept and the admitted
    accessions it mentions are listed separately, each with its own assessment and uses."""
    if metadata.get("kind") != "database" or STATIC_NOT_EXECUTABLE not in text:
        return text
    rows = [row for k in dict.fromkeys(k.casefold() for k in metadata.get("keywords", [])) for row in admitted.get(k, [])]
    if not rows:
        return text
    uses = "; ".join(f"{row['dataset_id']} ({row['assessment_id']}: {', '.join(row['methods'])})" for row in rows)
    line = next(l for l in text.splitlines() if l.startswith(STATIC_NOT_EXECUTABLE))
    return text.replace(line, line + "\nRelated accessions admitted in the current catalog: " + uses + ". These may be a "
                        "different release or resource from this card; confirm the identity the question names, then "
                        "call pca_find_data(dataset=...).")


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", value.casefold()))


def retrieve_skills(
    query: str | None = None, kind: str | None = None, name: str | None = None,
) -> dict[str, Any]:
    """Return a named card, an index, or token-overlap matches with three texts."""
    if kind in {"index", "all", ""}:
        kind = None  # hosts ask for "the index" this way (PCa-Bench v1); omitting kind lists it
    if kind is not None and kind not in {"task", "database"}:
        raise ValueError("kind must be 'task' or 'database'; omit kind to list the whole index")
    cards = []
    for path in sorted(package_directory("skills").glob("*/SKILL.md")):
        text = path.read_text(encoding="utf-8")
        metadata = read_skill(text)
        if metadata["name"] != path.parent.name:
            raise ValueError(f"Skill name does not match directory: {path.parent.name}")
        cards.append((metadata, text))
    admitted = _admitted_index() if any(m["kind"] == "database" for m, _ in cards) else {}
    cards = [(meta, _with_live_admission(meta, text, admitted)) for meta, text in cards]
    if name is not None:
        for metadata, text in cards:
            if metadata["name"] == name and (kind is None or metadata["kind"] == kind):
                return {**metadata, "text": text}
        raise ValueError(f"Unknown skill name: {name!r}" + (f" for kind {kind!r}" if kind else ""))
    candidates = [(meta, text) for meta, text in cards if kind is None or meta["kind"] == kind]
    tokens = _tokens(query or "")
    if tokens:
        # Rare words and accessions decide the ranking; words shared by many cards ("prostate",
        # "expression") barely count (final test: a GSE70768 question did not surface its card).
        card_tokens = {meta["name"]: _tokens(" ".join((meta["name"], meta["description"], " ".join(meta["keywords"]))))
                       for meta, _ in cards}
        frequency = {}
        for words in card_tokens.values():
            for word in words:
                frequency[word] = frequency.get(word, 0) + 1

        def weight(word):
            if re.fullmatch(r"(gse|gsm|phs|egas|prjna)\d+|cohort\d+", word):
                return 20
            count = frequency.get(word, 0)
            return 6 if count <= 2 else 3 if count <= 6 else 1

        def score(card):
            meta, _ = card
            named = _tokens(meta["name"]) <= tokens  # the query names this card
            return sum(weight(word) for word in tokens & card_tokens[meta["name"]]) + (10 if named else 0)
        candidates = sorted((c for c in candidates if score(c)),
                            key=lambda c: (-score(c), c[0]["status"] != "VERIFIED_SOURCE", c[0]["name"]))
    else:
        candidates.sort(key=lambda c: (c[0]["status"] != "VERIFIED_SOURCE", c[0]["name"]))
    matches = [{key: meta[key] for key in ("name", "kind", "status", "description")}
               for meta, _ in candidates]
    return {"matches": matches,
            "skills": [{"name": meta["name"], "text": text}
                       for meta, text in candidates[:3]] if tokens else []}
