"""Small source-backed context retrieval; no model calls or execution authority."""
from __future__ import annotations

import hashlib
import json
from importlib.resources import files

from pca_research_agent.decomposition.models import ResearchIntent


def knowledge_for_intent(intent: ResearchIntent) -> dict:
    raw = files(__package__).joinpath("pca_knowledge.json").read_bytes()
    catalog = json.loads(raw)
    cards = []
    for card in catalog["cards"]:
        match = card["match"]
        applicable = (
            match.get("always", False)
            or bool(set(match.get("question_types", [])) & set(intent.question_types))
            or bool(set(match.get("subject_types", [])) & {s.subject_type for s in intent.subjects})
            or any(getattr(intent.context, f).values for f in match.get("known_context", []))
            or any(
                {v.casefold() for v in getattr(intent.context, f).values} & set(values)
                for f, values in match.get("context_values", {}).items()
            )
        )
        if applicable:
            cards.append({k: v for k, v in card.items() if k != "match"})
    sources = {key for card in cards for key in card["source_ids"]}
    return {
        "version": catalog["version"], "content_sha256": hashlib.sha256(raw).hexdigest(),
        "reviewed_on": catalog["reviewed_on"], "review_status": catalog["review_status"],
        "cards": cards, "sources": {k: catalog["sources"][k] for k in sorted(sources)},
        "instructions": "Use applicable planning rules to choose and justify branches. "
        "Facts and project-derived policies are labeled separately. Unknown feasibility "
        "is not automatically a researcher question. Do not treat this pack as clinical "
        "advice, validated cohort metadata, Passport, or authority to execute.",
    }


def annotate_candidates(nodes: list[dict], knowledge: dict) -> list[dict]:
    """Attach only axis-relevant cards; keep candidate identity/order unchanged."""
    return [{**node, "domain_guidance_ids": [
        card["id"] for card in knowledge["cards"] if node["axis"] in card["axes"]
    ]} for node in nodes]
