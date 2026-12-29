# Prostate-cancer knowledge

Runtime source of truth: [packaged catalog](../src/pca_research_agent/decomposition/pca_knowledge.json).
The [retriever](../src/pca_research_agent/decomposition/knowledge.py) selects relevant cards
from the validated intent and annotates applicable candidate branches in the same MCP intake.
Do not maintain a second copy here.

Initial coverage: disease state, treatment timing, endpoint identity, specimen/statistical
unit and experimental-model translation. Each card separates sourced facts from project
planning policy and includes pitfalls, source locators and refresh conditions. Version,
review date and content hash accompany every response. This is author-reviewed, not
expert-certified; publication status checks remain NOT_CHECKED.

This is not prescribing guidance, a data catalog, patient-relation database or Passport.
No comprehensive disease-knowledge claim. `curation/` remains reserved for unverified
proposals; do not copy whole papers here. See [acceptance](../docs/validation/SECTION_3_ACCEPTANCE.md).
