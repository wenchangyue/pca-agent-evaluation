# Capability Registry Changelog

## 0.26.0

- Added `pca.recipe.cohort_selection@0.1.0` as EXPERIMENTAL in `cohort_validation`.
- Added `pca.recipe.genomic_association@0.1.0` as EXPERIMENTAL in `genomic_analysis`.
- Added `pca.recipe.survival_cox@0.1.0` as EXPERIMENTAL in `survival_analysis`.
- Added `pca.recipe.differential_expression@0.1.0` as EXPERIMENTAL in `bulk_analysis`.
- Added `pca.recipe.preranked_enrichment@0.1.0` as EXPERIMENTAL in `enrichment_analysis`.
- Added `pca.recipe.single_cell_preprocess@0.1.0` as EXPERIMENTAL in `single_cell_analysis`.
- Marked bulk_analysis, cohort_validation, enrichment_analysis and single_cell_analysis as REGISTERED_IMPLEMENTATION; admission is unchanged.
- Added exact-version unconstrained selection declarations for the six parameterized recipes; selection registry is 0.26.0.
- Added eight content-lock entries while retaining every existing entry.

## 0.25.0

- Added a separate, hash-bound Capability selection-policy Registry without
  mutating published Capability descriptors.
- Required every Playbook-facing implementation to have either an exact-version
  selection policy or an exact-version unconstrained declaration with a reason.
- Bound `pca.survival.tp53_pfs@0.1.0` to a TP53 question node and the explicit
  PFS endpoint; BCR and other endpoints fail closed.
- Bound `pca.genomics.spop_erg_mutual_exclusivity@0.1.0` to question nodes that
  request genomic analysis under an Intent containing both SPOP and ERG; the
  fallback intent extractor now recognizes mutual exclusivity as genomic.
- Capability retrieval now records structured rejection reasons instead of
  offering a class-only but task-inapplicable implementation.

## 0.24.0

- Added pipeline-internal `integrated_research_report_assembly` and
  `pca.reporting.integrated_research_report_assembly@0.1.0 / EXPERIMENTAL`.
- E2m fully reverifies the approved E2j, E2k, and E2l terminals and proves that
  the E2k output ClaimLedger is the exact adjacent successor of the E2j source
  ledger after atomically appending one inference-hypothesis pair.
- Every ACTIVE output-ledger record must be covered. The approved E2j report and
  E2l block are retained exactly in deterministic sections without rewriting or
  upgrading the association-level inference or untested hypothesis.
- The integrated report remains `PARTIAL`. Abstract, Discussion, conclusion,
  causal, clinical, hypothesis-validation, ResearchPlan-alignment, and
  ResearchTask-completion permissions remain closed.

## 0.23.0

- Added pipeline-internal `inference_hypothesis_report_consumption` and
  `pca.reporting.claim_ledger_inference_hypothesis_consumption@0.1.0 /
  EXPERIMENTAL`.
- E2l requires one exact ACTIVE `INFERENCE` and its linked ACTIVE `HYPOTHESIS`
  from the latest verified ClaimLedger, plus one unique fully verified E2k
  terminal whose two records match byte for byte.
- The fixed block retains both full records, source statements and conflict
  context, shared scope, limitations, boundaries, falsification, uncertainty,
  testable prediction, validation plan, provenance, association-only strength,
  and `UNTESTED` status.
- Integrated report assembly is only the next eligible gate. Whole-report,
  abstract/Discussion/conclusion, causal, clinical, and ResearchTask-completion
  permissions remain closed.

## 0.22.0

- Added pipeline-internal `cross_source_inference_admission` and
  `pca.claim_ledger.cross_source_inference_admission@0.1.0 / EXPERIMENTAL`.
- E2k requires one fully reverified, researcher-approved E2j partial report
  whose source snapshot is still the latest ClaimLedger version.
- At least one exact evidence statement and one exact analysis statement must
  support the proposal; source scopes, all selected-block limitations, analysis
  claim boundaries, conflicts, falsification conditions, and validation plans
  remain explicit.
- Source-reported statements, the Agent-derived association-level inference,
  and the separate untested hypothesis cannot be conflated. The reviewed
  INFERENCE/HYPOTHESIS pair is appended atomically after researcher approval.
- Causal or clinical upgrades, abstract/conclusion generation, ResearchPlan
  alignment, and ResearchTask completion remain closed.

## 0.21.0

- Added pipeline-internal `combined_research_report_assembly` and
  `pca.reporting.combined_research_report_assembly@0.1.0 / EXPERIMENTAL`.
- E2j requires complete approved E2f and E2i block sets for every ACTIVE
  eligible record in one latest verified ClaimLedger snapshot, with at least
  one evidence record and one `ANALYSIS_RESULT`.
- Literature evidence and analysis results remain in separate deterministic
  sections. Exact statements, scopes, result roles, actual sample/event/group
  counts, QC, figures, Source Data, methods, limitations, boundaries, and
  per-content-unit provenance are retained.
- Cross-source narrative or inference, inference/hypothesis admission,
  ResearchPlan execution alignment, abstract/conclusion generation, causal or
  clinical claims, and ResearchTask completion remain closed.

## 0.20.0

- Added pipeline-internal `analysis_result_report_consumption` and
  `pca.reporting.claim_ledger_analysis_result_consumption@0.1.0 / EXPERIMENTAL`.
- E2i consumes one `ACTIVE ANALYSIS_RESULT` only from the latest verified
  immutable ClaimLedger and requires one unique, fully reverified E2h terminal
  manifest with an exactly matching record.
- The deterministic `ANALYSIS_RESULTS` block preserves the normalization
  profile, statement, scope, cohort, analysis unit, endpoint or outcome,
  primary and secondary result roles, actual sample and event counts, QC,
  figures, Source Data, method provenance, limitations, claim boundary, report
  eligibility, and provenance.
- Secondary-result promotion, field omission, the current E2g evidence-only
  assembler, whole-report generation, abstract or causal conclusions, clinical
  utility, clinical recommendations, and ResearchTask completion remain closed.

## 0.19.0

- Added pipeline-internal `analysis_result_claim_ledger_admission` and
  `pca.claim_ledger.analysis_result_admission@0.1.0 / EXPERIMENTAL`.
- E2h admits only complete approved terminal bundles from the registered
  SPOP–ERG and TP53–PFS workflows after deterministic workflow-specific
  normalization, independent review, and explicit researcher confirmation.
- It preserves exact cohort, endpoint or outcome, primary and secondary result
  roles, actual `n` and event counts, QC, method provenance, figures, Source
  Data, reviewed limitations, and the claim boundary.
- Secondary-result promotion, source-statement rewriting, inference or
  hypothesis admission, causal conclusions, clinical utility, clinical
  recommendations, and evidence-only E2f/E2g consumption remain closed.

## 0.18.0

- Added pipeline-internal `research_report_assembly` and
  `pca.reporting.research_report_assembly@0.1.0 / EXPERIMENTAL`.
- E2g requires one approved E2f block for every ACTIVE eligible record in the
  latest verified task ClaimLedger snapshot and rejects mixed snapshots,
  duplicate records, or duplicate statement-and-scope pairs.
- It emits deterministic JSON and Markdown as a `PARTIAL`, `EVIDENCE_ONLY`
  ResearchReport with content-unit provenance, citation and numeric-token
  traceability, retained limitations, and explicit uncompleted branches.
- Full ResearchTask completion, analysis-result/inference/hypothesis admission,
  abstract conclusions, causal conclusions, clinical utility, and clinical
  recommendations remain closed.

## 0.17.0

- Added pipeline-internal `claim_ledger_report_consumption` and
  `pca.reporting.claim_ledger_evidence_consumption@0.1.0 / EXPERIMENTAL`.
- E2f consumes one `ACTIVE` E2e record only from the latest verified immutable
  task ClaimLedger snapshot.
- The structured evidence block preserves the exact statement, scope, evidence,
  certainty, limitations, disclosures, permitted section, and provenance.
- Whole-report drafting, abstract or conclusion placement, causal conclusions,
  clinical utility, and clinical recommendations remain closed.

## 0.16.0

- Added pipeline-internal `evidence_claim_ledger_admission` and
  `pca.claim_ledger.evidence_admission@0.1.0 / EXPERIMENTAL`.
- Admission accepts only an approved E2d2 terminal result and preserves the
  exact reviewed E2d1 statement, E2d2 target, certainty, PMID set, evidence
  spans, and upstream limitations.
- Independent review and explicit researcher confirmation are required before
  an immutable, cumulative task ClaimLedger snapshot is appended.
- Causal claims, clinical utility, clinical recommendations, analysis results,
  inferences, hypotheses, and abstract conclusions remain closed.

## 0.15.0

- Added pipeline-internal `evidence_grade_certainty_assessment` and
  `pca.evidence.grade_certainty_assessment@0.1.0 / EXPERIMENTAL`.
- Bound outcome-level GRADE to the approved E2d1/E2d0/ROBINS-E chain.
- Kept causal, clinical, and ClaimLedger admission behind later gates.

## 0.14.0

- Added `pca.evidence.synthesis_execution@0.1.0 / EXPERIMENTAL` as the
  first registered implementation of the Playbook `evidence_synthesis` class.
- Meta-analysis mode reports common-effect inverse-variance and random-effects
  REML/Knapp-Hartung results together, independently recalculates the common
  effect, and never selects a primary model from the heterogeneity test.
- Structured mode preserves every included study without pooling or
  significance/majority vote counting.
- E2d1 still does not assess GRADE certainty, finalize applicability, make a
  causal conclusion, or admit claims to ClaimLedger.

## 0.13.0

- Added pipeline-internal
  `pca.evidence.body_of_evidence_assembly@0.1.0`.
- It binds one complete approved E2c3 batch, structures source-linked effect
  data, maps applicability, validates a synthesis plan, and requires
  independent review plus researcher confirmation.
- It does not execute synthesis, assign GRADE certainty, form a body-level
  conclusion, or admit claims to ClaimLedger.

## 0.12.0 - 2026-07-30

- Added pipeline-internal `evidence_robins_e_domain_adjudication`.
- Added `pca.evidence.robins_e_domain_adjudication`
  `0.1.0 / EXPERIMENTAL`.
- Added E2c3 contracts for eight-scope ephemeral official-method reading,
  exact E2c2 difference resolution, source-draft evidence references,
  explicit researcher adjudication, and final single-study domain plus
  overall ROBINS-E judgements.

## 0.11.0 - 2026-07-30

- Added pipeline-internal `evidence_robins_e_domain_appraisal_draft`.
- Added `pca.evidence.robins_e_domain_appraisal_draft`
  `0.1.0 / EXPERIMENTAL`.
- Added a hash-bound ROBINS-E 2024 D1–D7 contract, sparse domain context,
  exact full-text evidence spans, two independent complete drafts, hash-only
  method-context receipts, and deterministic difference preservation.
- Final domain and overall judgements remain reserved for human adjudication;
  the runtime does not reproduce the official flowcharts or set
  `risk_of_bias_assessed = true`.

## 0.10.0 — 2026-07-30

- Added pipeline-internal `evidence_appraisal_target_dossier`.
- Added `pca.evidence.appraisal_target_dossier`
  `0.1.0 / EXPERIMENTAL`.
- Added a versioned Appraisal Target Contract bound to exact verified official
  method-material bytes.
- Added sparse section selection, exact evidence-span validation, independent
  scientific review, and explicit researcher target confirmation.
- Target confirmation remains separate from risk-of-bias domains,
  applicability, GRADE certainty, synthesis, domain adjudication, and
  ClaimLedger admission.

## 0.9.0 — 2026-07-29

- Added pipeline-internal `evidence_method_material_resolution`.
- Added `pca.evidence.official_method_material_resolution`
  `0.1.0 / EXPERIMENTAL`.
- Added a versioned Method Material Catalog. Only ROBINS-E 2024 has a
  runtime-fetch-verified binding; all other active methods fail closed as
  `PENDING_VERIFICATION`.
- Official PDFs are fetched only from catalog allowlists and stored in an
  external content-addressed cache. Run Artifacts contain metadata and hashes,
  not redistributed method files.
- Material resolution remains separate from risk-of-bias, applicability,
  GRADE certainty, evidence synthesis, human adjudication, and ClaimLedger
  admission.

## 0.8.0 — 2026-07-29

- Added pipeline-internal `evidence_full_text_method_resolution`.
- Added `pca.evidence.pubmed_full_text_method_resolution`
  `0.1.0 / EXPERIMENTAL`.
- Restricted acquisition to confirmed PMC Open Access XML with license,
  retraction, identity, XML-safety, size, provenance, and Artifact-integrity
  gates.
- Added a separate metadata-only Method Registry. Method questionnaires and
  final risk-of-bias judgements remain outside this capability.
- A `PARTIAL` or `BLOCKED` batch cannot enter formal appraisal by silently
  dropping unavailable or unresolved records.

## 0.7.0 — 2026-07-28

- Added pipeline-internal `evidence_appraisal_readiness`.
- Added `pca.evidence.pubmed_evidence_appraisal_readiness`
  `0.1.0 / EXPERIMENTAL`.
- Kept abstract classification and routing separate from full-text risk-of-bias,
  GRADE certainty, evidence synthesis, and ClaimLedger admission.

## 0.6.0 — 2026-07-28

- Added pipeline-internal `pca.evidence.pubmed_claim_direction_screening@0.1.0`.
- Added the `evidence_claim_direction_screening` class.
- Kept direction classification separate from evidence strength and ClaimLedger entry.

Registry descriptors are immutable by `(capability_id, version)`. A behavioral
change requires a new descriptor version and a changelog entry; historical run
Artifacts keep the exact version they used.

## 0.5.0 — 2026-07-28

- Recorded the human approval of `lifelines 0.30.3` only as an optional,
  on-demand Cox cross-implementation verifier.
- Added pipeline-internal class `survival_result_verification` and
  `pca.survival.cox_lifelines_verifier@0.1.0`.
- Kept `pca.survival.tp53_pfs@0.1.0` and R `survival` unchanged as the primary
  analysis.
- The optional verifier requires an approved source analysis, verifies source
  Artifact hashes, installs the pinned wheel in a temporary environment, and
  cannot change the primary result or enter ClaimLedger.

## 0.4.0 — 2026-07-28

- Added the experimental `pca.survival.tp53_pfs` implementation.
- Changed only the `survival_analysis` class to `REGISTERED_IMPLEMENTATION`.
- Bound the descriptor to a prespecified TCGA-PRAD cBioPortal PFS workflow with
  Cox proportional-hazards, endpoint, events-per-parameter, collinearity,
  artifact-integrity and scientific-review checks.
- This narrow implementation does not imply that general survival analysis,
  prognostic modeling or clinical validation is complete.

## 0.3.0 — 2026-07-28

- Added the experimental `pca.genomics.spop_erg_mutual_exclusivity` implementation.
- Changed only the `genomic_analysis` class to `REGISTERED_IMPLEMENTATION`.
- The implementation is intentionally narrow: one TCGA-PRAD SPOP–ERG workflow does not imply
  that mutation, copy-number, fusion or general genomic analysis is complete.

## 0.2.0 — 2026-07-28

- Added `evidence_relevance_screening`.
- Added `pca.evidence.pubmed_relevance_screening` `0.1.0 / EXPERIMENTAL`.
- Kept evidence search, citation identity, relevance, and later claim-direction
  assessment as separate capability boundaries.

## 0.1.0 — 2026-07-27

- Added the initial 48 capability classes derived from nine research playbooks.
- Added experimental PubMed evidence search and citation verification.
