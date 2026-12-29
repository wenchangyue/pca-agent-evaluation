# SPOP–ERG mutual-exclusivity workflow

This experimental workflow tests one prespecified molecular relationship in one public
prostate-cancer cohort. It is a reusable implementation example for the `genomic_analysis`
Capability class, not the product boundary.

The Python runtime downloads only the required cBioPortal API slices, validates cohort and
gene identity, and creates a tumor-level binary matrix. `analyze.R` reads that matrix and
exports the contingency table, statistics and figure Source Data. `plot.R` reads only the
exported Source Data and statistics, then creates PDF/PNG figures and a figure legend.

The deterministic stage ends at `SCIENTIFIC_REVIEW_REQUIRED`. A separate host-model review
must approve cohort identity, method, statistics, biological plausibility, artifact integrity,
claim boundary and reproducibility before the result can enter reporting.

The workflow must not be used to claim mechanism, prognosis, treatment response or clinical
utility.
