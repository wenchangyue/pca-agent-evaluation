# TP53–PFS survival workflow

This experimental workflow tests one prespecified time-to-event association in the
TCGA-PRAD PanCancer Atlas cBioPortal study. It is a reusable implementation of the
`survival_analysis` Capability class, not a statement that all survival questions share
this endpoint, exposure, cohort, or model.

The Python runtime retrieves only the registered study, sample list, TP53 mutations,
patient clinical attributes, and ERG structural variants needed by the workflow. It
validates identity, one-patient-per-row structure, endpoint coding, mutation definitions,
and missingness before R runs.

`analyze.R` fits the prespecified univariable Cox model, performs the Schoenfeld-residual
proportional-hazards check, creates Kaplan–Meier and at-risk Source Data, and runs a
complete-case sensitivity model adjusted for age, pathological T stage, and ERG status.
`plot.R` reads only exported Source Data and creates the PDF/PNG figure and figure legend.

The workflow stops at `SCIENTIFIC_REVIEW_REQUIRED`. It must not relabel cBioPortal PFS as
biochemical recurrence-free survival or claim causality, clinical prediction, treatment
response, or clinical utility.
