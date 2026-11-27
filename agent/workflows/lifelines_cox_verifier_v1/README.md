# Optional lifelines Cox verifier v1

This workflow reads an already approved `pca.survival.tp53_pfs@0.1.0`
analysis. It verifies the source Artifact hashes, installs the exact approved
`lifelines 0.30.3` wheel in a temporary `uv` environment, refits the fixed
primary and adjusted Cox models, and writes an immutable PASS/BLOCKED bundle.

It is pipeline-internal. It does not replace R `survival`, does not alter the
source analysis, is not a default dependency, and cannot enter ClaimLedger.
