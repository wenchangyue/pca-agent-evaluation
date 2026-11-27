# Failed Claim Direction review source fixture

This is a byte-identical, minimal source subset from the local real NEPC run
`nepc-definition-query-semantic-pilot-20260813`. Its Proposal contains 130
claim/record pairs across 10 inner workflows; its Review exhausted the permitted
attempts. It is not an approved scientific result or a new execution authority.

`manifest.json` pins all 66 copied file hashes, including the original empty
control lock. Tests copy these files into private temporary directories; no test
requires the original, untracked `runs/` tree. The fixture retains the original
control chain, its directly referenced authorization artifacts, model provenance
and stage-specific attempt IDs. It excludes unneeded raw literature data and
unreferenced outputs from the historical task.

Fault-injection tests may alter temporary copies only. No approved happy-path
variant is supplied. Content mapping remains PENDING_REAL_CLAIM_DIRECTION.
No publication or redistribution release is authorized by this local fixture.
