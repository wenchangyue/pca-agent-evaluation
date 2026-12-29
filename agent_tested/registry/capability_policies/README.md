# Capability Selection Policies

`selection.json` adds task-applicability constraints without mutating an already
published `CapabilityDescriptor`. The Registry binds every policy to one exact
`capability_id@version`, the Capability catalog version, and a canonical JSON
SHA-256 used by retrieval results.

The descriptor remains the source of execution metadata. This policy layer only
decides whether that exact implementation is applicable to a reviewed question
node. A rejected candidate remains auditable and cannot be selected by
`ResearchPlanBuilder`.

Every Playbook-facing Capability version must appear either in `policies` or in
`unconstrained_capabilities`. The latter is an exact-version, reason-bearing
declaration reserved for descriptors that explicitly support every subject and
question type; setting a wildcard on a new descriptor does not bypass this
Registry gate.

Context constraints are also fail-closed. The observed status must equal
`required_status`, and every observed value must belong to `allowed_values`.
Thus a TP53 Intent with `BCR` plus `PFS`, an inferred PFS endpoint, or an
unresolved endpoint cannot select the PFS-only implementation.
