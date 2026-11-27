# Tests

This is a command reference, not a work order. D-253 requires affected checks only;
document cleanup does not justify a full suite or known-gene scientific replay.
Engineering passes cannot establish candidate discovery or biological validity.

| Directory | Purpose |
| --- | --- |
| `unit/` | Contracts, state transitions and individual validators |
| `integration/` | Interface and component interaction; some live tests |
| `end_to_end/` | Product-level synthetic execution |
| `fixtures/` | Fixed test inputs; synthetic evidence is not scientific evidence |

Randomized tests and simulations use seed 42 unless reproducing an explicitly
approved different seed.

## Portable offline lane

After `uv sync --frozen --group dev`, run all four shards sequentially:

For an OS-level network-denied run, prepare the tokenizer data first while public
dependency downloads are allowed. Installing the Python package does not install
its vocabulary. Keep the same cache location in the test environment:

```bash
export DATA_GYM_CACHE_DIR="$PWD/tmp/tiktoken-cache"
uv run --frozen python -c 'import tiktoken; tiktoken.get_encoding("o200k_base")'
```

This downloads the 3,613,922-byte public vocabulary, not a model/API request.
The installed tokenizer verifies SHA256
`446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d`.
Do not replace the tokenizer with a mock to make an offline acceptance pass.

```bash
for shard in 0 1 2 3; do
  uv run python scripts/run_portable_tests.py \
    --shard-index "$shard" --shard-count 4 \
    --scope-output "tmp/portable-tests/scope-$shard.json" \
    --junitxml "tmp/portable-tests/junit-$shard.xml" || break
done
```

The [scope configuration](../config/portable_test_scope.json) explicitly excludes
local-fixture, local-state and live/environment-dependent tests. The runner
rejects stale exclusions, missing JUnit identities, failures and unexpected skips.
All four shards must pass; one passing shard is not a complete portable run.

The [validation report](../docs/validation/PORTABILITY_AND_REGISTRY_IMPACT_2026-09-11.md)
records measured coverage and limitations. This lane has been checked on isolated
source exports using local dependencies; do not infer fresh-install or remote
Linux/GitHub Actions verification.

## Full local regression and live tests

Some tests require historical `runs/` packages that are not tracked in Git.
A fresh clone cannot reproduce the full local suite without those exact inputs.
See [local regression evidence](../docs/validation/REGRESSION_REPAIR_2026-09-10.md)
and [portability limits](../docs/validation/CI_PORTABILITY_LIMITATIONS_2026-09-10.md).

Do not fabricate missing fixtures or count excluded tests as passing. Inspect the
specific test's requirements before running it. Live PubMed, provider and
cBioPortal/R paths are separate opt-in checks requiring the applicable task
authorization, credentials and data-admission gates.

For documentation-only changes:

```bash
uv run python scripts/validate_project_governance.py
uv run pytest tests/unit/test_project_governance.py -q
```
