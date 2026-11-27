<!-- REFERENCE_ONLY: D-255 -->
# Local evaluation runners

- `worker.sh`: local-model worker over a job list (A/B through `same_llm_compare.py`, C through
  `biomni_eval1_runner.py`), detached with `nohup` and kept awake with `caffeinate -ims -w <pid>`.
- `gpt_lanes.sh`: subscription GPT-host lanes for a benchmark round.
- `run_split.py`: the full local test suite in four parallel groups (`seconds=… failures=…`).

Outputs go to `~/pca_agent_eval/` (outside the repository; the scratchpad is cleared on restart).
Ollama for 3 parallel requests: `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 OLLAMA_NUM_PARALLEL=3 ollama serve`.

External folders (outside the repository on purpose; not part of the product):
- `external/biomni_compare/` (git-ignored; moved from `~/biomni_compare` on 2026-10-21): the Biomni
  comparison system (D-268), about 15 GB. Contents: `src/` is the
  Biomni repository at commit `400c1f3` (Apache-2.0), `.venv/` its Python 3.11 environment,
  `data/` its 14 GB data lake, `benchmark_hidden/` its bundled benchmark answers (moved out of
  `data/` so Biomni cannot read them; the runner refuses if they return), and `work/` its working
  directory. Delete it only after the last head-to-head round.
- `~/pca_agent_eval/`: run outputs, scores, tasks and assessment staging scripts.
