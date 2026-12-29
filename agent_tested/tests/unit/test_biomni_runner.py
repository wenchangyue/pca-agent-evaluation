import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = _load("biomni_eval1_runner", "scripts/eval/biomni_eval1_runner.py")
harness = _load("same_llm_compare_for_runner", "scripts/eval/same_llm_compare.py")


def test_prompt_matches_codex_arm_boundary():
    assert runner.BENCHMARK_INSTRUCTIONS == harness.BENCHMARK_INSTRUCTIONS
    assert runner.BENCHMARK_BOUNDARY == harness.BENCHMARK_BOUNDARY
    text = runner.prompt("Q?")
    assert text.startswith("Q?") and harness.BENCHMARK_BOUNDARY in text


def test_worker_environment_drops_credentials(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sentinel")
    monkeypatch.setenv("OPENAI_API_KEY", "sentinel")
    env = runner.clean_env()
    assert not set(runner.SENTINEL_KEYS) & set(env)


def test_hanging_worker_is_killed_and_recorded(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "biomni_data" / "benchmark" / "hle").mkdir(parents=True)
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": "E1_r1", "question": "Q?"}]))
    monkeypatch.setattr(runner, "worker_command",
                        lambda args: [sys.executable, "-c", "import time; time.sleep(60)"])
    runner.main(["--tasks", str(tasks), "--out", str(tmp_path / "out"), "--model", "m",
                 "--data", str(data), "--max-minutes", "0.02"])
    record = json.loads((tmp_path / "out/E1_r1/C/run.json").read_text())
    assert record["timed_out"] is True and record["exit"] == 124
    assert (tmp_path / "out/E1_r1/C/ANSWER.md").read_text() == ""
    assert "Do not read" in (tmp_path / "out/E1_r1/C/QUESTION.txt").read_text()


def test_refuses_when_benchmark_files_present(tmp_path):
    data = tmp_path / "data"
    (data / "biomni_data" / "benchmark" / "hle").mkdir(parents=True)
    (data / "biomni_data" / "benchmark" / "hle" / "answers.json").write_text("{}")
    tasks = tmp_path / "tasks.json"
    tasks.write_text("[]")
    try:
        runner.main(["--tasks", str(tasks), "--out", str(tmp_path / "out"), "--model", "m", "--data", str(data)])
    except SystemExit as exit_:
        assert "benchmark files" in str(exit_)
    else:
        raise AssertionError("expected refusal")


def test_site_network_env_is_opt_in(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:11500")
    monkeypatch.setenv("https_proxy", "http://proxy:3128")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sentinel")
    assert "OLLAMA_HOST" not in runner.clean_env()
    env = runner.clean_env(site_network=True)
    assert env["OLLAMA_HOST"] == "127.0.0.1:11500" and "ANTHROPIC_API_KEY" not in env
