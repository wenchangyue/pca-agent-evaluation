"""Fast certificate invalidation tests; these are not scientific evidence."""

import subprocess
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import pca_research_agent.task_completion.abstract_terminal as terminal
from pca_research_agent.task_completion.terminal import ResearchTaskTerminalDecisionStore


def test_closure_and_reservations_share_reentrant_process_lock(tmp_path):
    root = tmp_path / "runs"
    store = ResearchTaskTerminalDecisionStore(root)
    task = "fixture-task"
    path = store._state_directory(task) / "current.lock"
    probe = "import fcntl,sys; f=open(sys.argv[1], 'r+'); fcntl.flock(f.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB)"
    def attempt():
        return subprocess.run([sys.executable, "-c", probe, str(path)], capture_output=True, timeout=5, check=False)
    with store.execution_lock(task_id=task):
        with ResearchTaskTerminalDecisionStore(root).execution_lock(task_id=task):
            assert attempt().returncode != 0
        assert attempt().returncode != 0
    assert attempt().returncode == 0


@pytest.mark.parametrize("component", ["task_completion", "state", "terminals"])
def test_dangling_terminal_links_cannot_redirect_writes(tmp_path, component):
    root = tmp_path / "runs"
    task = root / "fixture-task"
    task.mkdir(parents=True)
    outside = tmp_path / "must-not-be-created"
    if component == "task_completion":
        link = task / component
    else:
        (task / "task_completion").mkdir()
        link = task / "task_completion" / component
    link.symlink_to(outside)
    store = ResearchTaskTerminalDecisionStore(root)
    with pytest.raises(ValueError, match="symlink"):
        if component == "terminals":
            store._terminal_directory("fixture-task", "research_task_terminal_" + "a" * 16)
        else:
            with store.execution_lock(task_id="fixture-task"):
                raise AssertionError("Linked directory must not be locked or created")
    assert not outside.exists()


def test_source_reuse_is_scoped_and_invalidated_by_bytes_and_permissions(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    task = root / "fixture-task"
    task.mkdir(parents=True)
    source = task / "source.json"
    source.write_text("one")
    source.chmod(0o600)
    calls = []

    def reconstruct(*args):
        calls.append(source.read_bytes())
        return {"value": source.read_text()}

    monkeypatch.setattr(terminal, "_uncached_sources", reconstruct)

    @terminal._source_read_operation
    def operation():
        first = terminal._sources(root, "fixture-task", "fixture-report")
        first["value"] = "caller mutation"
        assert terminal._sources(root, "fixture-task", "fixture-report") == {"value": "one"}
        assert len(calls) == 1
        source.write_text("two")
        assert terminal._sources(root, "fixture-task", "fixture-report") == {"value": "two"}
        assert len(calls) == 2
        source.chmod(0o400)
        terminal._sources(root, "fixture-task", "fixture-report")
        assert len(calls) == 3

    operation()
    terminal._sources(root, "fixture-task", "fixture-report")
    assert len(calls) == 4 and terminal._SOURCE_READS.get() is None
    source.chmod(0o600)

    def drifting(*args):
        source.write_text("changed during reconstruction")
        return {"value": "old"}

    monkeypatch.setattr(terminal, "_uncached_sources", drifting)

    @terminal._source_read_operation
    def rejected():
        return terminal._sources(root, "fixture-task", "fixture-report")

    with pytest.raises(ValueError, match="changed during"):
        rejected()
    assert terminal._SOURCE_READS.get() is None
    source.unlink()
    source.symlink_to(task / "missing")
    with pytest.raises(ValueError, match="Linked input"):
        rejected()


@pytest.mark.parametrize("pending", ["control", "model", "network"])
def test_unresolved_execution_cannot_reach_final_confirmation(monkeypatch, tmp_path, pending):
    class Control:
        def __init__(self, root):
            pass

        @contextmanager
        def read_state(self, task_id):
            yield SimpleNamespace(events=[], session=None,
                                  pending_action_intent=object() if pending == "control" else None)

        def _project(self, *args):
            return SimpleNamespace(pending=object() if pending == "model" else None)

        def _network_rows(self, state):
            return [{"result": None}] if pending == "network" else []

        def confirmed_boundary(self, task_id):
            raise AssertionError("Unresolved execution must not reach a final boundary")

    monkeypatch.setattr(terminal, "TaskBudgetControlStore", Control)
    with pytest.raises(ValueError, match="Unresolved execution"):
        terminal._confirmed_boundary(tmp_path, "fixture-task")
