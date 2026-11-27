"""Label preserved legacy entry contracts without deselection or weakened assertions."""

import pytest


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        filename = item.path.name
        if filename.startswith(("test_research_task_coordinator", "test_research_task_control_store")):
            item.add_marker(pytest.mark.legacy_action_gate)


@pytest.fixture
def fixed_production_profile_clock(monkeypatch):
    """Pin only the pricing clock for tests whose CLI/replay has no today hook."""
    from datetime import UTC, datetime

    from pca_research_agent.providers import production_profile

    class Clock:
        @staticmethod
        def now(tz):
            return datetime(2026, 9, 18, tzinfo=UTC)

    monkeypatch.setattr(production_profile, "datetime", Clock)
