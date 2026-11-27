"""Resolve immutable registry/schema assets in a checkout or installed wheel."""
from __future__ import annotations

import atexit
from contextlib import ExitStack
from functools import cache, lru_cache
from importlib.resources import as_file, files
from pathlib import Path

_RESOURCE_CONTEXT = ExitStack()
atexit.register(_RESOURCE_CONTEXT.close)


@lru_cache(maxsize=1)
def resource_root() -> Path:
    """Prefer this source checkout; otherwise materialize packaged assets.

    Keep extracted package resources alive for the process lifetime so callers
    may safely retain paths. Never select a registry from the caller's cwd.
    """
    checkout = Path(__file__).resolve().parents[2]
    if (checkout / "registry").is_dir() and (checkout / "schemas").is_dir():
        return checkout
    return _RESOURCE_CONTEXT.enter_context(
        as_file(files("pca_research_agent").joinpath("_resources"))
    )


@cache
def package_directory(name: str) -> Path:
    """Materialize a package resource directory for the process lifetime."""
    return _RESOURCE_CONTEXT.enter_context(
        as_file(files("pca_research_agent").joinpath(name))
    )
