"""Bounded, content-based cache of successful JSON Schema self-checks.

Only metaschema validation is reused. Callers still construct their ordinary
validator and validate every instance. No filesystem path or artifact identity
is used as a cache key, and errors are never cached.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from copy import deepcopy
from threading import RLock
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.validators import validator_for

_MAX_ENTRIES = 512
_SUCCESSFUL_CHECKS: OrderedDict[tuple[Any, ...], None] = OrderedDict()
_LOCK = RLock()


def require_format_support() -> None:
    """Reject incomplete installs instead of silently ignoring admission formats."""
    missing = {"date-time", "uri"}.difference(Draft202012Validator.FORMAT_CHECKER.checkers)
    if missing:
        raise RuntimeError(
            "Required JSON Schema format validators are missing: "
            + ", ".join(sorted(missing))
            + ". Install the project's locked jsonschema[format-nongpl] dependencies."
        )


def _is_json(value: Any) -> bool:
    """Avoid conflating Python extensions (tuple, non-string keys) with JSON."""
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_is_json(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _is_json(item) for key, item in value.items())
    return False


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def check_schema(schema: Any, validator_class: Any = Draft202012Validator) -> None:
    """Check a schema, reusing successful checks for identical built-in semantics.

    Custom validator classes and non-JSON Python inputs retain their exact
    original behavior. Changes to the built-in metaschema, check method,
    keyword validators, type checker or format checkers invalidate cache keys.
    The lock also prevents duplicate expensive checks during concurrent loads.
    """
    if validator_class is not Draft202012Validator:
        validator_class.check_schema(schema)
        return
    try:
        cacheable = _is_json(schema)
    except RecursionError:
        cacheable = False
    if not cacheable or validator_for(validator_class.META_SCHEMA) is not validator_class:
        validator_class.check_schema(schema)
        return

    # A caller may later mutate its dictionary. Validate the same independent
    # snapshot that supplied the key, never one version under another's key.
    snapshot = deepcopy(schema)
    key = (
        validator_class,
        getattr(validator_class.check_schema, "__func__", validator_class.check_schema),
        _canonical(validator_class.META_SCHEMA),
        validator_class.TYPE_CHECKER,
        tuple(validator_class.VALIDATORS.items()),
        validator_class.FORMAT_CHECKER,
        tuple(validator_class.FORMAT_CHECKER.checkers.items()),
        _canonical(snapshot),
    )
    try:
        hash(key)
    except TypeError:
        # Applications may install valid but unhashable keyword/format callables.
        # Their schemas remain supported; only the optional cache is bypassed.
        validator_class.check_schema(snapshot)
        return
    with _LOCK:
        if key in _SUCCESSFUL_CHECKS:
            _SUCCESSFUL_CHECKS.move_to_end(key)
            return
        # The snapshot preserves insertion order, so invalid-schema errors
        # retain the same ordering and paths as the uncached library call.
        validator_class.check_schema(snapshot)
        _SUCCESSFUL_CHECKS[key] = None
        if len(_SUCCESSFUL_CHECKS) > _MAX_ENTRIES:
            _SUCCESSFUL_CHECKS.popitem(last=False)
