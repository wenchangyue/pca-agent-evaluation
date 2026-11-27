"""Value-free diagnostics for host-supplied contract validation failures."""
from collections.abc import Mapping


def key_error(label, payload, required, optional=()):
    """Describe exact contract keys without including any supplied values."""
    required, optional = set(required), set(optional)
    contract = f"Required keys: {sorted(required)}; optional keys: {sorted(optional)}"
    if not isinstance(payload, Mapping):
        return f"{label} must be an object. {contract}"
    return (f"{label}: missing keys: {sorted(required - payload.keys())}; "
            f"unexpected keys: {sorted(payload.keys() - required - optional, key=str)}. {contract}")


def schema_error(error):
    """Render a jsonschema error using schema constraints, never instance values."""
    field = ".".join(map(str, error.absolute_path)) or "payload"
    rule, expected = error.validator, error.validator_value
    if rule in {"required", "additionalProperties"}:
        schema = error.schema
        return key_error(field, error.instance, schema.get("required", ()),
                         set(schema.get("properties", ())) - set(schema.get("required", ())))
    if rule == "type":
        return f"{field}: expected type {expected}"
    if rule == "enum":
        return f"{field}: allowed values: {expected}"
    if rule == "const":
        return f"{field}: required value: {expected}"
    if rule in {"anyOf", "oneOf"}:
        return f"{field}: must match {rule} alternatives: " + "; ".join(
            schema_error(child) for child in error.context)
    if rule in {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength",
                "maxLength", "minItems", "maxItems", "pattern", "format", "uniqueItems"}:
        return f"{field}: expected {rule}={expected}"
    if rule == "not" or error.schema is False:
        return f"{field}: field or combination is not permitted by the parameter contract"
    return f"{field}: must satisfy {rule}; copy the exact returned contract"
