"""The documented rules of both APIs, written down a second time.

This shares nothing with ``grammask.providers``: that module builds schemas, this
one only says whether a schema would be accepted.
"""

SCALARS = {"string", "number", "integer", "boolean", "null"}
ABOUT = {"title", "description"}
FORMATS = {"date-time", "time", "date", "duration", "email", "hostname", "ipv4", "ipv6", "uuid"}
NUMERIC = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"}
OPENAI = {
    "string": {"enum", "pattern", "format", "minLength", "maxLength"},
    "number": {"enum"} | NUMERIC,
    "integer": {"enum"} | NUMERIC,
    "boolean": {"enum"},
    "null": set(),
    "array": {"items", "minItems", "maxItems"},
    "object": {"properties", "required", "additionalProperties"},
}
ANTHROPIC = {
    **OPENAI,
    "string": {"enum", "pattern", "format"},  # lengths are accepted, but do nothing
    "number": {"enum"},
    "integer": {"enum"},
    "array": {"items", "minItems"},
}


def problems(schema: dict, provider: str) -> list[str]:
    found: list[str] = []
    openai = provider == "openai"
    allowed = OPENAI if openai else ANTHROPIC
    defs = schema.get("$defs", {})

    def check(node, path, root=False):
        if not isinstance(node, dict):
            found.append(f"{path}: {node!r} is not an object")
            return
        keys = node.keys() - ABOUT - ({"$defs"} if root else set())
        if "$ref" in node:
            name = node["$ref"].removeprefix("#/$defs/")
            if name not in defs or node.keys() != {"$ref"}:
                found.append(f"{path}: bad reference {node}")
        elif "anyOf" in node:
            if keys != {"anyOf"} or (root and openai):
                found.append(f"{path}: anyOf next to {keys}")
            for i, option in enumerate(node["anyOf"]):
                check(option, f"{path}/{i}")
        else:
            types = node.get("type")
            types = types if isinstance(types, list) else [types]
            if not all(isinstance(kind, str) and kind in allowed for kind in types):
                found.append(f"{path}: type {types}")
                return
            if len(types) > 1 and keys != {"type"}:
                found.append(f"{path}: several types with {keys}")
            for kind in types:
                if extra := keys - {"type"} - allowed[kind]:
                    found.append(f"{path}: {extra} on {kind}")
            check_typed(node, types[0], path)

    def check_typed(node, kind, path):
        if kind == "object":
            names = node["properties"].keys()
            if node.get("additionalProperties") is not False or set(node["required"]) - names:
                found.append(f"{path}: object is not closed")
            if openai and set(node["required"]) != names:
                found.append(f"{path}: optional properties")
            for name, child in node["properties"].items():
                check(child, f"{path}/{name}")
        elif kind == "array":
            if not openai and node.get("minItems", 0) not in (0, 1):
                found.append(f"{path}: minItems")
            check(node["items"], f"{path}/items")
        if "enum" in node and (
            not node["enum"] or any(type(v) in (list, dict) for v in node["enum"])
        ):
            found.append(f"{path}: enum {node['enum']}")
        if node.get("format", "date") not in (FORMATS if openai else FORMATS | {"uri"}):
            found.append(f"{path}: format {node['format']}")

    if schema.get("type") != "object":
        found.append("the root is not an object")
    check(schema, "#", root=True)
    for name, body in defs.items():
        check(body, f"#/$defs/{name}")
        if not openai and name in reachable(body, defs):
            found.append(f"{name} is recursive")
    return found


def reachable(node, defs, seen=None) -> set:
    seen = set() if seen is None else seen
    if isinstance(node, list):
        for child in node:
            reachable(child, defs, seen)
    elif isinstance(node, dict):
        name = str(node.get("$ref", "")).removeprefix("#/$defs/")
        if name in defs and name not in seen:
            seen.add(name)
            reachable(defs[name], defs, seen)
        for child in node.values():
            reachable(child, defs, seen)
    return seen
