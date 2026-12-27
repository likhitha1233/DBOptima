#!/usr/bin/env python3
"""Generate docs/API.md from the FastAPI OpenAPI schema.

Usage (from the repository root):
    python scripts/export_openapi.py

The README route table is copied from docs/API.md by
scripts/update_readme_tables.py.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from app.core.security import PUBLIC_PATHS  # noqa: E402
from app.main import app  # noqa: E402

PUBLIC = set(PUBLIC_PATHS) | {"/api/v1/ping", "/api/v1/health"}
METHOD_ORDER = ["get", "post", "put", "patch", "delete"]


def _type_of(schema):
    if not schema:
        return ""
    if "type" in schema:
        return str(schema["type"])
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return " or ".join(_type_of(item) for item in schema[key])
    if "$ref" in schema:
        return schema["$ref"].split("/")[-1]
    return "object"


def _auth_label(path):
    return "public" if path in PUBLIC else "Bearer API key"


def build_markdown(schema):
    lines = []
    lines.append("# DBOptima API reference")
    lines.append("")
    lines.append("Generated from the app's OpenAPI schema by `scripts/export_openapi.py`. Do not edit by hand.")
    lines.append("")
    info = schema.get("info", {})
    lines.append(f"- Title: {info.get('title', '')}")
    lines.append(f"- Version: {info.get('version', '')}")
    lines.append(f"- OpenAPI: {schema.get('openapi', '')}")
    lines.append("")
    lines.append("Authentication: send `Authorization: Bearer <API key>` on every route marked **Bearer API key**.")
    lines.append("Routes marked **public** need no key. `DISABLE_AUTH=true` turns authentication off for development only.")
    lines.append("")
    lines.append("## Routes")
    lines.append("")
    lines.append("| Method | Path | Auth | Summary |")
    lines.append("| --- | --- | --- | --- |")

    operations = []
    for path in sorted(schema.get("paths", {}).keys()):
        path_item = schema["paths"][path]
        methods = [m for m in METHOD_ORDER if m in path_item]
        for method in methods:
            operation = path_item[method]
            summary = (operation.get("summary") or "").replace("|", "\\|").strip()
            operations.append((path, method, operation, summary))
            lines.append(f"| `{method.upper()}` | `{path}` | {_auth_label(path)} | {summary} |")

    lines.append("")
    lines.append("## Endpoints")
    lines.append("")
    lines.append("All responses are JSON. Error responses use FastAPI's `{\"detail\": ...}` shape.")
    lines.append("")

    for path, method, operation, summary in operations:
        lines.append(f"### `{method.upper()} {path}`")
        lines.append("")
        if summary:
            lines.append(summary)
            lines.append("")
        lines.append(f"- Auth: {_auth_label(path)}")
        if operation.get("description"):
            lines.append("")
            lines.append(operation["description"].strip())
        params = operation.get("parameters", [])
        if params:
            lines.append("")
            lines.append("| Parameter | In | Required | Type | Default |")
            lines.append("| --- | --- | --- | --- | --- |")
            for param in params:
                default = param.get("schema", {}).get("default", "")
                lines.append(
                    f"| `{param.get('name')}` | {param.get('in')} | "
                    f"{'yes' if param.get('required') else 'no'} | {_type_of(param.get('schema'))} | {default} |"
                )
        request_body = operation.get("requestBody")
        if request_body:
            content = request_body.get("content", {}).get("application/json", {})
            body_schema = content.get("schema", {})
            ref = body_schema.get("$ref", "").split("/")[-1] or _type_of(body_schema)
            lines.append("")
            lines.append(f"Request body (application/json): `{ref}`")
            if ref in schema.get("components", {}).get("schemas", {}):
                props = schema["components"]["schemas"][ref].get("properties", {})
                required = set(schema["components"]["schemas"][ref].get("required", []))
                if props:
                    lines.append("")
                    lines.append("| Field | Type | Required |")
                    lines.append("| --- | --- | --- |")
                    for field_name, field_schema in props.items():
                        lines.append(
                            f"| `{field_name}` | {_type_of(field_schema)} | "
                            f"{'yes' if field_name in required else 'no'} |"
                        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main():
    schema = app.openapi()
    markdown = build_markdown(schema)
    out = ROOT / "docs" / "API.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(markdown, encoding="utf-8")
    routes = sum(1 for _ in schema.get("paths", {}))
    ops = sum(len([m for m in METHOD_ORDER if m in item]) for item in schema.get("paths", {}).values())
    print(f"Wrote {out} ({routes} paths, {ops} operations)")


if __name__ == "__main__":
    main()
