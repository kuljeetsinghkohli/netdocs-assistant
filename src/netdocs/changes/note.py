"""Render a drafted change note as Markdown."""

from __future__ import annotations

import re
from typing import Any

from netdocs.changes.doc_finder import DocHit
from netdocs.changes.reader import ChangeSet


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "change"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) if items else "- None."


def _steps(items: list[str]) -> str:
    return "\n".join(f"{n}. {i}" for n, i in enumerate(items, 1)) if items else "1. None."


def render(note: dict[str, Any], changeset: ChangeSet, docs: list[DocHit]) -> str:
    devices = ", ".join(changeset.devices) or "none"
    lines = [
        "---",
        f"title: \"{note['title']}\"",
        f"commit: {changeset.commit}",
        f"date: {changeset.author_date}",
        f"devices: [{devices}]",
        "generated_by: netdocs docs-from-change (reviewed by a person before saving)",
        "---",
        "",
        f"# {note['title']}",
        "",
        note["summary"],
        "",
        "## What changed",
        "",
        _bullets(note["what_changed"]),
        "",
        "## Impact",
        "",
        note["impact"],
        "",
        "## Docs to update",
        "",
    ]
    if note["docs_to_update"]:
        for d in note["docs_to_update"]:
            lines += [
                f"- **{d['doc']}, line {d['line']}:** {d['reason']}",
                f"    - Now: `{d['current_text'].strip()}`",
                f"    - Change to: `{d['suggested_text'].strip()}`",
            ]
    else:
        lines.append("- No doc lines need to change.")
    lines += [
        "",
        "## Verification",
        "",
        _steps(note["verification"]),
        "",
        "## Rollback",
        "",
        _steps(note["rollback"]),
        "",
        "## Why these docs were checked",
        "",
        _bullets([f"{d.path}: {d.reason()}" for d in docs]),
        "",
    ]
    return "\n".join(lines)
