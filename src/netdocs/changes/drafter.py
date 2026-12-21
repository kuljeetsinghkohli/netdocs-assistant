"""Draft a change note with one short Claude Code call (``claude -p``).

The call runs on the Claude account you're signed in to in Claude Code (for
example a Pro subscription), so no API key is needed. To keep each run small:

- the prompt holds only the changed lines and short doc excerpts;
- every built-in tool and MCP server is switched off (``--tools ""``,
  ``--strict-mcp-config``), so Claude only writes and never browses files;
- a short system prompt replaces Claude Code's long default one;
- it runs in an empty temporary folder, so no CLAUDE.md or project files load;
- ``--effort low`` and no saved session.

Do NOT add ``--bare``: that mode ignores your Claude Code sign-in and asks for
an API key instead.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable

from netdocs.changes.doc_finder import DocHit
from netdocs.changes.reader import ChangeSet

NOTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "title", "summary", "what_changed", "impact",
        "docs_to_update", "verification", "rollback",
    ],
    "properties": {
        "title": {"type": "string"},
        "summary": {"type": "string"},
        "what_changed": {"type": "array", "items": {"type": "string"}},
        "impact": {"type": "string"},
        "docs_to_update": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["doc", "line", "current_text", "suggested_text", "reason"],
                "properties": {
                    "doc": {"type": "string"},
                    "line": {"type": "integer"},
                    "current_text": {"type": "string"},
                    "suggested_text": {"type": "string"},
                    "reason": {"type": "string"},
                },
            },
        },
        "verification": {"type": "array", "items": {"type": "string"}},
        "rollback": {"type": "array", "items": {"type": "string"}},
    },
}

SYSTEM_PROMPT = (
    "You are a technical writer on a network engineering team. You turn a "
    "config change into a short change note for engineers. Use only facts in "
    "the input: never invent devices, IPs, values, tickets or dates. Write in "
    "plain, active, present-tense English, sentence case, no marketing words. "
    "In docs_to_update, list only doc lines that the change makes wrong, "
    "quoting current_text exactly from the excerpt with its line number; use "
    "an empty list if none. Verification and rollback are CLI-level steps for "
    "the changed device. Reply with JSON only."
)

Runner = Callable[..., subprocess.CompletedProcess]


class DraftError(RuntimeError):
    """Claude Code didn't return a usable draft."""


@dataclass
class DraftResult:
    note: dict[str, Any]
    calls: int = 1
    raw: list[dict[str, Any]] = field(default_factory=list)


def build_prompt(changeset: ChangeSet, docs: list[DocHit]) -> str:
    """The whole input Claude sees: changed lines and doc excerpts, nothing else."""
    parts = [
        f"Commit {changeset.commit} ({changeset.author_date}): {changeset.subject}",
        "",
        "CHANGED CONFIG BLOCKS",
    ]
    for b in changeset.blocks:
        parts.append(f"- {b.device} | {b.header} | {b.status}")
        parts += [f"    - {l.strip()}" for l in b.removed_lines]
        parts += [f"    + {l.strip()}" for l in b.added_lines]
    parts += ["", "DOC EXCERPTS (line number: text)"]
    if not docs:
        parts.append("(no docs mention the changed names)")
    for d in docs:
        parts.append(f"## {d.path} — {d.title} ({d.reason()})")
        parts += [f"{n}: {t}" for n, t in d.excerpt]
    parts += ["", "Write the change note as JSON matching the schema."]
    return "\n".join(parts)


def claude_command(claude_bin: str, model: str, effort: str | None) -> list[str]:
    cmd = [
        claude_bin, "-p",
        "--output-format", "json",
        "--json-schema", json.dumps(NOTE_SCHEMA),
        "--model", model,
        "--system-prompt", SYSTEM_PROMPT,
        "--tools", "",
        "--strict-mcp-config",
        "--permission-mode", "dontAsk",
        "--no-session-persistence",
    ]
    if effort:
        cmd += ["--effort", effort]
    return cmd


def _parse_reply(stdout: str) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        reply = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise DraftError(f"claude -p didn't print JSON: {stdout[:300]!r}") from exc
    if reply.get("is_error"):
        raise DraftError(f"claude -p reported an error: {reply.get('result')}")
    note = reply.get("structured_output")
    if note is None:
        # Fallback: the answer may come back as a JSON string in `result`.
        text = (reply.get("result") or "").strip()
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        try:
            note = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DraftError("claude -p returned no structured_output and no JSON result") from exc
    missing = [k for k in NOTE_SCHEMA["required"] if k not in note]
    if missing:
        raise DraftError(f"draft is missing fields: {', '.join(missing)}")
    return note, reply


def call_claude(
    prompt: str,
    *,
    claude_bin: str = "claude",
    model: str = "sonnet",
    effort: str | None = "low",
    timeout: int = 180,
    runner: Runner = subprocess.run,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """One ``claude -p`` call; returns (note, raw reply)."""
    if runner is subprocess.run and shutil.which(claude_bin) is None:
        raise DraftError(f"'{claude_bin}' not found. Install Claude Code and sign in first.")
    with tempfile.TemporaryDirectory(prefix="netdocs-draft-") as empty_dir:
        proc = runner(
            claude_command(claude_bin, model, effort),
            input=prompt,
            capture_output=True,
            text=True,
            cwd=empty_dir,
            timeout=timeout,
            check=False,
        )
    if proc.returncode != 0 and not proc.stdout.strip():
        raise DraftError(f"claude -p exited {proc.returncode}: {proc.stderr.strip()[:300]}")
    return _parse_reply(proc.stdout)


def draft_note(changeset: ChangeSet, docs: list[DocHit], **kwargs: Any) -> DraftResult:
    note, raw = call_claude(build_prompt(changeset, docs), **kwargs)
    return DraftResult(note=note, raw=[raw])


def revise_note(result: DraftResult, alerts: list[dict[str, Any]], **kwargs: Any) -> DraftResult:
    """One more call that fixes what Vale flagged, keeping every fact."""
    findings = "\n".join(
        f"- line {a.get('Line')}: {a.get('Message')} ({a.get('Check')})" for a in alerts
    )
    prompt = (
        "Here is a change note as JSON and the style findings for its Markdown "
        "rendering. Rewrite only the wording the findings point at. Keep every "
        "fact, value, line number and quoted current_text exactly as it is.\n\n"
        f"NOTE\n{json.dumps(result.note, indent=1)}\n\nFINDINGS\n{findings}\n"
    )
    note, raw = call_claude(prompt, **kwargs)
    return DraftResult(note=note, calls=result.calls + 1, raw=result.raw + [raw])
