"""The docs-from-change workflow: read, find, draft, check, approve, log."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.markdown import Markdown

from netdocs.changes import doc_finder, drafter, note as note_mod, reader, style

CHANGES_DIR = Path("docs/changes")
DECISIONS_LOG = Path("reports/doc_decisions.jsonl")


@dataclass
class Options:
    repo: Path = Path(".")
    commit: str = "HEAD"
    revise: bool = True
    dry_run: bool = False
    model: str = "sonnet"
    effort: str | None = "low"
    claude_bin: str = "claude"
    vale_bin: str = "vale"


def _ask(prompt: str, input_fn: Callable[[str], str]) -> str:
    while True:
        answer = input_fn(prompt).strip().lower()[:1]
        if answer in {"a", "e", "r"}:
            return answer


def _log(repo: Path, record: dict) -> None:
    path = repo / DECISIONS_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def run(
    opts: Options,
    *,
    console: Console | None = None,
    input_fn: Callable[[str], str] = input,
    claude_runner: drafter.Runner = subprocess.run,
    vale_runner: style.Runner = subprocess.run,
    open_editor: Callable[[Path], None] | None = None,
) -> int:
    console = console or Console()
    repo = opts.repo.resolve()
    started = time.monotonic()

    # 1. Read the change (plain code)
    changeset = reader.read_commit(repo, opts.commit)
    if not changeset.blocks:
        console.print(f"[yellow]Commit {changeset.commit} changes no config blocks. Nothing to draft.[/]")
        return 0
    console.rule(f"[bold]Change {changeset.commit}: {changeset.subject}")
    for b in changeset.blocks:
        console.print(f"  {b.device}  [cyan]{b.header}[/]  ({b.status})")

    # 2. Find the docs (plain code)
    docs = doc_finder.find_docs(changeset, repo)
    console.print("\n[bold]Docs checked[/]")
    for d in docs or []:
        console.print(f"  {d.path}  [dim]{d.reason()}[/]")
    if not docs:
        console.print("  [dim]No doc mentions the changed names.[/]")

    prompt = drafter.build_prompt(changeset, docs)
    if opts.dry_run:
        console.rule("Prompt that would be sent (dry run, no Claude call)")
        console.print(prompt, markup=False, highlight=False)
        console.print(f"\n[dim]About {len(prompt) // 4} input tokens.[/]")
        return 0

    # 3. Draft (one claude -p call)
    claude_kwargs = dict(
        claude_bin=opts.claude_bin, model=opts.model, effort=opts.effort, runner=claude_runner
    )
    console.print("\n[bold]Drafting with Claude Code[/] [dim](one claude -p call)[/]")
    result = drafter.draft_note(changeset, docs, **claude_kwargs)

    slug = note_mod.slug(f"{changeset.devices[0]}-{result.note['title']}")
    final_path = repo / CHANGES_DIR / f"{changeset.author_date}-{slug}.md"
    pending = repo / CHANGES_DIR / f".pending-{slug}.md"
    pending.parent.mkdir(parents=True, exist_ok=True)
    pending.write_text(note_mod.render(result.note, changeset, docs), encoding="utf-8")

    # 4. Check style (Vale), with at most one revision call
    vale_before = vale_after = None
    remaining: list[dict] = []
    if style.vale_available(opts.vale_bin) or vale_runner is not subprocess.run:
        alerts = style.check(pending, repo, vale_bin=opts.vale_bin, runner=vale_runner)
        vale_before = style.counts(alerts)
        remaining = alerts
        fixable = style.worth_revising(alerts)
        if opts.revise and fixable:
            console.print(f"[bold]Vale found {len(fixable)} errors or warnings; one revision call[/]")
            result = drafter.revise_note(result, fixable, **claude_kwargs)
            pending.write_text(note_mod.render(result.note, changeset, docs), encoding="utf-8")
            remaining = style.check(pending, repo, vale_bin=opts.vale_bin, runner=vale_runner)
        vale_after = style.counts(remaining)
    else:
        console.print("[yellow]Vale isn't installed, so the style check was skipped (brew install vale).[/]")

    # 5. You decide
    console.rule("[bold green]Draft change note")
    console.print(Markdown(pending.read_text(encoding="utf-8")))
    if vale_after is not None:
        console.print(f"\n[bold]Vale:[/] {vale_after}")
        for a in remaining[:10]:
            console.print(f"  line {a.get('Line')}: {a.get('Message')} [dim]({a.get('Check')})[/]")

    choice = _ask("\nApprove, edit or reject? [a/e/r] ", input_fn)
    original = pending.read_text(encoding="utf-8")
    decision = {"a": "approved", "e": "edited", "r": "rejected"}[choice]
    if choice == "e":
        if open_editor is None:
            editor = os.environ.get("EDITOR", "nano")
            subprocess.run([editor, str(pending)], check=False)
        else:
            open_editor(pending)
        if pending.read_text(encoding="utf-8") == original:
            decision = "approved"  # opened the editor but changed nothing
    if decision == "rejected":
        pending.unlink(missing_ok=True)
        console.print("[yellow]Rejected. Nothing saved.[/]")
    else:
        pending.replace(final_path)
        console.print(f"[green]Saved {final_path.relative_to(repo)}[/]")

    est_cost = sum(float(r.get("total_cost_usd") or 0) for r in result.raw)
    _log(repo, {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": changeset.commit,
        "devices": changeset.devices,
        "blocks": [b.header for b in changeset.blocks],
        "docs_checked": [d.path for d in docs],
        "docs_to_update": [f"{d['doc']}:{d['line']}" for d in result.note["docs_to_update"]],
        "decision": decision,
        "vale_before": vale_before,
        "vale_after": vale_after,
        "claude_calls": result.calls,
        "model": opts.model,
        "seconds": round(time.monotonic() - started, 1),
        "estimated_api_equivalent_usd": round(est_cost, 4),
        "saved_as": str(final_path.relative_to(repo)) if decision != "rejected" else None,
    })
    console.print(f"[dim]Logged to {DECISIONS_LOG}. Claude calls this run: {result.calls}.[/]")
    return 0
