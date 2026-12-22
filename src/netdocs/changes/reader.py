"""Read a git commit and list the config blocks it changed.

Reuses the block splitter from the ingestion config parser, so a "block"
here is exactly what retrieval already calls a block (an interface, a
routing process, a route-map entry, a VPN, ...).
"""

from __future__ import annotations

import difflib
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from netdocs.ingestion.parsers.config_parser import (
    _classify_block,
    _extract_device_name,
    _split_into_blocks,
)

CONFIG_DIR = "data/raw/configs"
CONFIG_SUFFIXES = (".cfg", ".conf")


@dataclass
class BlockChange:
    """One config block that a commit added, removed or modified."""

    device: str
    file: str
    header: str
    block_type: str
    block_name: str
    status: str  # "added" | "removed" | "modified"
    removed_lines: list[str] = field(default_factory=list)
    added_lines: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "device": self.device,
            "file": self.file,
            "block": self.header,
            "status": self.status,
            "removed": self.removed_lines,
            "added": self.added_lines,
        }


@dataclass
class ChangeSet:
    """Everything the agent knows about one commit."""

    commit: str
    subject: str
    author_date: str
    blocks: list[BlockChange] = field(default_factory=list)

    @property
    def devices(self) -> list[str]:
        return sorted({b.device for b in self.blocks})


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def _file_at(repo: Path, rev: str, path: str) -> str:
    """Return a file's text at a revision, or '' if it didn't exist there."""
    try:
        return _git(repo, "show", f"{rev}:{path}")
    except RuntimeError:
        return ""


def _blocks(text: str) -> dict[str, list[str]]:
    """Map block header -> meaningful body lines (comments and blanks dropped)."""
    out: dict[str, list[str]] = {}
    for header, body in _split_into_blocks(text.splitlines()):
        lines = [l.rstrip() for l in body if l.strip() and not l.strip().startswith("!")]
        if lines:
            # Repeated headers (e.g. two "route-map X permit/deny" entries) are
            # different blocks; keep them apart by suffixing a counter.
            key, n = header, 2
            while key in out:
                key, n = f"{header} #{n}", n + 1
            out[key] = lines
    return out


def diff_config_text(before: str, after: str, file: str, device_hint: str) -> list[BlockChange]:
    """Compare two versions of one config file block by block."""
    device = _extract_device_name(after or before, device_hint)
    old, new = _blocks(before), _blocks(after)
    changes: list[BlockChange] = []
    for header in list(old) + [h for h in new if h not in old]:
        a, b = old.get(header, []), new.get(header, [])
        if a == b:
            continue
        removed, added = [], []
        for line in difflib.ndiff(a, b):
            if line.startswith("- "):
                removed.append(line[2:])
            elif line.startswith("+ "):
                added.append(line[2:])
        status = "added" if not a else "removed" if not b else "modified"
        base_header = header.split(" #")[0]
        block_type, block_name = (
            ("global", "preamble") if base_header == "__preamble__" else _classify_block(base_header)
        )
        changes.append(
            BlockChange(
                device=device,
                file=file,
                header="global settings" if base_header == "__preamble__" else base_header,
                block_type=block_type,
                block_name=block_name,
                status=status,
                removed_lines=removed,
                added_lines=added,
            )
        )
    return changes


def read_commit(repo: Path, commit: str = "HEAD") -> ChangeSet:
    """List the config blocks that ``commit`` changed, compared with its parent."""
    repo = repo.resolve()
    sha = _git(repo, "rev-parse", "--short", commit).strip()
    subject = _git(repo, "log", "-1", "--format=%s", commit).strip()
    date = _git(repo, "log", "-1", "--format=%as", commit).strip()
    files = _git(repo, "diff-tree", "--no-commit-id", "--name-only", "-r", f"{commit}^", commit)
    changeset = ChangeSet(commit=sha, subject=subject, author_date=date)
    for path in files.splitlines():
        if not path.startswith(CONFIG_DIR) or not path.endswith(CONFIG_SUFFIXES):
            continue
        before = _file_at(repo, f"{commit}^", path)
        after = _file_at(repo, commit, path)
        changeset.blocks.extend(diff_config_text(before, after, path, Path(path).stem))
    return changeset
