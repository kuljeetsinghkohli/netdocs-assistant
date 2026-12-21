"""Find the runbooks and design docs that a config change touches.

Plain string matching, no model and no embeddings: the names in the changed
lines (devices, sites, IPs, AS numbers, route-maps, peer descriptions) are
looked up in the docs. Each hit says which names matched and on which lines,
so the reason a doc was picked is always visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from netdocs.changes.reader import BlockChange, ChangeSet

DOC_DIRS = ("data/raw/runbooks", "data/raw/design_docs")

# Pieces of hyphenated names that carry no meaning on their own.
_NOISE = {
    "RM", "PL", "IN", "OUT", "FROM", "TO", "PERMIT", "DENY", "SEQ", "MATCH", "SET",
    "IP", "ADDRESS", "PREFIX", "LIST", "THE", "AND", "ROUTE", "MAP", "DC", "BR",
    "RTR", "VE", "COR", "NEIGHBOR", "DESCRIPTION", "INTERFACE", "VPN", "BGP", "OSPF",
}
# CLI keywords and the words docs use for them.
_KEYWORD_ALIASES = {
    "local-preference": ["local-preference", "local-pref", "local preference"],
    "as-path prepend": ["as-path prepend", "prepend"],
    "metric": ["metric", "med"],
    "remote-as": ["remote-as"],
    "fall-over bfd": ["bfd"],
    "timers": ["timers", "keepalive", "hold time"],
    "shutdown": ["shutdown"],
    "community": ["community"],
    "bandwidth": ["bandwidth"],
    "ip address": ["ip address"],
}
_IP = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?:/\d{1,2})?\b")
_ASN = re.compile(r"\bremote-as\s+(\d+)|\brouter bgp\s+(\d+)", re.IGNORECASE)
_NAME = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b")
_DESCRIPTION = re.compile(r"\bdescription\s+(\S+)", re.IGNORECASE)

MAX_DOCS = 3
CONTEXT_LINES = 2
MAX_EXCERPT_LINES = 30


@dataclass
class DocHit:
    """A doc that mentions something the change touched."""

    path: str
    title: str
    matched: list[str]
    excerpt: list[tuple[int, str]] = field(default_factory=list)  # (line number, text)

    weak: list[str] = field(default_factory=list)  # device and site names
    stale_lines: list[int] = field(default_factory=list)  # lines that still show an old value

    @property
    def score(self) -> tuple[int, int, int]:
        return (len(self.stale_lines), len(self.matched), len(self.weak))

    def reason(self) -> str:
        why = "mentions " + ", ".join(self.matched + self.weak)
        if self.stale_lines:
            why += "; old value still on line " + ", ".join(map(str, self.stale_lines))
        return why


def _terms_for_block(block: BlockChange) -> tuple[set[str], set[str], set[str]]:
    """Return (names, device and site names, old values) for one block.

    Old values are what the change removed: numbers such as "150" and names
    such as a circuit ID that no longer appear in the new config.

    Device and site names appear in nearly every doc, so they only break ties;
    a doc must mention something more specific to be picked.
    """
    changed = block.removed_lines + block.added_lines
    text = "\n".join([block.header, *changed])
    weak = {block.device, "-".join(block.device.split("-")[:2])}
    names: set[str] = set()
    names.update(m.split("/")[0] for m in _IP.findall("\n".join(changed)))
    for m in _ASN.finditer(text):
        names.add(next(g for g in m.groups() if g))
    for full in _NAME.findall(text):
        names.add(full)
        names.update(p for p in full.split("-") if len(p) >= 4 and p not in _NOISE and not p.isdigit())
    names.update(m.group(1) for m in _DESCRIPTION.finditer(text))
    if block.block_name and block.block_type in {"route_map", "ip_prefix-list", "interface"}:
        names.add(block.block_name)
    lowered = text.lower()
    for keyword, aliases in _KEYWORD_ALIASES.items():
        if keyword in lowered:
            names.update(aliases)
    # Values that disappeared (e.g. "150" in "set local-preference 150") help
    # pick the exact doc line that now says something out of date.
    old_values = {
        tok for line in block.removed_lines for tok in re.findall(r"\b\d+(?::\d+)?\b", line)
        if len(tok) >= 2
    }
    added_text = "\n".join(block.added_lines)
    old_values |= {
        n for line in block.removed_lines for n in _NAME.findall(line) if n not in added_text
    }
    names = {n for n in names if n and n not in weak}
    return names, weak, old_values


def _title(lines: list[str], fallback: str) -> str:
    for line in lines:
        if line.startswith("# "):
            return line[2:].strip()
    return fallback


def find_docs(changeset: ChangeSet, repo: Path, max_docs: int = MAX_DOCS) -> list[DocHit]:
    """Rank docs by how many distinct changed names they mention."""
    names: set[str] = set()
    weak: set[str] = set()
    old_values: set[str] = set()
    for block in changeset.blocks:
        n, w, v = _terms_for_block(block)
        names |= n
        weak |= w
        old_values |= v
    weak -= names

    def _pattern(name: str) -> re.Pattern[str]:
        return re.compile(r"(?<![\w.-])" + re.escape(name) + r"(?![\w-])", re.IGNORECASE)

    patterns = {name: _pattern(name) for name in names}
    weak_patterns = {name: _pattern(name) for name in weak}

    hits: list[DocHit] = []
    for folder in DOC_DIRS:
        for path in sorted((repo / folder).glob("*.md")):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            matched = sorted(n for n, p in patterns.items() if any(p.search(l) for l in lines))
            if not matched:
                continue
            weak_matched = sorted(
                n for n, p in weak_patterns.items() if any(p.search(l) for l in lines)
            )
            wanted: set[int] = set()
            for i, line in enumerate(lines):
                if any(patterns[n].search(line) for n in matched):
                    lo, hi = max(0, i - CONTEXT_LINES), min(len(lines), i + CONTEXT_LINES + 1)
                    wanted.update(range(lo, hi))
            # Lines that mention a changed name AND an old value are probably
            # out of date now; they rank the doc and come first in the excerpt.
            key_lines = [
                i for i in sorted(wanted)
                if any(patterns[n].search(lines[i]) for n in matched)
                and any(re.search(rf"(?<![\w:-]){re.escape(v)}(?![\w:-])", lines[i]) for v in old_values)
            ]
            ordered = key_lines + [i for i in sorted(wanted) if i not in key_lines]
            chosen = sorted(ordered[:MAX_EXCERPT_LINES])
            hits.append(
                DocHit(
                    path=str(path.relative_to(repo)),
                    title=_title(lines, path.stem),
                    matched=matched,
                    weak=weak_matched,
                    stale_lines=[i + 1 for i in key_lines],
                    excerpt=[(i + 1, lines[i]) for i in chosen],
                )
            )
    hits.sort(key=lambda h: (-min(h.score[0], 1), -h.score[1], -h.score[2], h.path))
    return hits[:max_docs]
