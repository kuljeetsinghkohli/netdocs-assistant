"""Run Vale on a rendered note and return its findings.

Vale is a free, offline prose linter (``brew install vale``). The repo's
``.vale.ini`` uses the Microsoft style plus a NetDocs vocabulary, so network
terms such as vEdge, OMP and Zscaler aren't flagged as spelling mistakes.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Callable

Runner = Callable[..., subprocess.CompletedProcess]


def vale_available(vale_bin: str = "vale") -> bool:
    return shutil.which(vale_bin) is not None


def check(
    path: Path,
    repo: Path,
    *,
    vale_bin: str = "vale",
    runner: Runner = subprocess.run,
) -> list[dict[str, Any]]:
    """Return Vale's alerts for one file (empty list when clean)."""
    proc = runner(
        [vale_bin, "--output=JSON", "--no-exit", str(path)],
        capture_output=True,
        text=True,
        cwd=str(repo),
        check=False,
    )
    out = proc.stdout.strip()
    if not out:
        if proc.returncode != 0:
            raise RuntimeError(f"vale failed: {proc.stderr.strip()[:300]}")
        return []
    data = json.loads(out)
    alerts: list[dict[str, Any]] = []
    for file_alerts in data.values():
        alerts.extend(file_alerts)
    return alerts


def counts(alerts: list[dict[str, Any]]) -> dict[str, int]:
    out = {"error": 0, "warning": 0, "suggestion": 0}
    for a in alerts:
        sev = str(a.get("Severity", "suggestion")).lower()
        out[sev] = out.get(sev, 0) + 1
    return out


def worth_revising(alerts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Errors and warnings are worth a revision call; suggestions aren't."""
    return [a for a in alerts if str(a.get("Severity")).lower() in {"error", "warning"}]
