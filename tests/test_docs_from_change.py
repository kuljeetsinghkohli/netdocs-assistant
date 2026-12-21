"""Tests for the change-to-docs agent. No Claude call, no Vale binary needed."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from netdocs.changes import doc_finder, drafter, reader, workflow

ROOT = Path(__file__).resolve().parent.parent
CFG = "data/raw/configs/LON-DC01-RTR01.cfg"
OLD, NEW = " set local-preference 150", " set local-preference 170"

NOTE = {
    "title": "Raise Lumen backup local preference on LON-DC01-RTR01",
    "summary": "Routes from the Lumen backup peer now get local preference 170 instead of 150.",
    "what_changed": ["RM-FROM-LUMEN-IN sets local-preference 170 (was 150)."],
    "impact": "BT routes (200) stay preferred; Lumen stays the backup.",
    "docs_to_update": [{
        "doc": "data/raw/design_docs/DD-003_bgp_policy_design.md",
        "line": 93,
        "current_text": "| Lumen MPLS (backup) | 150 | Secondary path |",
        "suggested_text": "| Lumen MPLS (backup) | 170 | Secondary path |",
        "reason": "The table still shows the old value.",
    }],
    "verification": ["show bgp ipv4 unicast neighbors 172.16.1.1 routes"],
    "rollback": ["Set local-preference 150 again in RM-FROM-LUMEN-IN."],
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """A throwaway git repo with the real corpus and one demo config commit."""
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    shutil.copytree(ROOT / "data" / "raw", tmp_path / "data" / "raw")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "base")
    cfg = tmp_path / CFG
    cfg.write_text(cfg.read_text().replace(OLD, NEW))
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com",
         "commit", "-qam", "Raise Lumen backup local-pref on LON-DC01")
    return tmp_path


def _reply(note: dict | None = None, **extra) -> str:
    body = {"type": "result", "subtype": "success", "is_error": False,
            "result": "", "structured_output": note or NOTE, "total_cost_usd": 0.01}
    body.update(extra)
    return json.dumps(body)


class FakeClaude:
    def __init__(self, replies: list[str]):
        self.replies, self.calls = list(replies), []

    def __call__(self, cmd, **kwargs):
        self.calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stdout=self.replies.pop(0), stderr="")


class FakeVale:
    def __init__(self, rounds: list[list[dict]]):
        self.rounds = list(rounds)

    def __call__(self, cmd, **kwargs):
        alerts = self.rounds.pop(0) if self.rounds else []
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({cmd[-1]: alerts}), stderr="")


class TestReader:
    def test_one_modified_route_map_block(self):
        before = (ROOT / CFG).read_text()
        blocks = reader.diff_config_text(before, before.replace(OLD, NEW), CFG, "LON-DC01-RTR01")
        assert len(blocks) == 1
        b = blocks[0]
        assert (b.device, b.status) == ("LON-DC01-RTR01", "modified")
        assert b.header == "route-map RM-FROM-LUMEN-IN permit 10"
        assert [l.strip() for l in b.removed_lines] == ["set local-preference 150"]
        assert [l.strip() for l in b.added_lines] == ["set local-preference 170"]

    def test_read_commit(self, repo):
        cs = reader.read_commit(repo, "HEAD")
        assert cs.devices == ["LON-DC01-RTR01"]
        assert cs.subject.startswith("Raise Lumen")


class TestDocFinder:
    def test_bgp_policy_doc_ranks_first_with_the_stale_line(self, repo):
        hits = doc_finder.find_docs(reader.read_commit(repo), repo)
        assert hits[0].path.endswith("DD-003_bgp_policy_design.md")
        assert any(n == 93 and "150" in t for n, t in hits[0].excerpt)
        assert len(hits) <= doc_finder.MAX_DOCS

    def test_old_value_marks_the_stale_line(self, repo):
        hits = doc_finder.find_docs(reader.read_commit(repo), repo)
        assert hits[0].stale_lines == [93]  # not line 128, where 150 is part of 65001:150

    def test_removed_circuit_id_ranks_runbooks_first(self, repo):
        cfg = repo / CFG
        cfg.write_text(cfg.read_text().replace("BT-WAN-LON-001", "BT-WAN-LON-021"))
        _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com",
             "commit", "-qam", "Replace BT primary circuit")
        hits = doc_finder.find_docs(reader.read_commit(repo), repo)
        top = {h.path.rsplit("/", 1)[-1][:6] for h in hits[:2]}
        assert top == {"RB-001", "RB-003"}
        assert all(h.stale_lines for h in hits[:2])

    def test_device_names_alone_do_not_pick_a_doc(self, repo):
        for hit in doc_finder.find_docs(reader.read_commit(repo), repo):
            assert hit.matched  # at least one specific name, not only LON-DC01


class TestDrafter:
    def test_command_uses_sign_in_and_no_tools(self):
        cmd = drafter.claude_command("claude", "sonnet", "low")
        assert "--bare" not in cmd
        assert cmd[cmd.index("--tools") + 1] == ""
        assert "--json-schema" in cmd and "--no-session-persistence" in cmd

    def test_structured_output_is_used(self):
        note, _ = drafter.call_claude("x", runner=FakeClaude([_reply()]))
        assert note["docs_to_update"][0]["line"] == 93

    def test_falls_back_to_json_in_result(self):
        raw = _reply(structured_output=None, result="```json\n" + json.dumps(NOTE) + "\n```")
        note, _ = drafter.call_claude("x", runner=FakeClaude([raw]))
        assert note["title"] == NOTE["title"]

    def test_error_reply_raises(self):
        with pytest.raises(drafter.DraftError):
            drafter.call_claude("x", runner=FakeClaude([_reply(is_error=True, result="limit")]))

    def test_missing_fields_raise(self):
        with pytest.raises(drafter.DraftError):
            drafter.call_claude("x", runner=FakeClaude([_reply(note={"title": "t"})]))


class TestWorkflow:
    def _run(self, repo, answer, claude, vale, **opts):
        return workflow.run(
            workflow.Options(repo=repo, **opts),
            input_fn=lambda _: answer,
            claude_runner=claude,
            vale_runner=vale,
            open_editor=lambda p: p.write_text(p.read_text() + "\nEdited by a person.\n"),
        )

    def _log(self, repo):
        return [json.loads(l) for l in (repo / workflow.DECISIONS_LOG).read_text().splitlines()]

    def test_approve_saves_note_and_logs(self, repo):
        claude = FakeClaude([_reply(), _reply()])
        vale = FakeVale([[{"Line": 3, "Severity": "warning", "Message": "Use 'is'", "Check": "x"}], []])
        assert self._run(repo, "a", claude, vale) == 0
        saved = list((repo / "docs" / "changes").glob("*.md"))
        assert len(saved) == 1 and "DD-003" in saved[0].read_text()
        entry = self._log(repo)[-1]
        assert entry["decision"] == "approved" and entry["claude_calls"] == 2
        assert entry["vale_before"]["warning"] == 1 and entry["vale_after"]["warning"] == 0

    def test_no_revise_makes_one_call(self, repo):
        claude = FakeClaude([_reply()])
        vale = FakeVale([[{"Line": 3, "Severity": "warning", "Message": "m", "Check": "x"}]])
        self._run(repo, "a", claude, vale, revise=False)
        assert len(claude.calls) == 1

    def test_edit_is_logged_as_edited(self, repo):
        self._run(repo, "e", FakeClaude([_reply()]), FakeVale([[]]))
        assert self._log(repo)[-1]["decision"] == "edited"

    def test_reject_saves_nothing(self, repo):
        self._run(repo, "r", FakeClaude([_reply()]), FakeVale([[]]))
        assert not list((repo / "docs" / "changes").glob("*.md"))
        assert not list((repo / "docs" / "changes").glob(".pending-*"))
        assert self._log(repo)[-1]["decision"] == "rejected"

    def test_dry_run_makes_no_claude_call(self, repo):
        claude = FakeClaude([])
        assert self._run(repo, "a", claude, FakeVale([]), dry_run=True) == 0
        assert claude.calls == []
