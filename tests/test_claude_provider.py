"""
Tests for the Claude provider and the agent's native tool-use loop.

No test here calls the Anthropic API: every test injects a fake SDK client
that records the request it was given and returns a canned response, so the
suite needs no API key and no network.
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def _thinking(text: str = "") -> SimpleNamespace:
    return SimpleNamespace(type="thinking", thinking=text, signature="sig")


def _tool_use(name: str, args: dict, block_id: str) -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=args)


def _response(content: list, stop_reason: str = "end_turn", **extra) -> SimpleNamespace:
    usage = SimpleNamespace(
        input_tokens=100,
        output_tokens=20,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=0,
    )
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=usage,
        model="claude-sonnet-5-5",
        **extra,
    )


class _FakeEndpoint:
    def __init__(self, owner: "_FakeAnthropic", name: str) -> None:
        self._owner = owner
        self._name = name

    def create(self, **kwargs: Any) -> Any:
        # Deep-copy so later mutation of the caller's message list (the agent
        # loop appends to it) doesn't rewrite what this request contained.
        self._owner.calls.append((self._name, copy.deepcopy(kwargs)))
        if not self._owner.responses:
            raise AssertionError("fake Anthropic client ran out of responses")
        item = self._owner.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _FakeAnthropic:
    """Stands in for ``anthropic.Anthropic``; records every request."""

    def __init__(self, responses: list) -> None:
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []
        self.messages = _FakeEndpoint(self, "messages")
        self.beta = SimpleNamespace(messages=_FakeEndpoint(self, "beta.messages"))


def _claude(responses: list, **kwargs: Any):
    from netdocs.llm.client import ClaudeClient

    fake = _FakeAnthropic(responses)
    kwargs.setdefault("model", "claude-sonnet-5-5")
    client = ClaudeClient(client=fake, **kwargs)
    return client, fake


# ---------------------------------------------------------------------------
# ClaudeClient.complete — request shape
# ---------------------------------------------------------------------------

class TestClaudeClientRequest:
    def test_sonnet_uses_server_side_fallbacks(self):
        client, fake = _claude([_response([_text("Answer.")])])
        client.complete("system prompt", "question?")

        endpoint, req = fake.calls[0]
        assert endpoint == "beta.messages"
        assert req["betas"] == ["server-side-fallback-2026-07-01"]
        assert req["fallbacks"] == "default"
        assert req["model"] == "claude-sonnet-5-5"

    def test_haiku_has_no_fallbacks(self):
        client, fake = _claude([_response([_text("Answer.")])], model="claude-haiku-5-5")
        client.complete("s", "u")

        endpoint, req = fake.calls[0]
        assert endpoint == "messages"
        assert "fallbacks" not in req
        assert "betas" not in req

    def test_fallbacks_can_be_turned_off(self):
        client, fake = _claude([_response([_text("Answer.")])], fallbacks=False)
        client.complete("s", "u")
        assert fake.calls[0][0] == "messages"

    def test_system_prompt_is_cached_block(self):
        client, fake = _claude([_response([_text("ok")])])
        client.complete("You answer from the docs.", "q")

        req = fake.calls[0][1]
        assert req["system"] == [{
            "type": "text",
            "text": "You answer from the docs.",
            "cache_control": {"type": "ephemeral"},
        }]
        assert req["messages"] == [{"role": "user", "content": "q"}]
        # complete() is single-shot, so no conversation-level cache marker
        assert "cache_control" not in req

    def test_prompt_cache_off(self):
        client, fake = _claude([_response([_text("ok")])], prompt_cache=False)
        client.complete("sys", "q")
        req = fake.calls[0][1]
        assert "cache_control" not in req["system"][0]

    def test_no_sampling_params_sent(self):
        """Sonnet 5.5 rejects non-default temperature, so it is never sent."""
        client, fake = _claude([_response([_text("ok")])])
        client.complete("s", "u", temperature=0.0)
        req = fake.calls[0][1]
        for key in ("temperature", "top_p", "top_k", "thinking"):
            assert key not in req

    def test_effort_and_max_tokens(self):
        client, fake = _claude([_response([_text("ok")])], effort="medium", max_tokens=16000)
        client.complete("s", "u", max_tokens=1024)
        req = fake.calls[0][1]
        assert req["output_config"] == {"effort": "medium"}
        # A small caller budget is raised to the floor so thinking can't starve the answer
        assert req["max_tokens"] == 16000

    def test_larger_caller_max_tokens_kept(self):
        client, fake = _claude([_response([_text("ok")])], max_tokens=16000)
        client.complete("s", "u", max_tokens=32000)
        assert fake.calls[0][1]["max_tokens"] == 32000

    def test_invalid_effort_rejected(self):
        from netdocs.llm.client import ClaudeClient

        with pytest.raises(ValueError):
            ClaudeClient(client=_FakeAnthropic([]), effort="turbo")


# ---------------------------------------------------------------------------
# ClaudeClient.complete — response handling
# ---------------------------------------------------------------------------

class TestClaudeClientResponse:
    def test_text_blocks_joined_and_thinking_skipped(self):
        client, _ = _claude([_response([_thinking(""), _text("Part one."), _text("Part two.")])])
        assert client.complete("s", "u") == "Part one.\nPart two."

    def test_refusal_returns_declined_sentence(self):
        from netdocs.llm.generator import LOW_CONFIDENCE_ANSWER

        client, _ = _claude([_response([], stop_reason="refusal")])
        answer = client.complete("s", "u")
        # The generator recognises this sentence and marks the answer as declined
        assert LOW_CONFIDENCE_ANSWER in answer

    def test_max_tokens_logs_warning(self, caplog):
        client, _ = _claude([_response([_text("cut off")], stop_reason="max_tokens")])
        with caplog.at_level("WARNING"):
            assert client.complete("s", "u") == "cut off"
        assert any("max_tokens" in r.message for r in caplog.records)

    def test_fallback_block_does_not_leak_into_text(self):
        """With server-side fallbacks a non-text block may come first."""
        fallback = SimpleNamespace(type="fallback", model="claude-sonnet-5")
        client, _ = _claude([_response([fallback, _text("Answer.")])])
        assert client.complete("s", "u") == "Answer."


# ---------------------------------------------------------------------------
# Provider selection and retry classification
# ---------------------------------------------------------------------------

@pytest.fixture()
def fresh_llm_singleton():
    from netdocs.llm.client import reset_llm_client

    reset_llm_client()
    yield
    reset_llm_client()


class TestProviderSelection:
    @pytest.mark.parametrize("name", ["claude", "anthropic", "Claude"])
    def test_resolve_claude_and_alias(self, monkeypatch, name):
        from netdocs.config import settings
        from netdocs.llm.client import _resolve_provider

        monkeypatch.setattr(settings, "llm_provider", name)
        assert _resolve_provider() == "claude"

    def test_legacy_openai_default_prefers_claude_key(self, monkeypatch):
        from netdocs.config import settings
        from netdocs.llm.client import _resolve_provider

        monkeypatch.setattr(settings, "llm_provider", "openai")
        monkeypatch.setattr(settings, "openai_api_key", "")
        monkeypatch.setattr(settings, "anthropic_api_key", "test-placeholder")
        monkeypatch.setattr(settings, "gemini_api_key", "test-placeholder")
        assert _resolve_provider() == "claude"

    def test_gemini_still_selectable(self, monkeypatch):
        from netdocs.config import settings
        from netdocs.llm.client import _resolve_provider

        monkeypatch.setattr(settings, "llm_provider", "gemini")
        monkeypatch.setattr(settings, "anthropic_api_key", "test-placeholder")
        assert _resolve_provider() == "gemini"

    def test_factory_wraps_claude_client(self, monkeypatch, fresh_llm_singleton):
        import netdocs.llm.client as m
        from netdocs.config import settings

        monkeypatch.setattr(settings, "llm_provider", "claude")

        class _Stub(m.ClaudeClient):
            def __init__(self, *a, **kw):
                super().__init__(client=_FakeAnthropic([]))

        monkeypatch.setattr(m, "ClaudeClient", _Stub)
        llm = m.get_llm_client()
        assert isinstance(llm, m.RetryingLLMClient)
        assert isinstance(llm.inner, _Stub)

    def test_factory_falls_back_when_sdk_missing(self, monkeypatch, fresh_llm_singleton):
        import netdocs.llm.client as m
        from netdocs.config import settings

        monkeypatch.setattr(settings, "llm_provider", "claude")

        def _boom(*a, **kw):
            raise ImportError("anthropic is not installed. Run: pip install 'netdocs[claude]'")

        monkeypatch.setattr(m, "ClaudeClient", _boom)
        assert isinstance(m.get_llm_client(), m.ExtractiveClient)

    @pytest.mark.parametrize("exc", [
        Exception("Error code: 529 - overloaded_error"),
        Exception("Overloaded"),
        type("APIConnectionError", (Exception,), {})("connection reset"),
        type("APITimeoutError", (Exception,), {})("timed out"),
    ])
    def test_claude_transient_errors_are_retryable(self, exc):
        from netdocs.llm.client import _is_retryable_error

        assert _is_retryable_error(exc)

    def test_auth_error_is_not_retryable(self):
        from netdocs.llm.client import _is_retryable_error

        assert not _is_retryable_error(Exception("Error code: 401 - invalid x-api-key"))

    def test_rate_limit_degrades_to_extractive(self):
        from netdocs.llm.client import DEGRADED_PREFIX, RetryingLLMClient

        client, _ = _claude([Exception("Error code: 429 - rate_limit_error")])
        wrapped = RetryingLLMClient(client, max_attempts=1, _sleep=lambda s: None)
        out = wrapped.complete("Context: BGP hold time is 90 seconds.", "q")
        assert out.startswith(DEGRADED_PREFIX)


# ---------------------------------------------------------------------------
# Tool definitions
# ---------------------------------------------------------------------------

class TestToolDefinitions:
    def test_registry_tools_have_schemas_and_stable_order(self):
        from netdocs.agent.loop import build_claude_tools
        from netdocs.agent.tools import TOOL_REGISTRY

        tools = build_claude_tools(TOOL_REGISTRY)
        names = [t["name"] for t in tools]
        assert names == sorted(names)
        assert set(names) == set(TOOL_REGISTRY)
        for tool in tools:
            schema = tool["input_schema"]
            assert schema["type"] == "object"
            assert schema["additionalProperties"] is False
            assert tool["description"]
        # Byte-identical across calls, so the prefix stays cacheable
        assert json.dumps(tools) == json.dumps(build_claude_tools(TOOL_REGISTRY))

    def test_required_fields(self):
        from netdocs.agent.tools import TOOL_REGISTRY

        assert TOOL_REGISTRY["parse_config"].input_schema["required"] == ["filename"]
        assert TOOL_REGISTRY["check_neighbor_state"].input_schema["required"] == ["device"]
        assert set(TOOL_REGISTRY["draft_change_plan"].input_schema["required"]) == {"intent", "device"}
        assert TOOL_REGISTRY["find_related_tickets"].input_schema["required"] == ["query"]


# ---------------------------------------------------------------------------
# Native tool-use agent loop
# ---------------------------------------------------------------------------

def _registry(**extra):
    from netdocs.agent.tools import ToolSpec

    calls: list[dict] = []

    def _lookup(args: dict) -> dict:
        calls.append(args)
        return {"device": args.get("device"), "state": "Established"}

    def _explode(args: dict) -> dict:
        raise RuntimeError("device unreachable")

    def _change(args: dict) -> dict:
        return {"plan": f"change on {args.get('device')}"}

    registry = {
        "lookup": ToolSpec(
            name="lookup",
            description="Look up BGP state",
            fn=_lookup,
            timeout_seconds=5.0,
            input_schema={
                "type": "object",
                "properties": {"device": {"type": "string"}},
                "required": ["device"],
                "additionalProperties": False,
            },
        ),
        "explode": ToolSpec(name="explode", description="Always fails", fn=_explode, timeout_seconds=5.0),
        "change": ToolSpec(
            name="change", description="Draft a change", fn=_change,
            requires_approval=True, timeout_seconds=5.0,
        ),
    }
    registry.update(extra)
    return registry, calls


def _agent(responses, *, registry=None, wrap=False, **kwargs):
    from netdocs.agent.loop import AgentLoop
    from netdocs.llm.client import RetryingLLMClient

    client, fake = _claude(responses)
    llm = RetryingLLMClient(client, max_attempts=1) if wrap else client
    if registry is None:
        registry, _ = _registry()
    kwargs.setdefault("require_approval", False)
    loop = AgentLoop(llm, tool_registry=registry, native_tools=True, **kwargs)
    return loop, fake


class TestNativeAgentLoop:
    def test_tool_round_trip(self):
        registry, calls = _registry()
        loop, fake = _agent(
            [
                _response(
                    [_thinking(), _text("Checking."), _tool_use("lookup", {"device": "R1"}, "tu_1")],
                    stop_reason="tool_use",
                ),
                _response([_text("R1's BGP session is Established.")]),
            ],
            registry=registry,
        )
        result = loop.run("Is BGP up on R1?")

        assert result.final_answer == "R1's BGP session is Established."
        assert not result.aborted
        assert calls == [{"device": "R1"}]
        assert [s.type for s in result.steps] == ["tool_call", "final_answer"]

        first = fake.calls[0][1]
        assert first["tools"][0]["name"] == "change"  # sorted
        assert first["cache_control"] == {"type": "ephemeral"}
        assert first["messages"] == [{"role": "user", "content": "Is BGP up on R1?"}]

        second = fake.calls[1][1]["messages"]
        assert len(second) == 3
        # The assistant turn goes back unchanged, thinking block included
        assert second[1]["role"] == "assistant"
        assert [b.type for b in second[1]["content"]] == ["thinking", "text", "tool_use"]
        # One user message carries the tool_result
        assert second[2]["role"] == "user"
        (tool_result,) = second[2]["content"]
        assert tool_result["type"] == "tool_result"
        assert tool_result["tool_use_id"] == "tu_1"
        assert json.loads(tool_result["content"]) == {"device": "R1", "state": "Established"}
        assert "is_error" not in tool_result

    def test_parallel_tool_calls_answered_in_one_message(self):
        loop, fake = _agent([
            _response(
                [_tool_use("lookup", {"device": "R1"}, "a"), _tool_use("lookup", {"device": "R2"}, "b")],
                stop_reason="tool_use",
            ),
            _response([_text("Both up.")]),
        ])
        result = loop.run("q")
        assert result.final_answer == "Both up."
        results = fake.calls[1][1]["messages"][2]["content"]
        assert [r["tool_use_id"] for r in results] == ["a", "b"]

    def test_tool_exception_is_error_result(self):
        loop, fake = _agent([
            _response([_tool_use("explode", {}, "x")], stop_reason="tool_use"),
            _response([_text("The device could not be reached.")]),
        ])
        result = loop.run("q")
        assert result.steps[0].type == "error"
        assert result.steps[0].error_kind == "execution"
        tool_result = fake.calls[1][1]["messages"][2]["content"][0]
        assert tool_result["is_error"] is True
        assert "device unreachable" in tool_result["content"]

    def test_unknown_tool_is_error_result(self):
        loop, fake = _agent([
            _response([_tool_use("ghost", {}, "g")], stop_reason="tool_use"),
            _response([_text("No such tool.")]),
        ])
        result = loop.run("q")
        assert result.steps[0].error_kind == "not_found"
        assert fake.calls[1][1]["messages"][2]["content"][0]["is_error"] is True

    def test_approval_denied_aborts_without_running_tool(self):
        ran: list = []
        from netdocs.agent.tools import ToolSpec

        registry, _ = _registry(change=ToolSpec(
            name="change", description="Draft a change",
            fn=lambda args: ran.append(args) or {"ok": True},
            requires_approval=True, timeout_seconds=5.0,
        ))
        loop, fake = _agent(
            [
                _response([_tool_use("change", {"device": "R1"}, "c")], stop_reason="tool_use"),
                # After an abort the loop writes a short summary of what it gathered
                _response([_text("Stopped: the change needs approval.")]),
            ],
            registry=registry,
            require_approval=True,
            approval_callback=lambda name, args: False,
        )
        result = loop.run("Shut down R1's uplink")
        assert result.aborted
        assert "approval denied" in result.abort_reason
        assert ran == []
        assert len(fake.calls) == 2
        # The summary request is plain text: no tools offered, so nothing can run
        assert "tools" not in fake.calls[1][1]

    def test_approval_granted_runs_tool(self):
        seen: list = []
        loop, _ = _agent(
            [
                _response([_tool_use("change", {"device": "R1"}, "c")], stop_reason="tool_use"),
                _response([_text("Plan drafted.")]),
            ],
            require_approval=True,
            approval_callback=lambda name, args: seen.append((name, args)) or True,
        )
        result = loop.run("Draft a change for R1")
        assert seen == [("change", {"device": "R1"})]
        assert result.final_answer == "Plan drafted."
        assert result.steps[0].type == "tool_call"

    def test_duplicate_call_aborts(self):
        same = _tool_use("lookup", {"device": "R1"}, "d1")
        again = _tool_use("lookup", {"device": "R1"}, "d2")
        loop, _ = _agent([
            _response([same], stop_reason="tool_use"),
            _response([again], stop_reason="tool_use"),
            _response([_text("unused")]),
        ])
        result = loop.run("q")
        assert result.aborted
        assert "duplicate" in result.abort_reason

    def test_max_steps_aborts(self):
        responses = [
            _response([_tool_use("lookup", {"device": f"R{i}"}, f"t{i}")], stop_reason="tool_use")
            for i in range(10)
        ]
        loop, _ = _agent(responses + [_response([_text("synth")])], max_steps=3)
        result = loop.run("q")
        assert result.aborted
        assert "max_steps" in result.abort_reason
        assert sum(1 for s in result.steps if s.type == "tool_call") == 3

    def test_refusal_ends_loop(self):
        loop, _ = _agent([_response([], stop_reason="refusal")])
        result = loop.run("q")
        assert result.steps[-1].type == "final_answer"
        assert "can't help" in result.final_answer

    def test_rate_limit_degrades(self):
        loop, _ = _agent([
            Exception("Error code: 429 - rate_limit_error"),
            Exception("Error code: 429 - rate_limit_error"),
        ])
        result = loop.run("What is the BGP state on LON-DC01-RTR01?")
        assert result.degraded
        assert result.final_answer

    def test_retrying_wrapper_is_unwrapped(self):
        loop, fake = _agent([_response([_text("Direct answer.")])], wrap=True)
        result = loop.run("q")
        assert result.final_answer == "Direct answer."
        assert "tools" in fake.calls[0][1]

    def test_tool_result_truncated(self):
        from netdocs.agent.loop import _MAX_TOOL_RESULT_CHARS
        from netdocs.agent.tools import ToolSpec

        big = ToolSpec(name="big", description="huge", fn=lambda a: "x" * (_MAX_TOOL_RESULT_CHARS + 500))
        registry, _ = _registry(big=big)
        loop, fake = _agent(
            [
                _response([_tool_use("big", {}, "b")], stop_reason="tool_use"),
                _response([_text("ok")]),
            ],
            registry=registry,
        )
        loop.run("q")
        content = fake.calls[1][1]["messages"][2]["content"][0]["content"]
        assert len(content) < _MAX_TOOL_RESULT_CHARS + 100
        assert content.endswith("[truncated]")


class TestNativeModeSelection:
    def test_native_off_uses_json_loop(self):
        from netdocs.agent.loop import AgentLoop
        from netdocs.llm.client import ClaudeClient

        client = MagicMock(spec=ClaudeClient)
        client.complete.return_value = json.dumps({"action": "final_answer", "answer": "JSON path."})
        type(client).supports_native_tools = True  # irrelevant when native_tools=False
        loop = AgentLoop(client, native_tools=False, require_approval=False)
        assert loop.run("q").final_answer == "JSON path."
        client.create_message.assert_not_called()

    def test_plain_clients_never_go_native(self):
        from netdocs.agent.loop import AgentLoop

        llm = MagicMock()
        llm.complete.return_value = json.dumps({"action": "final_answer", "answer": "fine"})
        loop = AgentLoop(llm, native_tools=True, require_approval=False)
        assert loop._native_client() is None
        assert loop.run("q").final_answer == "fine"


# ---------------------------------------------------------------------------
# Real SDK, fake network: checks the SDK accepts and serialises the request
# ---------------------------------------------------------------------------

class TestRealSdkSerialisation:
    """Runs the installed ``anthropic`` SDK against a fake HTTP transport.

    Skipped when the ``claude`` extra isn't installed. Nothing leaves the
    machine: the transport answers every request locally.
    """

    def _sdk(self, seen: list):
        anthropic = pytest.importorskip("anthropic")
        httpx2 = pytest.importorskip("httpx2")

        def handler(request):
            seen.append((request.headers.get("anthropic-beta"), json.loads(request.content)))
            return httpx2.Response(200, json={
                "id": "msg_test", "type": "message", "role": "assistant",
                "model": "claude-sonnet-5-5",
                "content": [{"type": "text", "text": "hello"}],
                "stop_reason": "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 2,
                          "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            })

        return anthropic.Anthropic(
            api_key="test-placeholder",
            http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
            max_retries=0,
        )

    def test_sonnet_request_body(self):
        from netdocs.llm.client import ClaudeClient

        seen: list = []
        client = ClaudeClient(client=self._sdk(seen), model="claude-sonnet-5-5")
        assert client.complete("sys", "q") == "hello"
        beta, body = seen[0]
        assert beta == "server-side-fallback-2026-07-01"
        assert body["fallbacks"] == "default"
        assert body["output_config"] == {"effort": "medium"}
        assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert "temperature" not in body

    def test_agent_request_body(self):
        from netdocs.agent.loop import build_claude_tools
        from netdocs.agent.tools import TOOL_REGISTRY
        from netdocs.llm.client import ClaudeClient

        seen: list = []
        client = ClaudeClient(client=self._sdk(seen), model="claude-haiku-5-5")
        client.create_message(
            system="s",
            messages=[{"role": "user", "content": "x"}],
            tools=build_claude_tools(TOOL_REGISTRY),
            cache_conversation=True,
        )
        beta, body = seen[0]
        assert beta is None  # Haiku: plain endpoint, no fallbacks
        assert body["cache_control"] == {"type": "ephemeral"}
        assert len(body["tools"]) == len(TOOL_REGISTRY)
