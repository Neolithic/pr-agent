"""Tests for the pi harness AI handler and the handler factory."""

import asyncio
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from pr_agent.algo.ai_handlers import ai_handler_factory
from pr_agent.algo.ai_handlers import pi_harness_ai_handler as harness
from pr_agent.algo.ai_handlers.pi_harness_ai_handler import (
    CLOSING_MESSAGE,
    PiHarnessAIHandler,
    harness_environment,
    parse_harness_events,
    split_model_for_pi,
    usage_record,
)
from pr_agent.algo.token_budget import FallbackEligibleError


class _Settings:
    """The parts of the Dynaconf settings the handler reads."""

    def __init__(self, harness_values=None, config_values=None, **others):
        self._harness = dict(harness_values or {})
        self._others = others
        self.config = SimpleNamespace(get=lambda key, default=None: (config_values or {}).get(key, default))
        self.pi_harness = SimpleNamespace(get=lambda name, fallback=None: self._harness.get(name, fallback))

    def get(self, key, default=None):
        return self._others.get(key, default)


def _event(kind, **fields):
    return json.dumps({"type": kind, **fields})


def _assistant_end(text, stop_reason="stop", usage=None, **extra):
    message = {"role": "assistant", "content": [{"type": "text", "text": text}], "stopReason": stop_reason, **extra}
    if usage is not None:
        message["usage"] = usage
    return _event("message_end", message=message)


def _fake_pi(tmp_path, body: str) -> Path:
    """Write an executable stand-in for pi whose Python body gets argv, stdin text and a record path."""
    record_path = tmp_path / "record.json"
    script = tmp_path / "fake-pi"
    script.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys, time\n"
        f"RECORD = {str(record_path)!r}\n"
        "argv = sys.argv[1:]\n"
        "stdin_text = sys.stdin.read()\n"
        "system_prompt = open(argv[argv.index('--system-prompt') + 1]).read() if '--system-prompt' in argv else ''\n"
        "json.dump({'argv': argv, 'stdin': stdin_text, 'cwd': os.getcwd(), 'env_keys': sorted(os.environ),"
        " 'system_prompt': system_prompt}, open(RECORD, 'w'))\n"
        + body
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _handler_with(monkeypatch, harness_values, **others) -> PiHarnessAIHandler:
    settings = _Settings(harness_values, **others)
    monkeypatch.setattr(harness, "get_settings", lambda: settings)
    return PiHarnessAIHandler()


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("openrouter/deepseek/deepseek-v4.1-flash-1214", ("openrouter", "deepseek/deepseek-v4.1-flash-1214")),
        ("anthropic/claude-opus-5-6", ("anthropic", "claude-opus-5-6")),
        ("claude-opus-5-6", ("anthropic", "claude-opus-5-6")),
        ("gpt-6.1-sol", ("openai", "gpt-6.1-sol")),
        ("o3", ("openai", "o3")),
        ("gemini/gemini-3.8-flash", ("google", "gemini-3.8-flash")),
        ("zai/glm-5.3-flash", ("zai", "glm-5.3-flash")),
        ("some-local-model", (None, "some-local-model")),
    ],
)
def test_split_model_for_pi_maps_pr_agent_names_to_pi_provider_and_id(model, expected):
    assert split_model_for_pi(model) == expected


def test_harness_environment_passes_tool_basics_and_the_provider_key_only(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.setenv("GITHUB_TOKEN", "ghs_secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ant-key")
    monkeypatch.setenv("CONFIG__MODEL", "x")
    monkeypatch.setenv("CUSTOM_CA_BUNDLE", "/certs/ca.pem")
    env = harness_environment("openrouter", _Settings(), ["CUSTOM_CA_BUNDLE"])
    checks = []
    for forbidden in ("GITHUB_TOKEN", "ANTHROPIC_API_KEY", "CONFIG__MODEL"):
        checks.append(f"{forbidden} present") if forbidden in env else None
    checks.append("key") if env.get("OPENROUTER_API_KEY") != "or-key" else None
    checks.append("path") if env.get("PATH") != "/usr/bin" else None
    checks.append("passthrough") if env.get("CUSTOM_CA_BUNDLE") != "/certs/ca.pem" else None
    checks.append("safe.directory") if env.get("GIT_CONFIG_VALUE_0") != "*" else None
    assert not [check for check in checks if check]


def test_harness_environment_reads_the_key_from_settings_when_the_variable_is_unset(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = harness_environment("anthropic", _Settings(**{"anthropic.key": "from-settings"}), None)
    assert env["ANTHROPIC_API_KEY"] == "from-settings"


def test_parse_harness_events_keeps_the_last_assistant_text_and_counts_the_run():
    usage = {"input": 10, "output": 5, "cacheRead": 100, "cacheWrite": 0, "totalTokens": 115, "cost": {"total": 0.01}}
    stream = "\n".join([
        _event("session", version=3, id="x"),
        _event("turn_start"),
        _event("message_end", message={"role": "user", "content": "hi"}),
        _assistant_end("Looking at the files.", stop_reason="toolUse",
                       usage={"input": 1, "output": 1, "totalTokens": 2, "cost": {"total": 0.005}}),
        _event("tool_execution_start", toolCallId="1", toolName="read", args={}),
        _event("turn_start"),
        "not json at all",
        "",
        _assistant_end("review:\n  key_issues_to_review: []", usage=usage),
    ])
    run = parse_harness_events(stream)
    record = usage_record(run.usage)
    assert (run.text, run.stop_reason, run.turns, run.tool_calls, round(run.usage["cost"]["total"], 3)) == (
        "review:\n  key_issues_to_review: []", "stop", 2, 1, 0.015)
    assert (record.prompt_tokens, record.completion_tokens, record.total_tokens) == (111, 6, 117)


def test_parse_harness_events_records_an_error_message():
    run = parse_harness_events(_assistant_end("", stop_reason="error", errorMessage="401 unauthorized"))
    assert (run.text, run.stop_reason, run.error) == ("", "error", "401 unauthorized")


def test_chat_completion_runs_pi_in_the_workspace_with_the_request_on_stdin(tmp_path, monkeypatch):
    workspace = tmp_path / "repo"
    workspace.mkdir()
    answer = "review:\n  key_issues_to_review: []"
    script = _fake_pi(tmp_path, f"print({_assistant_end(answer, usage={'input': 3, 'output': 2})!r})\n")
    monkeypatch.setenv("GITHUB_TOKEN", "ghs_secret")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    handler = _handler_with(monkeypatch, {
        "command": str(script), "workspace": str(workspace), "tools": ["read", "grep"], "thinking": "low",
        "instructions": "Be brief.", "extra_args": ["--verbose"],
    })

    text, finish_reason = asyncio.run(handler.chat_completion("openrouter/deepseek/x", "SYSTEM", "USER DIFF"))

    record = json.loads((tmp_path / "record.json").read_text())
    argv = record["argv"]
    checks = []
    checks.append("answer") if (text, finish_reason) != (answer, "stop") else None
    checks.append("cwd") if record["cwd"] != str(workspace) else None
    checks.append("provider") if argv[argv.index("--provider") + 1] != "openrouter" else None
    checks.append("model") if argv[argv.index("--model") + 1] != "deepseek/x" else None
    checks.append("tools") if argv[argv.index("--tools") + 1] != "read,grep" else None
    checks.append("thinking") if argv[argv.index("--thinking") + 1] != "low" else None
    fixed_options = {"--print", "--no-session", "--no-approve", "--no-extensions"}
    checks.append("fixed options") if not fixed_options <= set(argv) else None
    checks.append("extra args") if "--verbose" not in argv else None
    checks.append("closing message") if argv[-2:] != ["--", CLOSING_MESSAGE] else None
    checks.append("stdin") if not record["stdin"].startswith("USER DIFF") else None
    checks.append("system prompt") if record["system_prompt"] != "SYSTEM\n\nBe brief.\n" else None
    checks.append("GITHUB_TOKEN leaked") if "GITHUB_TOKEN" in record["env_keys"] else None
    checks.append("key missing") if "OPENROUTER_API_KEY" not in record["env_keys"] else None
    checks.append("agent dir") if "PI_CODING_AGENT_DIR" not in record["env_keys"] else None
    assert not [check for check in checks if check]


def test_chat_completion_without_an_answer_is_a_failed_model_attempt(tmp_path, monkeypatch):
    script = _fake_pi(tmp_path, "print('bad key', file=sys.stderr)\nsys.exit(1)\n")
    handler = _handler_with(monkeypatch, {"command": str(script), "workspace": str(tmp_path)})
    with pytest.raises(FallbackEligibleError, match="exit code 1"):
        asyncio.run(handler.chat_completion("claude-opus-5-6", "S", "U"))


def test_chat_completion_reports_a_truncated_answer_as_length(tmp_path, monkeypatch):
    script = _fake_pi(tmp_path, f"print({_assistant_end('review:', stop_reason='length')!r})\n")
    handler = _handler_with(monkeypatch, {"command": str(script), "workspace": str(tmp_path)})
    assert asyncio.run(handler.chat_completion("claude-opus-5-6", "S", "U")) == ("review:", "length")


def test_chat_completion_error_stop_reason_is_a_failed_model_attempt(tmp_path, monkeypatch):
    script = _fake_pi(tmp_path, f"print({_assistant_end('', stop_reason='error', errorMessage='429 busy')!r})\n")
    handler = _handler_with(monkeypatch, {"command": str(script), "workspace": str(tmp_path)})
    with pytest.raises(FallbackEligibleError, match="429 busy"):
        asyncio.run(handler.chat_completion("claude-opus-5-6", "S", "U"))


def test_chat_completion_timeout_is_a_failed_model_attempt(tmp_path, monkeypatch):
    script = _fake_pi(tmp_path, "time.sleep(5)\n")
    handler = _handler_with(monkeypatch, {"command": str(script), "workspace": str(tmp_path), "timeout_seconds": 0.5})
    with pytest.raises(FallbackEligibleError, match="exceeded 0 seconds"):
        asyncio.run(handler.chat_completion("claude-opus-5-6", "S", "U"))


def test_chat_completion_missing_command_is_a_failed_model_attempt(tmp_path, monkeypatch):
    handler = _handler_with(monkeypatch, {"command": str(tmp_path / "no-such-pi"), "workspace": str(tmp_path)})
    with pytest.raises(FallbackEligibleError, match="Cannot start"):
        asyncio.run(handler.chat_completion("claude-opus-5-6", "S", "U"))


def test_chat_completion_rejects_a_missing_workspace(tmp_path, monkeypatch):
    handler = _handler_with(monkeypatch, {"command": "pi", "workspace": str(tmp_path / "gone")})
    with pytest.raises(FallbackEligibleError, match="not a directory"):
        asyncio.run(handler.chat_completion("claude-opus-5-6", "S", "U"))


def test_workspace_defaults_to_the_github_workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_WORKSPACE", str(tmp_path))
    handler = _handler_with(monkeypatch, {"workspace": ""})
    assert handler._workspace() == str(tmp_path)


def test_factory_creates_the_configured_handler(monkeypatch):
    settings = _Settings(config_values={"ai_handler": "Pi_Harness"})
    monkeypatch.setattr(ai_handler_factory, "get_settings", lambda: settings)
    assert isinstance(ai_handler_factory.create_configured_ai_handler(), PiHarnessAIHandler)


def test_factory_rejects_an_unknown_handler_name(monkeypatch):
    monkeypatch.setattr(ai_handler_factory, "get_settings", lambda: _Settings(config_values={"ai_handler": "magic"}))
    with pytest.raises(ValueError, match="magic"):
        ai_handler_factory.create_configured_ai_handler()


def test_factory_defaults_to_litellm(monkeypatch):
    monkeypatch.setattr(ai_handler_factory, "get_settings", lambda: _Settings())
    assert ai_handler_factory.configured_ai_handler_name() == "litellm"
