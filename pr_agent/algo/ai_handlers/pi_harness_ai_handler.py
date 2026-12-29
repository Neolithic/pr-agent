"""AI handler that answers a prompt with a pi coding-agent run inside the repository checkout.

One ``chat_completion`` call is one ``pi --print`` run. pi gets PR-Agent's system prompt (plus the
harness instructions), the user prompt (title, description, the packed diff and the required output
format) and tools on the checked-out repository. It reads the code around the diff and ends with the
same YAML answer a chat model returns, so PR-Agent's diff packing, schema validation, inline comments
and fallback-model chain stay as they are. See docs/docs/usage-guide/pi_harness_review.md.
"""

import asyncio
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.run_details import record_ai_call
from pr_agent.algo.token_budget import FallbackEligibleError
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

# PR-Agent (LiteLLM) model prefixes and the pi provider each stands for. An unlisted prefix is
# handed to pi unchanged as its own ``provider/id`` form.
PI_PROVIDER_BY_MODEL_PREFIX = {
    "anthropic": "anthropic",
    "openai": "openai",
    "openrouter": "openrouter",
    "gemini": "google",
    "deepseek": "deepseek",
    "groq": "groq",
    "mistral": "mistral",
    "xai": "xai",
}
# Bare model names (no provider prefix) and the provider that serves them.
PI_PROVIDER_BY_BARE_MODEL_START = (
    ("claude-", "anthropic"),
    ("gpt-", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("gemini-", "google"),
    ("deepseek-", "deepseek"),
    ("grok-", "xai"),
)
# pi reads a provider's key from the first name; the second is the PR-Agent setting a workflow
# may have filled instead (OPENROUTER__KEY and the like).
PROVIDER_KEY_SOURCES = {
    "anthropic": ("ANTHROPIC_API_KEY", "anthropic.key"),
    "openai": ("OPENAI_API_KEY", "openai.key"),
    "openrouter": ("OPENROUTER_API_KEY", "openrouter.key"),
    "google": ("GEMINI_API_KEY", "google_ai_studio.gemini_api_key"),
    "deepseek": ("DEEPSEEK_API_KEY", "deepseek.key"),
    "groq": ("GROQ_API_KEY", "groq.key"),
    "mistral": ("MISTRAL_API_KEY", "mistral.key"),
    "xai": ("XAI_API_KEY", "xai.key"),
}
# What the harness needs to run its tools. Nothing else from the CI job (GITHUB_TOKEN, other
# provider keys, PR-Agent's settings) reaches the commands the model runs.
HARNESS_BASE_ENV_VARS = (
    "PATH", "HOME", "LANG", "LC_ALL", "TERM", "TMPDIR",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
    "http_proxy", "https_proxy", "no_proxy", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
)
# pi options that make one run reproducible: no saved session, no user or project extensions,
# skills, templates, themes or MCP servers, and no trust in files the reviewed repository ships.
PI_FIXED_OPTIONS = (
    "--print", "--mode", "json", "--no-session", "--no-extensions", "--no-skills",
    "--no-prompt-templates", "--no-themes", "--no-mcp", "--no-approve",
)
# Stdin carries the review request; this closing line is the prompt's last paragraph.
CLOSING_MESSAGE = (
    "The text above is the review request. Explore the repository checkout as instructed, "
    "then answer with the requested YAML only."
)
STDERR_TAIL_CHARS = 1500


@dataclass
class HarnessRun:
    """What one pi JSON event stream amounts to."""

    text: str = ""
    stop_reason: str = ""
    error: str = ""
    usage: dict = field(default_factory=dict)
    turns: int = 0
    tool_calls: int = 0


def split_model_for_pi(model: str) -> tuple[str | None, str]:
    """Return the pi provider and model id that a PR-Agent model name selects.

    ``openrouter/deepseek/deepseek-v4.1-flash-1214`` gives ``("openrouter", "deepseek/deepseek-v4.1-flash-1214")``
    and ``claude-opus-5-6`` gives ``("anthropic", "claude-opus-5-6")``. A bare name of an unknown family has
    no provider: pi then picks the provider that has credentials for it.
    """
    model = model.strip()
    prefix, separator, rest = model.partition("/")
    if separator:
        return PI_PROVIDER_BY_MODEL_PREFIX.get(prefix.lower(), prefix), rest
    lowered = model.lower()
    for start, provider in PI_PROVIDER_BY_BARE_MODEL_START:
        if lowered.startswith(start):
            return provider, model
    return None, model


def harness_environment(provider: str | None, settings, passthrough) -> dict[str, str]:
    """Build the environment of one harness run: tool basics, the provider key and approved extras."""
    names = (*HARNESS_BASE_ENV_VARS, *(str(name) for name in passthrough or ()))
    env = {name: os.environ[name] for name in names if name in os.environ}
    env.setdefault("HOME", tempfile.gettempdir())
    key_var, setting_name = PROVIDER_KEY_SOURCES.get(provider or "", (None, None))
    if key_var:
        key = os.environ.get(key_var) or settings.get(setting_name, None)
        if key:
            env[key_var] = str(key)
    # The runner checks the repository out as its own user and the action container runs as
    # root: git refuses the directory unless it is marked safe.
    env.update({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "safe.directory", "GIT_CONFIG_VALUE_0": "*"})
    env.update({"PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0"})
    return env


def parse_harness_events(jsonl: str) -> HarnessRun:
    """Reduce a pi ``--mode json`` event stream to the last assistant answer and run counters."""
    run = HarnessRun()
    for line in jsonl.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("type")
        if kind == "turn_start":
            run.turns += 1
        elif kind == "tool_execution_start":
            run.tool_calls += 1
        elif kind == "message_end":
            _apply_assistant_message(run, event.get("message") or {})
    return run


def _apply_assistant_message(run: HarnessRun, message: dict) -> None:
    if message.get("role") != "assistant":
        return
    content = message.get("content")
    blocks = content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
    text = "\n".join(
        block.get("text", "") for block in blocks if isinstance(block, dict) and block.get("type") == "text"
    ).strip()
    if text:
        run.text = text
    run.stop_reason = str(message.get("stopReason") or run.stop_reason)
    run.error = str(message.get("errorMessage") or "")
    if isinstance(message.get("usage"), dict):
        _add_usage(run.usage, message["usage"])


def _add_usage(total: dict, usage: dict) -> None:
    """Sum one assistant message's usage into the run total; pi reports usage per response."""
    for name in ("input", "output", "cacheRead", "cacheWrite", "totalTokens"):
        total[name] = total.get(name, 0) + int(usage.get(name) or 0)
    cost = usage.get("cost") or {}
    if isinstance(cost, dict) and cost.get("total") is not None:
        total.setdefault("cost", {})["total"] = total.get("cost", {}).get("total", 0) + float(cost["total"])


def usage_record(usage: dict):
    """Give pi's usage the attribute names PR-Agent's run details read."""
    prompt_tokens = int(usage.get("input") or 0) + int(usage.get("cacheRead") or 0) + int(usage.get("cacheWrite") or 0)
    completion_tokens = int(usage.get("output") or 0)
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=int(usage.get("totalTokens") or prompt_tokens + completion_tokens),
    )


class PiHarnessAIHandler(BaseAiHandler):
    """Runs the pi coding agent on the repository checkout for every model call."""

    def __init__(self):
        super().__init__()
        self.main_pr_language = None

    @property
    def deployment_id(self):
        return None

    @staticmethod
    def _workspace() -> str:
        settings = get_settings()
        configured = str(settings.pi_harness.get("workspace", "") or "").strip()
        workspace = configured or os.environ.get("GITHUB_WORKSPACE") or os.getcwd()
        if not Path(workspace).is_dir():
            raise FallbackEligibleError(f"The harness workspace {workspace!r} is not a directory")
        return workspace

    @staticmethod
    def _command(provider: str | None, pi_model: str, system_prompt_path: Path) -> list[str]:
        settings = get_settings()
        configured_tools = settings.pi_harness.get("tools", None) or ["read", "grep", "find", "ls", "bash"]
        tools = [str(tool) for tool in configured_tools]
        command = [
            str(settings.pi_harness.get("command", "pi") or "pi"), *PI_FIXED_OPTIONS,
            "--tools", ",".join(tools),
            "--thinking", str(settings.pi_harness.get("thinking", "medium") or "medium"),
            "--system-prompt", str(system_prompt_path),
            "--model", pi_model,
        ]
        if provider:
            command += ["--provider", provider]
        if not settings.pi_harness.get("load_context_files", True):
            command.append("--no-context-files")
        command += [str(argument) for argument in (settings.pi_harness.get("extra_args", None) or [])]
        command += ["--", CLOSING_MESSAGE]
        return command

    async def chat_completion(
        self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str = None,
    ):
        if img_path:
            get_logger().warning("The pi harness handler ignores images")
        settings = get_settings()
        provider, pi_model = split_model_for_pi(model)
        workspace = self._workspace()
        timeout = float(settings.pi_harness.get("timeout_seconds", 1500) or 1500)
        run_dir = Path(tempfile.mkdtemp(prefix="pr-agent-pi-"))
        try:
            system_prompt_path = run_dir / "system_prompt.md"
            instructions = str(settings.pi_harness.get("instructions", "") or "").strip()
            system_prompt_path.write_text(system.rstrip() + ("\n\n" + instructions if instructions else "") + "\n")
            command = self._command(provider, pi_model, system_prompt_path)
            env = harness_environment(provider, settings, settings.pi_harness.get("environment_passthrough", None))
            # A fresh agent directory: no user settings, no cached state from another run.
            env["PI_CODING_AGENT_DIR"] = str(run_dir / "agent")
            get_logger().info(
                f"Harness review started with {model} in {workspace}; tools {command[command.index('--tools') + 1]}"
            )
            started = time.monotonic()
            run, return_code, stderr = await self._run_pi(command, workspace, env, user, timeout, model)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
        duration = round(time.monotonic() - started, 1)
        if run.stop_reason in ("error", "aborted"):
            raise FallbackEligibleError(f"The {model} harness run ended with {run.stop_reason}: {run.error[:300]}")
        if not run.text:
            raise FallbackEligibleError(
                f"The {model} harness run gave no answer (exit code {return_code}): {stderr[-STDERR_TAIL_CHARS:]}"
            )
        cost = (run.usage.get("cost") or {}).get("total") if isinstance(run.usage, dict) else None
        get_logger().info(
            f"Harness review finished with {model}: {run.turns} turns, {run.tool_calls} tool calls, {duration} s, "
            f"stop reason {run.stop_reason or 'unknown'}, exit code {return_code}",
            artifact={"usage": run.usage},
        )
        record_ai_call(usage_record(run.usage), model=model, cost_usd=cost or None)
        finish_reason = "length" if run.stop_reason == "length" else "stop"
        return run.text, finish_reason

    @staticmethod
    async def _run_pi(command, workspace, env, request, timeout, model):
        """Run pi once with the review request on stdin; a timeout counts as a failed model attempt."""
        try:
            process = await asyncio.create_subprocess_exec(
                *command, cwd=workspace, env=env,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            )
        except OSError as error:
            raise FallbackEligibleError(f"Cannot start the harness command {command[0]!r}: {error}") from error
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate((request.rstrip() + "\n").encode()), timeout)
        except TimeoutError:
            process.kill()
            await process.wait()
            raise FallbackEligibleError(f"The {model} harness run exceeded {int(timeout)} seconds") from None
        run = parse_harness_events(stdout.decode(errors="replace"))
        return run, process.returncode, stderr.decode(errors="replace")
