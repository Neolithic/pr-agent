---
title: "Harness review"
sidebar_position: 9
---

# Harness review

`config.ai_handler = "pi_harness"` replaces the single chat completion behind a command with a run of
the [pi coding agent](https://github.com/earendil-works/pi) inside the checked-out repository. The
model still gets PR-Agent's review prompt, the packed diff and the output schema, but it can now read
the files around the diff, follow callers and tests, and look at git history before it answers.
Everything after the answer stays PR-Agent's: schema validation, inline comments, the persistent
review comment and the fallback-model chain.

## How a review runs

1. The workflow checks the repository out at the pull request head before the action step
   (`actions/checkout` with `fetch-depth: 0`). The action container sees it as `$GITHUB_WORKSPACE`.
2. PR-Agent prepares the review as usual: the numbered diff, repository context files, the review
   prompt and the YAML schema the answer must follow.
3. The handler writes the system prompt plus `pi_harness.instructions` to a file and starts
   `pi --print --mode json` in the workspace, with the user prompt (title, description, diff) on stdin.
   pi gets only the tools in `pi_harness.tools`. No extensions, skills, MCP servers, themes or
   project-local pi files load (`--no-approve`), so a pull request cannot ship pi configuration that
   changes the run.
4. pi reads code, runs `git log` or `git blame` when useful, and ends with the YAML answer. The
   handler takes the text of the last assistant message; PR-Agent validates and publishes it.
5. A run that times out, fails or gives no answer counts as one failed model attempt: the next entry
   of `config.fallback_models` runs, through the same harness.

The handler is `pr_agent/algo/ai_handlers/pi_harness_ai_handler.py`; `config.ai_handler` is read by
`pr_agent/algo/ai_handlers/ai_handler_factory.py`, used by the GitHub Action runner and the CLI.

## Configuration

Host configuration only (the workflow's environment or the host's `.secrets.toml`), except where noted.

| Key | Default | Meaning |
|-----|---------|---------|
| `config.ai_handler` | `"litellm"` | `"pi_harness"` selects the harness for every model call of the run. |
| `pi_harness.command` | `"pi"` | The pi executable (name on PATH or absolute path). |
| `pi_harness.workspace` | `""` | Directory the harness explores; empty means `$GITHUB_WORKSPACE`, then the current directory. |
| `pi_harness.tools` | `["read", "grep", "find", "ls", "bash"]` | pi tools the model may call. Drop `bash` for a read-only run (no git history, no scripts). A repository's `.pr_agent.toml` may set it. |
| `pi_harness.thinking` | `"medium"` | pi thinking level: `off`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Repository settings may set it. |
| `pi_harness.timeout_seconds` | `1500` | Limit of one run. Repository settings may set it; keep the job's `timeout-minutes` above it. |
| `pi_harness.load_context_files` | `true` | Let pi read the repository's `AGENTS.md` and `CLAUDE.md` as instructions, as it does for a developer. |
| `pi_harness.environment_passthrough` | `[]` | Extra environment variable names handed to the harness (a proxy or certificate setting, for example). |
| `pi_harness.extra_args` | `[]` | Extra pi command-line arguments. |
| `pi_harness.instructions` | see `configuration.toml` | Text appended to the system prompt: how to use the checkout, what not to do, answer format only. Repository settings may replace it. |

Comment arguments (`/review --pi_harness.tools=...`) cannot change any `pi_harness` key.

## Models and keys

`config.model` and `config.fallback_models` keep PR-Agent's model names; the handler maps them to pi's
`--provider` and `--model`:

| PR-Agent model | pi provider | pi model | Key the harness receives |
|----------------|-------------|----------|--------------------------|
| `anthropic/claude-opus-5-6` or `claude-opus-5-6` | `anthropic` | `claude-opus-5-6` | `ANTHROPIC_API_KEY` (or `anthropic.key`) |
| `openrouter/deepseek/deepseek-v4.1-flash-1214` | `openrouter` | `deepseek/deepseek-v4.1-flash-1214` | `OPENROUTER_API_KEY` (or `openrouter.key`) |
| `gpt-6.1-sol` or `openai/gpt-6.1-sol` | `openai` | `gpt-6.1-sol` | `OPENAI_API_KEY` (or `openai.key`) |
| `gemini/gemini-3.8-flash` | `google` | `gemini-3.8-flash` | `GEMINI_API_KEY` |

Any other `vendor/model` goes to pi as its own `provider/id` form. PR-Agent still needs the model's
context size for diff packing: set `config.custom_model_max_tokens` for a model it does not know.

Only the key of the model's provider enters the harness environment, read from the environment
variable or the matching PR-Agent setting. `GITHUB_TOKEN`, other keys and PR-Agent's own settings do
not reach pi or the commands it runs.

## Workflow example

```yaml
jobs:
  review:
    runs-on: ubuntu-latest
    timeout-minutes: 40
    permissions:
      contents: read
      issues: write
      pull-requests: write
    steps:
      # A /review comment arrives as an issue_comment event without the head SHA.
      - name: Find the pull request head
        id: head
        env:
          GH_TOKEN: ${{ secrets.GITHUB_TOKEN }}
        run: |
          sha='${{ github.event.pull_request.head.sha }}'
          if [ -z "$sha" ]; then
            sha="$(gh api "repos/${{ github.repository }}/pulls/${{ github.event.issue.number }}" --jq .head.sha)"
          fi
          echo "sha=$sha" >> "$GITHUB_OUTPUT"
      - uses: actions/checkout@v5
        with:
          ref: ${{ steps.head.outputs.sha }}
          fetch-depth: 0
      - uses: Neolithic/pr-agent@<commit sha>
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
          OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
          CONFIG__AI_HANDLER: pi_harness
          CONFIG__MODEL: anthropic/claude-opus-5-6
          CONFIG__FALLBACK_MODELS: '["openrouter/deepseek/deepseek-v4.1-flash-1214"]'
          CONFIG__CUSTOM_MODEL_MAX_TOKENS: "200000"
          PI_HARNESS__THINKING: medium
          GITHUB_ACTION_CONFIG__AUTO_REVIEW: "true"
          GITHUB_ACTION_CONFIG__AUTO_DESCRIBE: "false"
          GITHUB_ACTION_CONFIG__AUTO_IMPROVE: "false"
```

The action builds its image from `Dockerfile.github_action` on every run: PR-Agent's runtime plus
Node.js, ripgrep and pi. pi is a locked npm dependency: `github_action/package.json` pins the
release and `github_action/package-lock.json` its whole tree, and the image installs exactly that
lockfile with `npm ci`. Publishing that image to a registry and pointing `action.yaml` at it (as
upstream does with Docker Hub) saves the build minutes.

## Security

- The model's commands run in the action container with the checkout and the provider key. A pull
  request's code, title or description can try to steer the model (PR-Agent's prompt marks them as
  untrusted data). Runs for pull requests from forks get no secrets from GitHub. Use a dedicated
  provider key with a spend limit, and drop `bash` from `pi_harness.tools` when reading alone is enough.
- The harness environment holds no `GITHUB_TOKEN`: publishing the review stays with PR-Agent.
- `pi_harness.command`, `workspace`, `environment_passthrough` and `extra_args` are host-only;
  repository settings and comment arguments cannot set them.

## Cost and time

One harness review is many model calls: a 30-file diff on a mid-size repository takes 5 to 15
minutes and reads a few hundred thousand input tokens, most of them cache hits. Keep the job's
`timeout-minutes` above `pi_harness.timeout_seconds`, and let `config.fallback_models` name a model
that fits the budget when the primary run fails.
