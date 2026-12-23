# cli-bridge

An OpenAI-compatible chat-completions server that answers with the locally
signed-in `codex`, `copilot` and `claude` CLIs. One process, loopback only
(`127.0.0.1:4020`). Other clients (ARTEX, Cairn) reach it only through LiteLLM
(`cli-codex`, `cli-copilot`, `cli-claude` model names), which gives per-client
virtual keys and budgets.

It is a **text-only** adapter: requests with tools are refused and the CLIs
are started with their tools and MCP switched off by flag (below). What is
enforced, per CLI:

| CLI | tools offered to the model | checked live (2026-12-20, canary file read) |
|---|---|---|
| codex | shell, unified exec, code-mode host, browser, computer use, image tools, multi-agent, goals, plugins/apps and web search disabled by `--disable`/`-c`; code mode fails closed. Only codex's built-in MCP resource listing remains (no resources). Sandbox `read-only`. | answered `NO_TOOLS`, canary not read |
| claude | `--tools ""` (no built-in tools) plus `--disallowedTools '*'`, no MCP servers | answered `NO_TOOLS`, canary not read |
| copilot | no `--allow-*` flag, so `-p` denies every tool call; user MCP servers from `~/.copilot/mcp-config.json` still load | **unverified**: the account was over quota |

The CLIs still run as the signed-in user, so this is defence by flags, not an
OS sandbox. Agentic work with these CLIs (tools, Loci/ARTEX MCP) happens only
when a CLI runs as itself, interactively or as a Cairn worker.

> **cli-copilot is unverified.** No successful copilot answer has been captured
> (the account was over its monthly quota); the success parser follows the
> copilot-sdk event schema and its test input is synthetic. Keep `cli-copilot`
> out of any routed or relied-on config until a real capture and a live
> tool-denial / `@file` canary are committed.

## API

| Route | Auth | Result |
|---|---|---|
| `GET /health` | none | `{"status":"ok","models":{"cli-codex":{"binary":"found","login":"logged_in"}, ..}}` (`binary` is `found`/`missing`, never a path; login probed at most once a minute, one probe at a time; copilot reports `unknown`, it has no login-status command) |
| `GET /v1/models` | bearer | exactly `cli-codex`, `cli-copilot`, `cli-claude` |
| `POST /v1/chat/completions` | bearer | OpenAI chat shape |

Auth: `Authorization: Bearer $CLI_BRIDGE_API_KEY`, else `401 invalid_api_key`.
The bridge refuses to start without `CLI_BRIDGE_API_KEY`.

Errors (`{"error":{"message","type","code"}}`):

| HTTP | code | when |
|---|---|---|
| 400 | `tools_unsupported` | non-empty `tools` or `functions` |
| 400 | `unsupported_content` | a non-text content part (images) |
| 400 | `prompt_too_long` | cli-copilot prompt > 30000 chars (copilot takes it in argv) |
| 404 | `model_not_found` | model not one of the three |
| 429 | `queue_timeout` | per-model cap full for `CLI_BRIDGE_QUEUE_TIMEOUT_S` |
| 400 | `invalid_request` | bad body, or a NUL character in the prompt |
| 503 | `cli_unavailable` | binary missing or cannot be started, not signed in, quota/auth error; `message` is the CLI's own text |
| 504 | `cli_timeout` | the CLI ran past `CLI_BRIDGE_TIMEOUT_S` (process tree killed) |
| 502 | `cli_error` | the CLI failed or its output did not parse (short message; the stderr tail goes to the bridge log only) |
| 500 | `internal_error` | unexpected bridge error (details in the bridge log) |

There is never a fake completion: no parsed answer means an error status.

`stream=true` is emulated: the CLI runs to completion, then one SSE chunk
carries the whole answer (`delta.content`, `finish_reason: "stop"`, `usage`),
followed by `data: [DONE]`.

`usage` is taken from the CLI's own token report (codex `turn.completed`,
copilot `assistant.usage`, claude `usage` with cache tokens counted as prompt
tokens), else 0. LiteLLM prices these models at 0; spend caps live in the CLI
flags below.

Messages are flattened into one prompt: system/developer messages first, as
is, then each other turn as `[role]: content`, separated by blank lines.

## How each CLI is run

Every call gets a fresh empty temp dir under `CLI_BRIDGE_WORKDIR`, deleted
afterwards. A child CLI gets an allowlisted environment (system/profile
variables such as `PATH`, `SystemRoot`, `USERPROFILE`, `APPDATA`, `TEMP`,
proxies and CA settings) plus only its own variables: `CODEX_HOME` for codex,
`COPILOT_GITHUB_TOKEN`/`GH_TOKEN`/`GITHUB_TOKEN`/`COPILOT_HOME` for copilot,
`CLAUDE_CONFIG_DIR` (and `ANTHROPIC_API_KEY` from `CLI_BRIDGE_CLAUDE_API_KEY`)
for claude. The bridge key and every other variable stay out.

```
codex exec --json --ephemeral --skip-git-repo-check --ignore-user-config
      -c project_doc_max_bytes=0
      --disable plugins --disable apps --disable shell_tool --disable unified_exec
      --disable code_mode_host --disable view_image --disable browser_use
      --disable computer_use --disable in_app_browser --disable image_generation
      --disable multi_agent --disable goals -c 'web_search="disabled"'
      -s read-only -C <tmp> -o <tmp>/last.txt -          # prompt on stdin
copilot -p <prompt> --output-format json -s --no-ask-user --stream off
      --no-custom-instructions --disable-builtin-mcps --no-color
      --max-ai-credits $CLI_BRIDGE_COPILOT_MAX_CREDITS -C <tmp>
claude -p [--bare] --output-format json --no-session-persistence
      --setting-sources "" --system-prompt "<neutral text-only prompt>"
      --strict-mcp-config --mcp-config '{"mcpServers":{}}'
      --tools "" --disallowedTools '*' --max-budget-usd $CLI_BRIDGE_CLAUDE_MAX_BUDGET_USD
      # prompt on stdin; env CLAUDE_CODE_DISABLE_AUTO_MEMORY=1
```

Why the flags beyond the base contract (each verified on 2026-12-20 with
codex-cli 0.179.0, Copilot CLI 1.0.129, Claude Code 2.1.353):

* codex `--ignore-user-config` still started the `loci-duet` MCP server, which
  comes from an installed plugin; `--disable plugins --disable apps` stops it.
  The temp dir sits under `$HOME`, a git repo here, so codex loaded
  `~/AGENTS.md`; `project_doc_max_bytes=0` stops that.
* codex: with only `-s read-only`, the model still had its shell tool and
  issued a `type <file>` read; it failed only because codex's default approval
  policy asks a human and `exec` rejects the request. Read-only allows reads, so
  the tools themselves are now disabled (`codex features list` names them).
  `approval_policy="never"` is deliberately not set: it would let any tool a
  future codex adds run without asking. With the flags above, a prompt asking
  codex to read a canary file got `NO_TOOLS` (the code-mode `exec` call fails
  with "code-mode host is disabled").
* claude: `--tools ""` is the documented way to remove built-in tools; the
  `--disallowedTools '*'` deny rule stays as a second fence.
* claude -p in a temp dir under `$HOME` loaded `~/CLAUDE.md`, the auto-memory
  index and the home repo's git status into context, so answers served to
  callers could quote them. `--setting-sources ""` drops CLAUDE.md,
  `CLAUDE_CODE_DISABLE_AUTO_MEMORY=1` drops memory, and a replaced
  `--system-prompt` drops git status (and cuts a PONG from about $0.087 to
  about $0.02). The signed-in account email is still sent in context on the
  Max-login path; `--bare` with a Console key avoids it.
* copilot rejects `--max-ai-credits` below 30 ("Use at least 30 AI credits"),
  so the default is 30, not 1. `--no-custom-instructions` keeps AGENTS.md out,
  `--disable-builtin-mcps` the GitHub MCP. User MCP servers from
  `~/.copilot/mcp-config.json` still load (no flag turns them all off), but
  `-p` without any `--allow-*` flag denies every tool call. `--no-auto-update`
  is deliberately absent: with it copilot ran a bundled 1.0.126 that failed
  with "No supported model available".
* On Windows, npm installs `codex`/`copilot` as `.cmd` shims. The bridge runs
  `node <package>.js` directly instead, because a `.cmd` makes cmd.exe re-parse
  the arguments and copilot's prompt is an argument. Set
  `CLI_BRIDGE_<CODEX|COPILOT|CLAUDE>_BIN` to override a binary.

## Configuration

| Variable | Default |
|---|---|
| `CLI_BRIDGE_API_KEY` | required |
| `CLI_BRIDGE_HOST` / `CLI_BRIDGE_PORT` | `127.0.0.1` / `4020` (non-loopback hosts are refused) |
| `CLI_BRIDGE_MAX_INFLIGHT_CODEX` / `_COPILOT` / `_CLAUDE` | 2 each |
| `CLI_BRIDGE_QUEUE_TIMEOUT_S` | 30 |
| `CLI_BRIDGE_TIMEOUT_S` | 600 |
| `CLI_BRIDGE_WORKDIR` | `%USERPROFILE%\tmp\cli-bridge\runtime` |
| `CLI_BRIDGE_COPILOT_MAX_CREDITS` | 30 (CLI minimum) |
| `CLI_BRIDGE_CLAUDE_MAX_BUDGET_USD` | 0.50 |
| `CLI_BRIDGE_CLAUDE_API_KEY` | unset: Max login via `claude -p`; set: `--bare` + `ANTHROPIC_API_KEY` |
| `CLI_BRIDGE_<X>_BIN` | resolved on PATH |

Secrets live in `%USERPROFILE%\.config\cli-bridge\cli-bridge.env`
(`KEY=VALUE` lines). Never commit or print them.

## Start / stop

```powershell
# once: an environment with the extra
python -m venv C:\path\to\venv
C:\path\to\venv\Scripts\pip install -e ".[cli-bridge]"

# foreground (Ctrl+C stops it)
pwsh -File scripts\cli_bridge_run.ps1 -Python C:\path\to\venv\Scripts\python.exe

# background: PID in %USERPROFILE%\tmp\cli-bridge\cli-bridge.pid, logs in ...\logs
pwsh -File scripts\cli_bridge_run.ps1 -Python C:\path\to\venv\Scripts\python.exe -Background
pwsh -File scripts\cli_bridge_run.ps1 -Stop
# -Stop kills only if the PID's start time matches the one recorded in the PID
# file and its command line (or its venv child's) runs cli_bridge; it prints
# the victims first. A stale or reused PID is left alone and the file removed.

# check
curl http://127.0.0.1:4020/health
```

## Limits and terms risks

* Throughput is CLI-bound: each call spawns a CLI (codex about 4 s, claude about
  2 s, more for long answers). The per-model caps (2) protect the owner's
  interactive quota; LiteLLM's admission control is separate.
* **Claude**: headless `claude -p` on a Max/Pro login draws from the
  subscription's usage limits, the same pool as interactive use. Serving other
  programs from a personal subscription is the owner's call under Anthropic's
  consumer terms; for anything long-running or shared, set
  `CLI_BRIDGE_CLAUDE_API_KEY` (a Console API key, billed per token) so the
  bridge uses `--bare`.
* **Codex**: runs on the ChatGPT login (plan limits). Same consideration: a
  ChatGPT plan is for the account holder's own use; use an API key login for
  automated, shared workloads.
* **Copilot**: each call costs AI credits from the GitHub Copilot plan, capped
  per call by `--max-ai-credits`. At capture time the account was over its
  monthly quota, so every cli-copilot call returned
  `503 cli_unavailable: You have exceeded your monthly quota ...`.
* The answers come from agentic CLIs with their own system prompts; they are
  not raw model completions, and temperature/max_tokens/stop are ignored.
* Prompts with images are refused; tool-calling requests are refused (LiteLLM
  tags these models `no-tools` so routed traffic does not land on them).
