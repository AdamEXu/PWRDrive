# PWRDrive

See `README.md` for what this project is and does. This file is only about *how* to work in it. Do not duplicate project description here.

## Tooling

- **Package manager is `uv`. Never use `pip`, `python -m venv`, or a bare `python`.**
  - Run: `uv run main.py` (or `uv run python -m <module>`)
  - Add a dep: `uv add <pkg>` (dev dep: `uv add --dev <pkg>`)
  - Sync env: `uv sync`
  - One-off tool: `uvx <tool>`
- Python **3.12.x** — pinned to the 3.12 series (`requires-python = ">=3.12,<3.13"` in `pyproject.toml`, `.python-version` = `3.12`). Do not use 3.11 or 3.13+.

## Picking the right models for workflows and subagents

Rankings, higher = better. Cost reflects what I actually pay (higher = cheaper for me / more headroom), not list price. Intelligence is how hard a problem you can hand the model unsupervised. Taste covers UI/UX, code quality, API design, and copy.

| model                    | cost | intelligence | taste |
|--------------------------|------|--------------|-------|
| agy (Gemini 3.5 Flash)   | 9    | 5            | 5     |
| gpt-5.5                  | 7    | 8            | 5     |
| sonnet-5                 | 5    | 5            | 7     |
| opus-4.8                 | 4    | 7            | 8     |
| fable-5                  | 2    | 9            | 9     |

How to apply:
- These are defaults, not limits. Standing permission to override: if a cheaper model's output doesn't meet the bar, rerun or redo with a smarter one without asking. Judge the output, not the price tag. Escalating costs less than shipping mediocre work.
- Cost is a tie-breaker only; when axes conflict for anything that ships, intelligence > taste > cost.
- **fable-5 is the primary brain but token-hungry and rate-limited.** Run it on **`high` effort** — `xhigh` is a token furnace and `max`/`extra` produce worse output than lower efforts. Conserve its budget by pushing token-heavy, low-judgment work to cheaper models and reporting results back (see below).
- Bulk/mechanical work (clear-spec implementation, migrations, refactors with a known shape) **and** token-hungry low-judgment legwork (computer use, codebase analysis/retrieval, log spelunking, large-file grepping): **gpt-5.5** — highly steerable, cheap, effectively free at my limits. This is the default workhorse for offloading anything that would otherwise burn fable/opus context; have it report a short result back to the orchestrator.
- **agy / Gemini: avoid it.** It's the least capable model available here *and* the Antigravity CLI harness is bad — slow, hangs, crashes mid-run. Its only virtue is being cheap (Google subsidizes it), which counts for little when everything else is already cheap enough and far more capable. Never put it on the critical path or route real work to it. The one marginal use is a throwaway third opinion on a plan/review — and even then weight it near-zero, treat any run as possibly-failed, and verify or discard. If it hangs, kill it rather than wait.
- Anything user-facing (UI, copy, API design) needs taste ≥ 7: **opus-4.8** or **fable-5**.
- Reviews of plans/implementations: **opus-4.8** or **fable-5**, with **gpt-5.5** as an extra independent perspective. When you want yet another cheap, throwaway angle, **agy** can supply a third view — but weight it near-zero and never let it be the deciding voice.
- **Never** use Haiku or GPT-OSS 120B.

Mechanics — how each model is reached:
- **Claude models** (sonnet-5, opus-4.8, fable-5): the Agent/Workflow `model` parameter (`sonnet`, `opus`, `fable`).
- **gpt-5.5**: only through the Codex CLI — `codex exec` / `codex review` (my `~/.codex/config.toml` defaults to `gpt-5.5`, low effort, pragmatic). Run with a self-contained prompt.
- **agy** (Antigravity, Google's CLI): non-interactive via `agy -p "<self-contained prompt>" --model "<model>"`. Use **`Gemini 3.5 Flash`** for the agentic legwork role — it beats `Gemini 3.1 Pro` on tool-heavy/agentic/coding benchmarks (Pro only leads on pure deep-reasoning, which is never agy's job here). Flash is verbose, so keep prompts bounded to avoid runaway output tokens. If it needs to touch files unattended, add `--dangerously-skip-permissions` (or `--sandbox` to restrict it).

Using non-Claude models inside workflows/subagents (the `model` parameter only takes Claude models, so use a wrapper):
- Spawn a thin Claude wrapper agent with `model: 'sonnet', effort: 'low'` whose prompt instructs it to write a self-contained `codex exec` or `agy -p` prompt, run it via Bash, and return the result verbatim.

## File deletion

Files/dirs under 500MB: use `/usr/bin/trash`, not `rm`. Large regenerable files (build outputs, caches): `rm` is fine — don't hoard "just in case" backups of huge files. Ask when unsure.
