# AGENTS.md

Basalt-RTX40 is a fork of Basalt that runs on NVIDIA Ada GPUs (compute capability 8.9, `sm_89`) on Linux and
Windows. This project targets NVIDIA Ada Lovelace (`sm_89`) GPUs only. The C++/CUDA engine is in `src/` and
`include/`, each model's own code under `src/models/<model>`, and the Python server with an OpenAI- and
Anthropic-compatible API is in `serve/`.

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Basalt.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don't claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **Every registry row has five synchronized lists.** A new `src/models/registry_table.cpp` entry (including one distinguished from another by an `hf_config` `config_key`/`config_value` when the geometry is identical, specific row before fallback) must also land in the positional `shapes[]` of `tests/program/model_registry_test.cpp` with an `hf_config` where needed, `MODELS` in `tools/check_benchmarks.py`, `docs/models/models.json`, and a column of `docs/models/index.md`; `tools/test_model_registry.py` and `tools/test_model_metadata.py` check these.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Keep changes public-ready.** Do not publish or push changes without maintainer approval.
- **Preserve our better fixes.** When upstream brings a fix similar to one this fork already has, compare the two. If ours is better, keep ours and do not overwrite it with the upstream version.
- **Don't write tools nobody asked for.**

## Where things live

| Path | What it holds |
|---|---|
| `src\`, `include\`, `cmake\`, `tests\`, `tools\`, `data\`, `assets\`, `serve\` | the engine, its tests, each model's code and the server |
| `docs\` | model, configuration and platform pages |
| `notes\` | `ADA_PORT_NOTES.md` (the sm_89 port's decisions); a working checkout also keeps its own status notes here |

`CONTRIBUTING.md` remains the engineering rulebook. Model packs and serve profiles are machine-local and are not
tracked: pass the pack path to `basalt serve`.

## Agent skills

### Issue tracker

GitHub Issues on this repository, driven through the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical defaults, label strings equal to their role names. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.

