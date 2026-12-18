# Hermes agent-rag Plugin

External Hermes user plugin that exposes a small, update-safe bridge into the local `agent-rag` repository **without patching Hermes core**.

## Why this exists

- keeps `~/.hermes/hermes-agent` clean for upstream updates
- keeps `agent-rag` in its own repo and virtualenv
- lets Hermes call `agent-rag` workflows through a user plugin
- avoids installing `agent-rag` and its dependencies into the Hermes runtime

The plugin shells out to the `agent-rag` CLI from the `agent-rag` repo itself, preferring that repo's own `.venv/bin/python` when available.

## Exposed tools

- `agent_rag_validate_subject`
- `agent_rag_build_subject`
- `agent_rag_elevenlabs_sync`
- `agent_rag_elevenlabs_eval`

## Default repo path

If you do not override anything, the plugin looks for `agent-rag` at:

```text
~/Source/MormonTranshumanistAssociation/agent-rag
```

Optional overrides:

- `AGENT_RAG_REPO` — alternate repo path
- `AGENT_RAG_ALLOWED_REPOS` — optional colon-separated allowlist of permitted repo paths
- `AGENT_RAG_PYTHON` — alternate Python executable/command to run the CLI
- `AGENT_RAG_TIMEOUT_SECONDS` — subprocess timeout (default: `1800`)

## Runtime install

Hermes discovers user plugins from `~/.hermes/plugins/<name>/`.

Install this repo into Hermes with a symlink:

```bash
mkdir -p ~/.hermes/plugins
ln -sfn ~/Source/MormonTranshumanistAssociation/hermes-agent-rag-plugin/agent_rag ~/.hermes/plugins/agent_rag
```

No Hermes source changes are required.

## Requirements

- local `agent-rag` repo available
- `agent-rag` repo dependencies installed in its own `.venv` (recommended)
- any live secrets stored in the repo-local ignored `.env`, not in Hermes or tracked files

## Test

```bash
cd ~/Source/MormonTranshumanistAssociation/hermes-agent-rag-plugin
~/.hermes/hermes-agent/venv/bin/pytest tests -q
```

## Notes

- The plugin runs the `agent-rag` CLI in the `agent-rag` repo working directory.
- Because `agent-rag` now loads repo-local `.env` / `.env.local`, Hermes tool calls can reuse repo-local secrets without copying them into Hermes.
- This design keeps Hermes upgrades smooth while still giving Hermes tool access to `agent-rag` workflows.
