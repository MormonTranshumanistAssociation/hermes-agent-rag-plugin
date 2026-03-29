from __future__ import annotations

import json
import subprocess
from pathlib import Path

from agent_rag import register
from agent_rag import tools


def make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "agent-rag"
    (repo / "src" / "agent_rag").mkdir(parents=True)
    (repo / "src" / "agent_rag" / "cli.py").write_text("def main():\n    return 0\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='agent-rag'\n", encoding="utf-8")
    (repo / ".venv" / "bin").mkdir(parents=True)
    (repo / ".venv" / "bin" / "python").write_text("", encoding="utf-8")
    return repo


class DummyContext:
    def __init__(self) -> None:
        self.tools = []

    def register_tool(self, **kwargs) -> None:
        self.tools.append(kwargs)


def test_register_exposes_expected_tools() -> None:
    ctx = DummyContext()
    register(ctx)

    assert [tool["name"] for tool in ctx.tools] == [
        "agent_rag_validate_subject",
        "agent_rag_build_subject",
        "agent_rag_elevenlabs_sync",
        "agent_rag_elevenlabs_eval",
    ]


def test_validate_tool_uses_repo_local_python(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    captured = {}

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured["cmd"] = cmd
        captured["cwd"] = cwd
        captured["env"] = env
        captured["timeout"] = timeout
        return subprocess.CompletedProcess(cmd, 0, stdout="Validation passed\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = json.loads(tools.agent_rag_validate_subject({"subject_dir": "subjects/parley-p-pratt"}))

    assert result["ok"] is True
    assert captured["cmd"] == [
        str(repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "validate",
        "subjects/parley-p-pratt",
    ]
    assert captured["cwd"] == str(repo)
    assert captured["env"]["PYTHONPATH"].startswith(str(repo / "src"))
    assert captured["timeout"] == tools.DEFAULT_TIMEOUT_SECONDS


def test_build_tool_passes_targets_and_chunk_settings(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    captured = {}

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="Built subject pack\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = json.loads(
        tools.agent_rag_build_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "output_dir": "subjects/parley-p-pratt/exports",
                "chunk_size": 700,
                "chunk_overlap": 120,
                "targets": ["elevenlabs"],
            }
        )
    )

    assert result["ok"] is True
    assert captured["cmd"] == [
        str(repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "build",
        "subjects/parley-p-pratt",
        "--chunk-size",
        "700",
        "--chunk-overlap",
        "120",
        "--output-dir",
        "subjects/parley-p-pratt/exports",
        "--target",
        "elevenlabs",
    ]


def test_sync_tool_passes_optional_overrides(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    captured = {}

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="Synced ElevenLabs target\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = json.loads(
        tools.agent_rag_elevenlabs_sync(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "output_dir": "subjects/parley-p-pratt/exports",
                "rebuild": True,
                "agent_name": "Parley's Ghost",
                "voice_id": "voice-123",
                "voice_name": "Sigmon",
            }
        )
    )

    assert result["ok"] is True
    assert captured["cmd"] == [
        str(repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "elevenlabs-sync",
        "subjects/parley-p-pratt",
        "--output-dir",
        "subjects/parley-p-pratt/exports",
        "--rebuild",
        "--agent-name",
        "Parley's Ghost",
        "--voice-id",
        "voice-123",
        "--voice-name",
        "Sigmon",
    ]


def test_eval_tool_passes_agent_id(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    captured = {}

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, stdout="Ran 3 eval scenarios\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    result = json.loads(
        tools.agent_rag_elevenlabs_eval(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "output_dir": "subjects/parley-p-pratt/exports",
                "agent_id": "agent-123",
            }
        )
    )

    assert result["ok"] is True
    assert captured["cmd"] == [
        str(repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "elevenlabs-eval",
        "subjects/parley-p-pratt",
        "--output-dir",
        "subjects/parley-p-pratt/exports",
        "--agent-id",
        "agent-123",
    ]


def test_missing_explicit_repo_returns_helpful_error(tmp_path: Path) -> None:
    missing_repo = tmp_path / "missing"

    result = json.loads(
        tools.agent_rag_validate_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "repo_path": str(missing_repo),
            }
        )
    )

    assert result["ok"] is False
    assert "Could not locate an agent-rag repo" in result["error"]
