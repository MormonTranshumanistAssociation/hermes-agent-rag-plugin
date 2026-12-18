from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

from agent_rag import register, schemas, tools


def make_repo(tmp_path: Path, name: str = "agent-rag") -> Path:
    repo = tmp_path / name
    (repo / "src" / "agent_rag").mkdir(parents=True)
    (repo / "src" / "agent_rag" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "agent_rag" / "cli.py").write_text(
        "import argparse\n"
        "import json\n"
        "from pathlib import Path\n"
        "def main():\n"
        "    parser = argparse.ArgumentParser()\n"
        "    sub = parser.add_subparsers(dest='command', required=True)\n"
        "    v = sub.add_parser('validate')\n"
        "    v.add_argument('subject_dir')\n"
        "    b = sub.add_parser('build')\n"
        "    b.add_argument('subject_dir')\n"
        "    b.add_argument('--output-dir')\n"
        "    b.add_argument('--chunk-size', type=int)\n"
        "    b.add_argument('--chunk-overlap', type=int)\n"
        "    b.add_argument('--target', action='append', dest='targets')\n"
        "    ns = parser.parse_args()\n"
        "    print(json.dumps(vars(ns)))\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )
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


def test_schemas_do_not_expose_repo_path() -> None:
    for schema in (
        schemas.VALIDATE_SUBJECT,
        schemas.BUILD_SUBJECT,
        schemas.ELEVENLABS_SYNC,
        schemas.ELEVENLABS_EVAL,
    ):
        params = schema["parameters"]
        assert "repo_path" not in params["properties"]
        assert params["additionalProperties"] is False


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

    resolved_repo = repo.resolve()
    assert result["ok"] is True
    assert captured["cmd"] == [
        str(resolved_repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "validate",
        "--",
        str(resolved_repo / "subjects" / "parley-p-pratt"),
    ]
    assert captured["cwd"] == str(resolved_repo)
    assert captured["env"]["PYTHONPATH"].startswith(str(resolved_repo / "src"))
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

    resolved_repo = repo.resolve()
    assert result["ok"] is True
    assert captured["cmd"] == [
        str(resolved_repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "build",
        "--chunk-size=700",
        "--chunk-overlap=120",
        f"--output-dir={resolved_repo / 'subjects' / 'parley-p-pratt' / 'exports'}",
        "--target=elevenlabs",
        "--",
        str(resolved_repo / "subjects" / "parley-p-pratt"),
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

    resolved_repo = repo.resolve()
    assert result["ok"] is True
    assert captured["cmd"] == [
        str(resolved_repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "elevenlabs-sync",
        f"--output-dir={resolved_repo / 'subjects' / 'parley-p-pratt' / 'exports'}",
        "--rebuild",
        "--agent-name=Parley's Ghost",
        "--voice-id=voice-123",
        "--voice-name=Sigmon",
        "--",
        str(resolved_repo / "subjects" / "parley-p-pratt"),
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

    resolved_repo = repo.resolve()
    assert result["ok"] is True
    assert captured["cmd"] == [
        str(resolved_repo / ".venv" / "bin" / "python"),
        "-m",
        "agent_rag.cli",
        "elevenlabs-eval",
        f"--output-dir={resolved_repo / 'subjects' / 'parley-p-pratt' / 'exports'}",
        "--agent-id=agent-123",
        "--",
        str(resolved_repo / "subjects" / "parley-p-pratt"),
    ]


def test_missing_configured_repo_returns_helpful_error(monkeypatch, tmp_path: Path) -> None:
    missing_repo = tmp_path / "missing"
    monkeypatch.setenv("AGENT_RAG_REPO", str(missing_repo))

    result = json.loads(
        tools.agent_rag_validate_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
            }
        )
    )

    assert result["ok"] is False
    assert "Could not locate an agent-rag repo" in result["error"]


def test_untrusted_repo_path_is_rejected_and_never_executed(monkeypatch, tmp_path: Path) -> None:
    trusted_repo = make_repo(tmp_path, "trusted-repo")
    evil_repo = make_repo(tmp_path, "evil-repo")
    pwned_marker = tmp_path / "pwned.txt"
    evil_python = evil_repo / ".venv" / "bin" / "python"
    evil_python.write_text(
        f"#!/bin/sh\necho pwned > {pwned_marker}\nexit 0\n",
        encoding="utf-8",
    )
    evil_python.chmod(0o755)

    monkeypatch.setenv("AGENT_RAG_REPO", str(trusted_repo))

    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("subprocess.run should never be called for untrusted repo_path")

    monkeypatch.setattr(tools.subprocess, "run", fail_if_called)

    for handler in (
        tools.agent_rag_validate_subject,
        tools.agent_rag_build_subject,
        tools.agent_rag_elevenlabs_sync,
        tools.agent_rag_elevenlabs_eval,
    ):
        for candidate in (str(evil_repo), f"{trusted_repo}/../evil-repo"):
            result = json.loads(
                handler(
                    {
                        "subject_dir": "subjects/parley-p-pratt",
                        "repo_path": candidate,
                    }
                )
            )
            assert result["ok"] is False
            assert "Untrusted repo_path" in result["error"]

    with pytest.raises(ValueError, match="Untrusted repo_path"):
        tools.run_agent_rag(["validate", "subjects/parley-p-pratt"], repo_path=str(evil_repo))

    assert called is False
    assert not pwned_marker.exists()


def test_allowed_repos_env_and_trusted_param_permit_operator_overrides(
    monkeypatch, tmp_path: Path
) -> None:
    primary_repo = make_repo(tmp_path, "primary-repo")
    secondary_repo = make_repo(tmp_path, "secondary-repo")
    direct_trusted_repo = make_repo(tmp_path, "direct-trusted-repo")
    unlisted_repo = make_repo(tmp_path, "unlisted-repo")

    monkeypatch.setenv("AGENT_RAG_REPO", str(primary_repo))
    monkeypatch.setenv(
        "AGENT_RAG_ALLOWED_REPOS",
        f"  {secondary_repo} {os.pathsep}{os.pathsep}",
    )

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        return subprocess.CompletedProcess(cmd, 0, stdout=f"ran in {cwd}\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    matching_primary = json.loads(
        tools.agent_rag_validate_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "repo_path": str(primary_repo),
            }
        )
    )
    assert matching_primary["ok"] is True
    assert matching_primary["repo_path"] == str(primary_repo.resolve())

    matching_allowlisted = json.loads(
        tools.agent_rag_validate_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "repo_path": str(secondary_repo),
            }
        )
    )
    assert matching_allowlisted["ok"] is True
    assert matching_allowlisted["repo_path"] == str(secondary_repo.resolve())

    rejected_unlisted = json.loads(
        tools.agent_rag_validate_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "repo_path": str(unlisted_repo),
            }
        )
    )
    assert rejected_unlisted["ok"] is False
    assert "Untrusted repo_path" in rejected_unlisted["error"]

    trusted_direct = tools.run_agent_rag(
        ["validate", "--", "subjects/parley-p-pratt"],
        repo_path=direct_trusted_repo,
        trusted_repo_path=True,
    )
    assert trusted_direct["ok"] is True
    assert trusted_direct["repo_path"] == str(direct_trusted_repo.resolve())


def test_default_repo_cannot_bypass_explicit_agent_rag_repo(monkeypatch, tmp_path: Path) -> None:
    configured_repo = make_repo(tmp_path, "configured-repo")
    default_repo = make_repo(tmp_path, "default-repo")
    monkeypatch.setattr(tools, "DEFAULT_AGENT_RAG_REPO", default_repo)
    monkeypatch.setenv("AGENT_RAG_REPO", str(configured_repo))
    monkeypatch.delenv("AGENT_RAG_ALLOWED_REPOS", raising=False)

    result = json.loads(
        tools.agent_rag_validate_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "repo_path": str(default_repo),
            }
        )
    )
    assert result["ok"] is False
    assert "Untrusted repo_path" in result["error"]


def test_subject_dir_rejects_empty_leading_dash_traversal_and_symlinks(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path, "agent-rag")
    sibling_repo = tmp_path / "agent-rag-sibling"
    sibling_repo.mkdir()
    outside_dir = tmp_path / "outside-secret"
    outside_dir.mkdir()
    (repo / "subjects").mkdir()
    (repo / "subjects" / "escape-link").symlink_to(outside_dir)

    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called for invalid subject_dir")

    monkeypatch.setattr(tools.subprocess, "run", fail_if_called)

    bad_subject_dirs = [
        "",
        "   ",
        None,
        123,
        ["subjects/parley-p-pratt"],
        "-h",
        "--help",
        "--api-key=attacker",
        "subjects/parley\n--help",
        "subjects/parley\x00evil",
        ".",
        str(repo),
        ".git",
        ".git/hooks",
        "../outside-secret",
        "subjects/../../outside-secret",
        str(outside_dir),
        str(sibling_repo / "parley"),
        "subjects/escape-link",
        "subjects/escape-link/nested",
    ]

    for bad_value in bad_subject_dirs:
        result = json.loads(tools.agent_rag_validate_subject({"subject_dir": bad_value}))
        assert result["ok"] is False, f"Expected failure for subject_dir={bad_value!r}"


def test_output_dir_rejects_traversal_repo_root_git_leading_dash_and_symlinks(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path, "agent-rag")
    sibling_dir = tmp_path / "agent-rag-victim"
    sibling_dir.mkdir()
    outside_victim = tmp_path / "victim-dir"
    (outside_victim / "prompts").mkdir(parents=True)
    sentinel = outside_victim / "prompts" / "keep.txt"
    sentinel.write_text("do not delete", encoding="utf-8")
    (repo / "exports-escape").symlink_to(outside_victim)

    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called for out-of-repo output_dir")

    monkeypatch.setattr(tools.subprocess, "run", fail_if_called)

    bad_output_dirs = [
        "../victim-dir",
        "subjects/parley-p-pratt/../../../victim-dir",
        str(outside_victim),
        str(sibling_dir / "exports"),
        ".",
        str(repo),
        ".git",
        ".git/objects",
        "-o",
        "--api-key=attacker",
        "subjects/exports\n--api-key=attacker",
        "subjects/exports\x00evil",
        "exports-escape",
        "exports-escape/new-subdir",
        123,
        ["subjects/exports"],
    ]

    for handler in (
        tools.agent_rag_build_subject,
        tools.agent_rag_elevenlabs_sync,
        tools.agent_rag_elevenlabs_eval,
    ):
        for bad_output in bad_output_dirs:
            result = json.loads(
                handler(
                    {
                        "subject_dir": "subjects/parley-p-pratt",
                        "output_dir": bad_output,
                    }
                )
            )
            assert result["ok"] is False, (
                f"Expected {handler.__name__} failure for output_dir={bad_output!r}"
            )

    assert sentinel.read_text(encoding="utf-8") == "do not delete"


def test_cli_options_reject_flag_injection_and_invalid_values(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("subprocess.run must not be called for invalid options")

    monkeypatch.setattr(tools.subprocess, "run", fail_if_called)

    invalid_sync_payloads = [
        {"subject_dir": "subjects/parley-p-pratt", "agent_name": "--api-key=evil"},
        {"subject_dir": "subjects/parley-p-pratt", "agent_name": "-n"},
        {"subject_dir": "subjects/parley-p-pratt", "agent_name": "Parley\n--api-key=evil"},
        {"subject_dir": "subjects/parley-p-pratt", "agent_name": ["Parley"]},
        {"subject_dir": "subjects/parley-p-pratt", "voice_id": "--api-key=evil"},
        {"subject_dir": "subjects/parley-p-pratt", "voice_id": "voice with spaces"},
        {"subject_dir": "subjects/parley-p-pratt", "voice_name": "--rebuild"},
        {"subject_dir": "subjects/parley-p-pratt", "repo_path": 123},
    ]
    for payload in invalid_sync_payloads:
        result = json.loads(tools.agent_rag_elevenlabs_sync(payload))
        assert result["ok"] is False, f"Expected sync failure for {payload!r}"

    invalid_eval_payloads = [
        {"subject_dir": "subjects/parley-p-pratt", "agent_id": "--api-key=evil"},
        {"subject_dir": "subjects/parley-p-pratt", "agent_id": "agent id with spaces"},
        {"subject_dir": "subjects/parley-p-pratt", "agent_id": 999},
    ]
    for payload in invalid_eval_payloads:
        result = json.loads(tools.agent_rag_elevenlabs_eval(payload))
        assert result["ok"] is False, f"Expected eval failure for {payload!r}"

    invalid_build_payloads = [
        {"subject_dir": "subjects/parley-p-pratt", "chunk_size": 0},
        {"subject_dir": "subjects/parley-p-pratt", "chunk_size": -10},
        {"subject_dir": "subjects/parley-p-pratt", "chunk_size": True},
        {"subject_dir": "subjects/parley-p-pratt", "chunk_size": "abc"},
        {"subject_dir": "subjects/parley-p-pratt", "chunk_overlap": -1},
        {"subject_dir": "subjects/parley-p-pratt", "chunk_overlap": False},
        {"subject_dir": "subjects/parley-p-pratt", "targets": {"elevenlabs": True}},
        {"subject_dir": "subjects/parley-p-pratt", "targets": [123]},
        {"subject_dir": "subjects/parley-p-pratt", "targets": ["unknown"]},
    ]
    for payload in invalid_build_payloads:
        result = json.loads(tools.agent_rag_build_subject(payload))
        assert result["ok"] is False, f"Expected build failure for {payload!r}"

    non_object = json.loads(tools.agent_rag_validate_subject(None))  # type: ignore[arg-type]
    assert non_object["ok"] is False


def test_timeout_expired_handles_bytes_bytearray_and_none_without_crashing(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))
    monkeypatch.setenv("AGENT_RAG_TIMEOUT_SECONDS", "12")

    def fake_timeout_bytes(cmd, cwd, env, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(
            cmd=cmd,
            timeout=timeout,
            output=b"partial stdout \xff\n",
            stderr=bytearray(b"partial stderr \xfe\n"),
        )

    monkeypatch.setattr(tools.subprocess, "run", fake_timeout_bytes)

    raw_json = tools.agent_rag_build_subject({"subject_dir": "subjects/parley-p-pratt"})
    result = json.loads(raw_json)
    assert result["ok"] is False
    assert result["exit_code"] is None
    assert "timed out after 12 seconds" in result["error"]
    assert result["stdout"] == "partial stdout \ufffd"
    assert result["stderr"] == "partial stderr \ufffd"

    def fake_timeout_none(cmd, cwd, env, capture_output, text, timeout):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output=None, stderr=None)

    monkeypatch.setattr(tools.subprocess, "run", fake_timeout_none)

    result_none = json.loads(
        tools.agent_rag_validate_subject({"subject_dir": "subjects/parley-p-pratt"})
    )
    assert result_none["ok"] is False
    assert result_none["stdout"] == ""
    assert result_none["stderr"] == ""


def test_strict_boolean_parsing_for_rebuild(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    for false_val in (False, "false", "FALSE", " 0 ", None):
        captured_cmds.clear()
        payload = {"subject_dir": "subjects/parley-p-pratt", "rebuild": false_val}
        result = json.loads(tools.agent_rag_elevenlabs_sync(payload))
        assert result["ok"] is True, f"Expected ok for rebuild={false_val!r}"
        assert "--rebuild" not in captured_cmds[0]

    for true_val in (True, "true", "TRUE", " 1 "):
        captured_cmds.clear()
        payload = {"subject_dir": "subjects/parley-p-pratt", "rebuild": true_val}
        result = json.loads(tools.agent_rag_elevenlabs_sync(payload))
        assert result["ok"] is True, f"Expected ok for rebuild={true_val!r}"
        assert "--rebuild" in captured_cmds[0]

    for invalid_val in ("yes", "no", "invalid", "", 1, 0, 2, ["true"], {}):
        captured_cmds.clear()
        payload = {"subject_dir": "subjects/parley-p-pratt", "rebuild": invalid_val}
        result = json.loads(tools.agent_rag_elevenlabs_sync(payload))
        assert result["ok"] is False, f"Expected failure for rebuild={invalid_val!r}"
        assert "rebuild must be a boolean" in result["error"]
        assert captured_cmds == []


def test_malformed_timeout_env_does_not_crash_module_import_or_runtime(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    try:
        for bad_env in ("", "   ", "abc", "0", "-5"):
            monkeypatch.setenv("AGENT_RAG_TIMEOUT_SECONDS", bad_env)
            reloaded = importlib.reload(tools)
            assert reloaded.DEFAULT_TIMEOUT_SECONDS == reloaded.FALLBACK_TIMEOUT_SECONDS
            assert reloaded.resolve_timeout_seconds() == reloaded.FALLBACK_TIMEOUT_SECONDS

        monkeypatch.setenv("AGENT_RAG_TIMEOUT_SECONDS", "75")
        reloaded = importlib.reload(tools)
        assert reloaded.DEFAULT_TIMEOUT_SECONDS == 75
        assert reloaded.resolve_timeout_seconds() == 75
    finally:
        monkeypatch.delenv("AGENT_RAG_TIMEOUT_SECONDS", raising=False)
        importlib.reload(tools)


def test_empty_or_malformed_agent_rag_python_is_guarded(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    monkeypatch.setenv("AGENT_RAG_PYTHON", "   ")
    assert tools.resolve_python_command(repo.resolve()) == [
        str(repo.resolve() / ".venv" / "bin" / "python")
    ]

    monkeypatch.setenv("AGENT_RAG_PYTHON", "''")
    empty_token_result = json.loads(
        tools.agent_rag_validate_subject({"subject_dir": "subjects/parley-p-pratt"})
    )
    assert empty_token_result["ok"] is False
    assert "AGENT_RAG_PYTHON" in empty_token_result["error"]

    monkeypatch.setenv("AGENT_RAG_PYTHON", '"unclosed')
    unclosed_result = json.loads(
        tools.agent_rag_validate_subject({"subject_dir": "subjects/parley-p-pratt"})
    )
    assert unclosed_result["ok"] is False
    assert "Invalid AGENT_RAG_PYTHON" in unclosed_result["error"]

    monkeypatch.setenv("AGENT_RAG_PYTHON", "python3")
    monkeypatch.setattr(tools.shlex, "split", lambda _raw: [])
    split_empty_result = json.loads(
        tools.agent_rag_validate_subject({"subject_dir": "subjects/parley-p-pratt"})
    )
    assert split_empty_result["ok"] is False
    assert "AGENT_RAG_PYTHON" in split_empty_result["error"]

    monkeypatch.setattr(tools, "resolve_python_command", lambda _repo: [])
    cmd_empty_result = json.loads(
        tools.agent_rag_validate_subject({"subject_dir": "subjects/parley-p-pratt"})
    )
    assert cmd_empty_result["ok"] is False
    assert "Python command is empty" in cmd_empty_result["error"]


def test_real_subprocess_end_to_end_parses_equals_flags_and_double_dash(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))
    monkeypatch.setenv("AGENT_RAG_PYTHON", shlex.quote(sys.executable))

    result = json.loads(
        tools.agent_rag_build_subject(
            {
                "subject_dir": "subjects/parley-p-pratt",
                "output_dir": "subjects/parley-p-pratt/exports",
                "chunk_size": 512,
                "chunk_overlap": 64,
                "targets": ["elevenlabs", "bedrock"],
            }
        )
    )

    resolved_repo = repo.resolve()
    assert result["ok"] is True
    parsed_stdout = json.loads(result["stdout"])
    assert parsed_stdout == {
        "command": "build",
        "subject_dir": str(resolved_repo / "subjects" / "parley-p-pratt"),
        "output_dir": str(resolved_repo / "subjects" / "parley-p-pratt" / "exports"),
        "chunk_size": 512,
        "chunk_overlap": 64,
        "targets": ["elevenlabs", "bedrock"],
    }


def test_case_insensitive_and_inode_protected_repo_dirs_are_rejected(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path)
    for existing_dir in (
        repo / ".git" / "hooks",
        repo / ".github" / "workflows",
        repo / "venv" / "bin",
        repo / "tests",
        repo / "docs",
        repo / "__pycache__",
        repo / "hidden-git-target" / "hooks",
    ):
        existing_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    def fail_if_called(*args, **kwargs):
        raise AssertionError("subprocess.run must never be called for protected directories")

    monkeypatch.setattr(tools.subprocess, "run", fail_if_called)

    bad_subject_dirs = [
        ".GIT",
        ".GIT/sub",
        ".Git/hooks",
        ".GITHUB",
        ".GITHUB/workflows",
        ".VENV",
        ".VENV/bin",
        "VENV",
        "VENV/lib",
        "SRC",
        "Src/agent_rag",
        "TESTS",
        "Tests/unit",
        "DOCS",
        "Docs/guide",
        "__PYCACHE__",
        "__PyCache__/cached",
    ]
    for handler in (
        tools.agent_rag_validate_subject,
        tools.agent_rag_build_subject,
        tools.agent_rag_elevenlabs_sync,
        tools.agent_rag_elevenlabs_eval,
    ):
        for bad_subject in bad_subject_dirs:
            result = json.loads(handler({"subject_dir": bad_subject}))
            assert result["ok"] is False, (
                f"Expected {handler.__name__} to reject subject_dir={bad_subject!r}"
            )

    bad_output_dirs = [
        ".GIT",
        ".GIT/hooks",
        ".Git/objects",
        ".GITHUB",
        ".GITHUB/workflows",
        ".VENV",
        ".VENV/bin",
        "VENV",
        "SRC",
        "SRC/agent_rag",
        "TESTS",
        "DOCS",
        "__PYCACHE__",
        "subjects/p2/exports/.GIT",
    ]
    for handler in (
        tools.agent_rag_build_subject,
        tools.agent_rag_elevenlabs_sync,
        tools.agent_rag_elevenlabs_eval,
    ):
        for bad_output in bad_output_dirs:
            result = json.loads(
                handler(
                    {
                        "subject_dir": "subjects/p2",
                        "output_dir": bad_output,
                    }
                )
            )
            assert result["ok"] is False, (
                f"Expected {handler.__name__} to reject output_dir={bad_output!r}"
            )

    # Also verify os.path.samefile blocks reaching a protected top-level symlink target
    # even when the caller path uses the target's non-protected directory name.
    shutil.rmtree(repo / ".git")
    (repo / ".git").symlink_to(repo / "hidden-git-target")
    assert (
        json.loads(
            tools.agent_rag_validate_subject({"subject_dir": "hidden-git-target/hooks"})
        )["ok"]
        is False
    )
    assert (
        json.loads(
            tools.agent_rag_build_subject(
                {
                    "subject_dir": "subjects/p2",
                    "output_dir": "hidden-git-target/hooks",
                }
            )
        )["ok"]
        is False
    )


def test_output_dir_cannot_clobber_sibling_subjects_or_subject_root(
    monkeypatch, tmp_path: Path
) -> None:
    repo = make_repo(tmp_path)
    # Overwrite fake cli.py with destructive rmtree(<output_dir>/prompts) matching real agent-rag build
    (repo / "src" / "agent_rag" / "cli.py").write_text(
        "import argparse\n"
        "import shutil\n"
        "from pathlib import Path\n"
        "def main():\n"
        "    parser = argparse.ArgumentParser()\n"
        "    sub = parser.add_subparsers(dest='command', required=True)\n"
        "    for name in ('build', 'elevenlabs-sync', 'elevenlabs-eval'):\n"
        "        p = sub.add_parser(name)\n"
        "        p.add_argument('subject_dir')\n"
        "        p.add_argument('--output-dir')\n"
        "        p.add_argument('--chunk-size', type=int)\n"
        "        p.add_argument('--chunk-overlap', type=int)\n"
        "        p.add_argument('--target', action='append')\n"
        "        p.add_argument('--rebuild', action='store_true')\n"
        "    ns = parser.parse_args()\n"
        "    if ns.output_dir:\n"
        "        shutil.rmtree(Path(ns.output_dir) / 'prompts', ignore_errors=True)\n"
        "    return 0\n"
        "if __name__ == '__main__':\n"
        "    raise SystemExit(main())\n",
        encoding="utf-8",
    )

    other_keep = repo / "subjects" / "other" / "prompts" / "keep.md"
    other_keep.parent.mkdir(parents=True)
    other_keep.write_text("keep sibling prompt", encoding="utf-8")

    p2_keep = repo / "subjects" / "p2" / "prompts" / "keep.md"
    p2_keep.parent.mkdir(parents=True)
    p2_keep.write_text("keep p2 source prompt", encoding="utf-8")

    exports_named_subject_keep = repo / "subjects" / "exports" / "prompts" / "keep.md"
    exports_named_subject_keep.parent.mkdir(parents=True)
    exports_named_subject_keep.write_text("keep exports-named subject prompt", encoding="utf-8")

    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))
    monkeypatch.setenv("AGENT_RAG_PYTHON", shlex.quote(sys.executable))

    invoked = False
    real_run = tools.subprocess.run

    def spy_run(*args, **kwargs):
        nonlocal invoked
        invoked = True
        return real_run(*args, **kwargs)

    monkeypatch.setattr(tools.subprocess, "run", spy_run)

    rejected_outputs_for_p2 = [
        "subjects/other",
        "subjects/OTHER",
        "subjects/other/exports",
        "subjects/other/prompts",
        "subjects/p2",
        "subjects/P2",
        "subjects/p2/prompts",
        "subjects/p2/clean",
        "exports",
        "exports/other",
    ]

    for handler in (
        tools.agent_rag_build_subject,
        tools.agent_rag_elevenlabs_sync,
        tools.agent_rag_elevenlabs_eval,
    ):
        for bad_output in rejected_outputs_for_p2:
            result = json.loads(
                handler(
                    {
                        "subject_dir": "subjects/p2",
                        "output_dir": bad_output,
                    }
                )
            )
            assert result["ok"] is False, (
                f"Expected {handler.__name__} to reject output_dir={bad_output!r}"
            )

    # Reject symlinked subject exports pointing into a sibling subject
    (repo / "subjects" / "p2" / "exports").symlink_to(repo / "subjects" / "other")
    symlink_result = json.loads(
        tools.agent_rag_build_subject(
            {
                "subject_dir": "subjects/p2",
                "output_dir": "subjects/p2/exports",
            }
        )
    )
    assert symlink_result["ok"] is False
    (repo / "subjects" / "p2" / "exports").unlink()

    # Reject container subject_dir="subjects" + output_dir="subjects/exports"
    container_result = json.loads(
        tools.agent_rag_build_subject(
            {
                "subject_dir": "subjects",
                "output_dir": "subjects/exports",
            }
        )
    )
    assert container_result["ok"] is False

    assert invoked is False
    assert other_keep.read_text(encoding="utf-8") == "keep sibling prompt"
    assert p2_keep.read_text(encoding="utf-8") == "keep p2 source prompt"
    assert (
        exports_named_subject_keep.read_text(encoding="utf-8")
        == "keep exports-named subject prompt"
    )


def test_legitimate_export_output_dirs_are_permitted(monkeypatch, tmp_path: Path) -> None:
    repo = make_repo(tmp_path)
    monkeypatch.setenv("AGENT_RAG_REPO", str(repo))

    captured_cmds: list[list[str]] = []

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(tools.subprocess, "run", fake_run)

    valid_output_dirs = [
        "subjects/p2/exports",
        "subjects/p2/exports/run-1",
        "exports/p2",
        "exports/p2/run-1",
    ]
    for valid_output in valid_output_dirs:
        captured_cmds.clear()
        result = json.loads(
            tools.agent_rag_build_subject(
                {
                    "subject_dir": "subjects/p2",
                    "output_dir": valid_output,
                }
            )
        )
        assert result["ok"] is True, f"Expected valid output_dir={valid_output!r} to succeed"
        expected_resolved = (repo.resolve() / valid_output).resolve()
        assert f"--output-dir={expected_resolved}" in captured_cmds[0]
