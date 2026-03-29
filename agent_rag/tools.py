"""Subprocess-backed tool handlers for the agent-rag Hermes plugin."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_AGENT_RAG_REPO = Path("~/Source/MormonTranshumanistAssociation/agent-rag").expanduser()
DEFAULT_TIMEOUT_SECONDS = int(os.getenv("AGENT_RAG_TIMEOUT_SECONDS", "1800"))
VALID_TARGETS = {"elevenlabs", "bedrock"}


def _json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload)


def _shell_join(parts: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def _is_agent_rag_repo(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "pyproject.toml").exists()
        and (path / "src" / "agent_rag" / "cli.py").exists()
    )


def resolve_repo_path(explicit: str | None = None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    else:
        env_repo = os.getenv("AGENT_RAG_REPO", "").strip()
        if env_repo:
            candidates.append(Path(env_repo).expanduser())
        candidates.append(DEFAULT_AGENT_RAG_REPO)

    checked: list[str] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        checked.append(str(resolved))
        if _is_agent_rag_repo(resolved):
            return resolved

    raise RuntimeError(
        "Could not locate an agent-rag repo. Checked: "
        + ", ".join(checked)
        + ". Set repo_path or AGENT_RAG_REPO."
    )


def resolve_python_command(repo_path: Path) -> list[str]:
    explicit = os.getenv("AGENT_RAG_PYTHON", "").strip()
    if explicit:
        return shlex.split(explicit)

    repo_python = repo_path / ".venv" / "bin" / "python"
    if repo_python.exists():
        return [str(repo_python)]

    return ["python3"]


def _prepared_env(repo_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    src_path = str(repo_path / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    return env


def run_agent_rag(cli_args: Iterable[str], *, repo_path: str | None = None) -> dict[str, Any]:
    resolved_repo = resolve_repo_path(repo_path)
    python_cmd = resolve_python_command(resolved_repo)
    command = [*python_cmd, "-m", "agent_rag.cli", *[str(arg) for arg in cli_args]]
    env = _prepared_env(resolved_repo)

    try:
        completed = subprocess.run(
            command,
            cwd=str(resolved_repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=DEFAULT_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "exit_code": None,
            "error": f"agent-rag command timed out after {DEFAULT_TIMEOUT_SECONDS} seconds",
            "command": _shell_join(command),
            "repo_path": str(resolved_repo),
            "python": python_cmd[0],
            "stdout": (exc.stdout or "").strip(),
            "stderr": (exc.stderr or "").strip(),
        }
    except Exception as exc:
        return {
            "ok": False,
            "exit_code": None,
            "error": f"Failed to run agent-rag: {exc}",
            "command": _shell_join(command),
            "repo_path": str(resolved_repo),
            "python": python_cmd[0],
            "stdout": "",
            "stderr": "",
        }

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    payload = {
        "ok": completed.returncode == 0,
        "exit_code": completed.returncode,
        "command": _shell_join(command),
        "repo_path": str(resolved_repo),
        "python": python_cmd[0],
        "stdout": stdout,
        "stderr": stderr,
    }
    if completed.returncode != 0:
        payload["error"] = stderr or stdout or f"agent-rag command exited with {completed.returncode}"
    return payload


def _require_string(args: dict[str, Any], key: str) -> str:
    value = str(args.get(key, "")).strip()
    if not value:
        raise ValueError(f"{key} is required")
    return value


def _optional_string(args: dict[str, Any], key: str) -> str | None:
    if key not in args or args.get(key) is None:
        return None
    value = str(args.get(key, "")).strip()
    return value or None


def _optional_int(args: dict[str, Any], key: str, default: int) -> int:
    value = args.get(key)
    if value in (None, ""):
        return default
    return int(value)


def _optional_targets(args: dict[str, Any]) -> list[str]:
    raw = args.get("targets")
    if raw is None:
        return []
    if isinstance(raw, str):
        values = [raw]
    else:
        values = list(raw)

    normalized: list[str] = []
    for value in values:
        target = str(value).strip().lower()
        if not target:
            continue
        if target not in VALID_TARGETS:
            raise ValueError(f"targets must be drawn from: {', '.join(sorted(VALID_TARGETS))}")
        normalized.append(target)
    return normalized


def agent_rag_validate_subject(args: dict[str, Any], **kwargs) -> str:
    try:
        subject_dir = _require_string(args, "subject_dir")
        return _json_result(run_agent_rag(["validate", subject_dir], repo_path=_optional_string(args, "repo_path")))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to validate agent-rag subject: {exc}"})


def agent_rag_build_subject(args: dict[str, Any], **kwargs) -> str:
    try:
        subject_dir = _require_string(args, "subject_dir")
        command = [
            "build",
            subject_dir,
            "--chunk-size",
            str(_optional_int(args, "chunk_size", 900)),
            "--chunk-overlap",
            str(_optional_int(args, "chunk_overlap", 120)),
        ]
        output_dir = _optional_string(args, "output_dir")
        if output_dir:
            command.extend(["--output-dir", output_dir])
        for target in _optional_targets(args):
            command.extend(["--target", target])
        return _json_result(run_agent_rag(command, repo_path=_optional_string(args, "repo_path")))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to build agent-rag subject: {exc}"})


def agent_rag_elevenlabs_sync(args: dict[str, Any], **kwargs) -> str:
    try:
        subject_dir = _require_string(args, "subject_dir")
        command = ["elevenlabs-sync", subject_dir]
        output_dir = _optional_string(args, "output_dir")
        if output_dir:
            command.extend(["--output-dir", output_dir])
        if bool(args.get("rebuild", False)):
            command.append("--rebuild")
        agent_name = _optional_string(args, "agent_name")
        if agent_name:
            command.extend(["--agent-name", agent_name])
        voice_id = _optional_string(args, "voice_id")
        if voice_id:
            command.extend(["--voice-id", voice_id])
        voice_name = _optional_string(args, "voice_name")
        if voice_name:
            command.extend(["--voice-name", voice_name])
        return _json_result(run_agent_rag(command, repo_path=_optional_string(args, "repo_path")))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to sync agent-rag ElevenLabs target: {exc}"})


def agent_rag_elevenlabs_eval(args: dict[str, Any], **kwargs) -> str:
    try:
        subject_dir = _require_string(args, "subject_dir")
        command = ["elevenlabs-eval", subject_dir]
        output_dir = _optional_string(args, "output_dir")
        if output_dir:
            command.extend(["--output-dir", output_dir])
        agent_id = _optional_string(args, "agent_id")
        if agent_id:
            command.extend(["--agent-id", agent_id])
        return _json_result(run_agent_rag(command, repo_path=_optional_string(args, "repo_path")))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to run agent-rag ElevenLabs evals: {exc}"})
