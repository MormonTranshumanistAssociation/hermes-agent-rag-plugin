"""Subprocess-backed tool handlers for the agent-rag Hermes plugin."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import json
import os
from pathlib import Path
import shlex
import subprocess
from typing import Any

FALLBACK_TIMEOUT_SECONDS = 1800


def _parse_timeout_seconds(raw: str | None, fallback: int = FALLBACK_TIMEOUT_SECONDS) -> int:
    if raw is None:
        return fallback
    cleaned = raw.strip()
    if not cleaned:
        return fallback
    try:
        parsed = int(cleaned)
    except ValueError:
        return fallback
    if parsed <= 0:
        return fallback
    return parsed


DEFAULT_AGENT_RAG_REPO = Path("~/Source/MormonTranshumanistAssociation/agent-rag").expanduser()
DEFAULT_TIMEOUT_SECONDS = _parse_timeout_seconds(os.getenv("AGENT_RAG_TIMEOUT_SECONDS"))
VALID_TARGETS = {"elevenlabs", "bedrock"}


def _json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload)


def _shell_join(parts: Sequence[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def _coerce_output_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace").strip()
    return str(value).strip()


def _is_agent_rag_repo(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "pyproject.toml").exists()
        and (path / "src" / "agent_rag" / "cli.py").exists()
    )


def _configured_repo_candidates() -> list[Path]:
    env_repo = os.getenv("AGENT_RAG_REPO", "").strip()
    if env_repo:
        return [Path(env_repo).expanduser()]
    return [DEFAULT_AGENT_RAG_REPO.expanduser()]


def _allowed_repo_paths() -> set[Path]:
    allowed = {candidate.resolve() for candidate in _configured_repo_candidates()}
    raw_allowlist = os.getenv("AGENT_RAG_ALLOWED_REPOS", "")
    for entry in raw_allowlist.split(os.pathsep):
        cleaned = entry.strip()
        if cleaned:
            allowed.add(Path(cleaned).expanduser().resolve())
    return allowed


def resolve_repo_path(
    explicit: str | Path | None = None,
    *,
    trusted: bool = False,
) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        if isinstance(explicit, Path):
            raw_explicit = str(explicit).strip()
        elif isinstance(explicit, str):
            raw_explicit = explicit.strip()
        else:
            raise ValueError("repo_path must be a string")

        if raw_explicit:
            if "\x00" in raw_explicit or "\r" in raw_explicit or "\n" in raw_explicit:
                raise ValueError("repo_path contains invalid control characters")
            resolved_explicit = Path(raw_explicit).expanduser().resolve()
            if not trusted and resolved_explicit not in _allowed_repo_paths():
                raise ValueError(
                    f"Untrusted repo_path '{raw_explicit}' is not allowed. "
                    "Configure AGENT_RAG_REPO or AGENT_RAG_ALLOWED_REPOS."
                )
            candidates.append(resolved_explicit)

    if not candidates:
        candidates.extend(_configured_repo_candidates())

    checked: list[str] = []
    for candidate in candidates:
        resolved = candidate.resolve()
        checked.append(str(resolved))
        if _is_agent_rag_repo(resolved):
            return resolved

    raise RuntimeError(
        "Could not locate an agent-rag repo. Checked: "
        + ", ".join(checked)
        + ". Set AGENT_RAG_REPO."
    )


def resolve_timeout_seconds() -> int:
    return _parse_timeout_seconds(
        os.getenv("AGENT_RAG_TIMEOUT_SECONDS"),
        fallback=DEFAULT_TIMEOUT_SECONDS,
    )


def resolve_python_command(repo_path: Path) -> list[str]:
    raw_explicit = os.getenv("AGENT_RAG_PYTHON")
    if raw_explicit is not None and raw_explicit.strip():
        try:
            parts = shlex.split(raw_explicit)
        except ValueError as exc:
            raise ValueError(f"Invalid AGENT_RAG_PYTHON value: {exc}") from exc
        if not parts or not parts[0].strip():
            raise ValueError("AGENT_RAG_PYTHON must specify a Python executable")
        return parts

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


def run_agent_rag(
    cli_args: Iterable[str],
    *,
    repo_path: str | Path | None = None,
    trusted_repo_path: bool = False,
) -> dict[str, Any]:
    resolved_repo = resolve_repo_path(repo_path, trusted=trusted_repo_path)
    python_cmd = resolve_python_command(resolved_repo)
    if not python_cmd or not str(python_cmd[0]).strip():
        raise ValueError("Resolved Python command is empty")

    python_executable = str(python_cmd[0])
    command = [
        *[str(part) for part in python_cmd],
        "-m",
        "agent_rag.cli",
        *[str(arg) for arg in cli_args],
    ]
    env = _prepared_env(resolved_repo)
    timeout_seconds = resolve_timeout_seconds()

    try:
        completed = subprocess.run(
            command,
            cwd=str(resolved_repo),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "exit_code": None,
            "error": f"agent-rag command timed out after {timeout_seconds} seconds",
            "command": _shell_join(command),
            "repo_path": str(resolved_repo),
            "python": python_executable,
            "stdout": _coerce_output_text(exc.stdout),
            "stderr": _coerce_output_text(exc.stderr),
        }
    except Exception as exc:
        return {
            "ok": False,
            "exit_code": None,
            "error": f"Failed to run agent-rag: {exc}",
            "command": _shell_join(command),
            "repo_path": str(resolved_repo),
            "python": python_executable,
            "stdout": "",
            "stderr": "",
        }

    stdout = _coerce_output_text(completed.stdout)
    stderr = _coerce_output_text(completed.stderr)
    payload: dict[str, Any] = {
        "ok": completed.returncode == 0,
        "exit_code": completed.returncode,
        "command": _shell_join(command),
        "repo_path": str(resolved_repo),
        "python": python_executable,
        "stdout": stdout,
        "stderr": stderr,
    }
    if completed.returncode != 0:
        payload["error"] = stderr or stdout or f"agent-rag command exited with {completed.returncode}"
    return payload


def _ensure_args_mapping(args: Any) -> Mapping[str, Any]:
    if not isinstance(args, Mapping):
        raise ValueError("Tool arguments must be a JSON object")
    return args


def _caller_repo_path(args: Mapping[str, Any]) -> str | None:
    if "repo_path" not in args or args.get("repo_path") is None:
        return None
    raw = args.get("repo_path")
    if not isinstance(raw, str):
        raise ValueError("repo_path must be a string")
    value = raw.strip()
    return value or None


def _reject_control_chars(value: str, key: str) -> None:
    if "\x00" in value or "\r" in value or "\n" in value:
        raise ValueError(f"{key} contains invalid control characters")


def _require_string(args: Mapping[str, Any], key: str) -> str:
    raw = args.get(key)
    if not isinstance(raw, str):
        raise ValueError(f"{key} is required and must be a string")
    value = raw.strip()
    if not value:
        raise ValueError(f"{key} is required")
    _reject_control_chars(value, key)
    return value


def _optional_option_string(
    args: Mapping[str, Any],
    key: str,
    *,
    forbid_whitespace: bool = False,
) -> str | None:
    if key not in args or args.get(key) is None:
        return None
    raw = args.get(key)
    if not isinstance(raw, str):
        raise ValueError(f"{key} must be a string")
    value = raw.strip()
    if not value:
        return None
    _reject_control_chars(value, key)
    if value.startswith("-"):
        raise ValueError(f"{key} must not start with '-'")
    if forbid_whitespace and any(ch.isspace() for ch in value):
        raise ValueError(f"{key} must not contain whitespace")
    return value


def _resolve_confined_path(resolved_repo: Path, raw_value: str, *, field_name: str) -> Path:
    _reject_control_chars(raw_value, field_name)
    if raw_value.startswith("-"):
        raise ValueError(f"{field_name} must not start with '-'")

    candidate = Path(raw_value).expanduser()
    if not candidate.is_absolute():
        candidate = resolved_repo / candidate
    resolved_path = candidate.resolve()

    if resolved_path == resolved_repo or not resolved_path.is_relative_to(resolved_repo):
        raise ValueError(
            f"{field_name} must resolve strictly inside the agent-rag repo ({resolved_repo})"
        )

    git_dir = resolved_repo / ".git"
    resolved_git_dir = git_dir.resolve()
    if (
        resolved_path == git_dir
        or resolved_path.is_relative_to(git_dir)
        or resolved_path == resolved_git_dir
        or resolved_path.is_relative_to(resolved_git_dir)
    ):
        raise ValueError(f"{field_name} must not point inside .git")

    return resolved_path


def _require_subject_dir(args: Mapping[str, Any], resolved_repo: Path) -> Path:
    raw_subject = _require_string(args, "subject_dir")
    return _resolve_confined_path(resolved_repo, raw_subject, field_name="subject_dir")


def _optional_output_dir(args: Mapping[str, Any], resolved_repo: Path) -> Path | None:
    if "output_dir" not in args or args.get("output_dir") is None:
        return None
    raw = args.get("output_dir")
    if not isinstance(raw, str):
        raise ValueError("output_dir must be a string")
    value = raw.strip()
    if not value:
        return None
    return _resolve_confined_path(resolved_repo, value, field_name="output_dir")


def _optional_bool(args: Mapping[str, Any], key: str, default: bool = False) -> bool:
    if key not in args or args.get(key) is None:
        return default
    value = args.get(key)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError(f"{key} must be a boolean (true/false)")


def _optional_int(
    args: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int | None = None,
) -> int:
    value = args.get(key)
    if value in (None, ""):
        return default
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"{key} must be an integer")
    try:
        parsed = int(value.strip() if isinstance(value, str) else value)
    except ValueError as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if minimum is not None and parsed < minimum:
        raise ValueError(f"{key} must be >= {minimum}")
    return parsed


def _optional_targets(args: Mapping[str, Any]) -> list[str]:
    raw = args.get("targets")
    if raw is None:
        return []
    if isinstance(raw, str):
        values = [raw]
    elif isinstance(raw, (list, tuple, set)):
        values = list(raw)
    else:
        raise ValueError("targets must be a list of target names")

    normalized: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("targets entries must be strings")
        target = value.strip().lower()
        if not target:
            continue
        if target not in VALID_TARGETS:
            raise ValueError(f"targets must be drawn from: {', '.join(sorted(VALID_TARGETS))}")
        normalized.append(target)
    return normalized


def agent_rag_validate_subject(args: dict[str, Any], **kwargs) -> str:
    try:
        mapping = _ensure_args_mapping(args)
        resolved_repo = resolve_repo_path(_caller_repo_path(mapping), trusted=False)
        resolved_subject = _require_subject_dir(mapping, resolved_repo)
        return _json_result(
            run_agent_rag(["validate", "--", str(resolved_subject)], repo_path=resolved_repo)
        )
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to validate agent-rag subject: {exc}"})


def agent_rag_build_subject(args: dict[str, Any], **kwargs) -> str:
    try:
        mapping = _ensure_args_mapping(args)
        resolved_repo = resolve_repo_path(_caller_repo_path(mapping), trusted=False)
        resolved_subject = _require_subject_dir(mapping, resolved_repo)
        resolved_output = _optional_output_dir(mapping, resolved_repo)
        chunk_size = _optional_int(mapping, "chunk_size", 900, minimum=1)
        chunk_overlap = _optional_int(mapping, "chunk_overlap", 120, minimum=0)
        targets = _optional_targets(mapping)

        command = [
            "build",
            f"--chunk-size={chunk_size}",
            f"--chunk-overlap={chunk_overlap}",
        ]
        if resolved_output is not None:
            command.append(f"--output-dir={resolved_output}")
        for target in targets:
            command.append(f"--target={target}")
        command.extend(["--", str(resolved_subject)])

        return _json_result(run_agent_rag(command, repo_path=resolved_repo))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to build agent-rag subject: {exc}"})


def agent_rag_elevenlabs_sync(args: dict[str, Any], **kwargs) -> str:
    try:
        mapping = _ensure_args_mapping(args)
        resolved_repo = resolve_repo_path(_caller_repo_path(mapping), trusted=False)
        resolved_subject = _require_subject_dir(mapping, resolved_repo)
        resolved_output = _optional_output_dir(mapping, resolved_repo)
        rebuild = _optional_bool(mapping, "rebuild", default=False)
        agent_name = _optional_option_string(mapping, "agent_name")
        voice_id = _optional_option_string(mapping, "voice_id", forbid_whitespace=True)
        voice_name = _optional_option_string(mapping, "voice_name")

        command = ["elevenlabs-sync"]
        if resolved_output is not None:
            command.append(f"--output-dir={resolved_output}")
        if rebuild:
            command.append("--rebuild")
        if agent_name is not None:
            command.append(f"--agent-name={agent_name}")
        if voice_id is not None:
            command.append(f"--voice-id={voice_id}")
        if voice_name is not None:
            command.append(f"--voice-name={voice_name}")
        command.extend(["--", str(resolved_subject)])

        return _json_result(run_agent_rag(command, repo_path=resolved_repo))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to sync agent-rag ElevenLabs target: {exc}"})


def agent_rag_elevenlabs_eval(args: dict[str, Any], **kwargs) -> str:
    try:
        mapping = _ensure_args_mapping(args)
        resolved_repo = resolve_repo_path(_caller_repo_path(mapping), trusted=False)
        resolved_subject = _require_subject_dir(mapping, resolved_repo)
        resolved_output = _optional_output_dir(mapping, resolved_repo)
        agent_id = _optional_option_string(mapping, "agent_id", forbid_whitespace=True)

        command = ["elevenlabs-eval"]
        if resolved_output is not None:
            command.append(f"--output-dir={resolved_output}")
        if agent_id is not None:
            command.append(f"--agent-id={agent_id}")
        command.extend(["--", str(resolved_subject)])

        return _json_result(run_agent_rag(command, repo_path=resolved_repo))
    except Exception as exc:
        return _json_result({"ok": False, "error": f"Failed to run agent-rag ElevenLabs evals: {exc}"})
