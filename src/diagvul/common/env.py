from __future__ import annotations

import os
from pathlib import Path
import stat

from dotenv import load_dotenv


ENV_FILE_VARIABLE = "DIAGVUL_ENV_FILE"
DEFAULT_ENV_FILE = Path("env/.env")


def find_project_root(start: Path | None = None) -> Path | None:
    current = (start or Path.cwd()).expanduser().resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file() and (
            candidate / "src" / "diagvul"
        ).is_dir():
            return candidate
    return None


def resolve_env_file(env_file: Path | None = None) -> Path | None:
    explicit = env_file
    if explicit is None:
        configured = str(os.environ.get(ENV_FILE_VARIABLE) or "").strip()
        if configured:
            explicit = Path(configured)

    if explicit is not None:
        path = explicit.expanduser()
        if not path.is_absolute():
            path = Path.cwd() / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Configured environment file not found: {path}")
        return path

    project_root = find_project_root()
    if project_root is None:
        return None
    candidate = project_root / DEFAULT_ENV_FILE
    return candidate if candidate.is_file() else None


def load_project_env(env_file: Path | None = None) -> Path | None:
    path = resolve_env_file(env_file)
    if path is None:
        return None

    mode = stat.S_IMODE(path.stat().st_mode)
    if os.name == "posix" and mode & 0o077:
        raise PermissionError(
            f"Environment file must not be accessible by group or others: "
            f"{path} (mode {mode:04o}; expected 0600)"
        )

    load_dotenv(
        dotenv_path=path,
        override=False,
        interpolate=False,
        encoding="utf-8",
    )
    return path
