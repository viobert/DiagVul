from pathlib import Path

_ROOT = Path(__file__).resolve().parent


def resource_path(relative: str) -> Path:
    path = (_ROOT / relative).resolve()
    if not path.is_relative_to(_ROOT):
        raise ValueError(f"Resource outside the agent package: {relative}")
    if not path.exists():
        raise FileNotFoundError(path)
    return path
