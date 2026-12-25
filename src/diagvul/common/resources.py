"""Resolve immutable assets shipped with the installed DiagVul package."""

from importlib.resources import files
from pathlib import Path, PurePosixPath


def resource_path(relative: str) -> Path:
    """Return a packaged asset without depending on the checkout or cwd.

    Normal wheel installations unpack resources to disk. Zip imports are not
    supported by the workflows, which pass these paths to external programs.
    """
    relative_path = PurePosixPath(relative)
    if not relative or relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError(f"Resource path must stay within package resources: {relative!r}")
    root = Path(str(files("diagvul").joinpath("resources"))).resolve()
    path = root.joinpath(*relative_path.parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Resource link escapes package resources: {relative!r}")
    if not path.exists():
        raise FileNotFoundError(f"Packaged resource not found: {relative}")
    return path
