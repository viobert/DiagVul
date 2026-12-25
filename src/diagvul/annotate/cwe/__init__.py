"""Offline and runtime CWE retrieval subsystem."""

__all__ = [
    "build_cwe_index",
    "check_cwe_index",
    "build_traversal_artifacts",
    "check_traversal_artifacts",
]


def __getattr__(name: str):
    if name in {"build_cwe_index", "check_cwe_index"}:
        from .catalog import build_cwe_index, check_cwe_index

        return {
            "build_cwe_index": build_cwe_index,
            "check_cwe_index": check_cwe_index,
        }[name]
    if name in {"build_traversal_artifacts", "check_traversal_artifacts"}:
        from .traversal import build_traversal_artifacts, check_traversal_artifacts

        return {
            "build_traversal_artifacts": build_traversal_artifacts,
            "check_traversal_artifacts": check_traversal_artifacts,
        }[name]
    raise AttributeError(name)
