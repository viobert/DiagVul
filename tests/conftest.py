"""Keep offline checks independent of the desktop's outbound proxy settings."""
import pytest


@pytest.fixture(autouse=True)
def isolate_offline_proxy_environment(monkeypatch, request):
    if request.node.get_closest_marker("integration") or request.node.get_closest_marker("gpu"):
        return
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
