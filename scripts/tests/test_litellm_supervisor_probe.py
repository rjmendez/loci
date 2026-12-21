"""The LiteLLM supervisor's health probe must target an address it can connect to.

Probing a wildcard bind address fails on Windows, so the supervisor killed a healthy
proxy every few minutes (2026-12-21).
"""
import importlib.util
import sys
import urllib.error
from pathlib import Path

import pytest

SUPERVISOR = Path(__file__).resolve().parents[2] / "defense" / "litellm" / "litellm_service.py"


@pytest.fixture
def svc():
    spec = importlib.util.spec_from_file_location("litellm_service_under_test", SUPERVISOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Response:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Urlopen:
    """Records every request and answers with a fixed status, or raises `error`."""

    def __init__(self, status=200, error=None):
        self.status = status
        self.error = error
        self.calls = []

    def __call__(self, url, timeout=None):
        self.calls.append((url, timeout))
        if self.error is not None:
            raise self.error
        return _Response(self.status)


def _fake(svc, monkeypatch, host, **kwargs):
    fake = _Urlopen(**kwargs)
    monkeypatch.setattr(svc, "HOST", host)
    monkeypatch.setattr(svc, "PORT", 4321)
    monkeypatch.setattr(svc.urllib.request, "urlopen", fake)
    return fake


@pytest.mark.parametrize(
    "bind_host, probed",
    [
        ("0.0.0.0", "127.0.0.1"),
        ("", "127.0.0.1"),
        ("::", "[::1]"),
        ("127.0.0.1", "127.0.0.1"),
        ("192.0.2.10", "192.0.2.10"),
        ("proxy.example.test", "proxy.example.test"),
        ("::1", "[::1]"),
        ("2001:db8::5", "[2001:db8::5]"),
    ],
)
def test_healthy_probes_loopback_for_wildcards_and_the_bind_host_otherwise(svc, monkeypatch, bind_host, probed):
    fake = _fake(svc, monkeypatch, bind_host)

    assert svc.healthy() is True
    assert fake.calls == [(f"http://{probed}:4321/health/liveliness", svc.PROBE_TIMEOUT_S)]


@pytest.mark.parametrize(
    "kwargs",
    [{"status": 503}, {"error": urllib.error.URLError("connection refused")}],
    ids=["non-200", "unreachable"],
)
def test_healthy_is_false_when_the_probe_fails(svc, monkeypatch, kwargs):
    fake = _fake(svc, monkeypatch, "0.0.0.0", **kwargs)

    assert svc.healthy() is False
    assert fake.calls == [("http://127.0.0.1:4321/health/liveliness", svc.PROBE_TIMEOUT_S)]


def test_startup_logs_one_line_naming_the_probe_url(svc, monkeypatch, tmp_path):
    log_path = tmp_path / "logs" / "litellm.log"
    monkeypatch.setattr(svc, "LOG", str(log_path))
    monkeypatch.setattr(svc, "HOST", "0.0.0.0")
    monkeypatch.setattr(svc, "PORT", 4321)
    # main() rebinds these to the log file; monkeypatch puts the originals back.
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    slept = []
    monkeypatch.setattr(svc.time, "sleep", slept.append)
    seen_by_run = []

    def run_once():
        seen_by_run.append(_messages(log_path))
        if len(seen_by_run) == 2:  # one restart happens first; SystemExit then ends main()'s loop
            raise SystemExit(0)

    monkeypatch.setattr(svc, "run_once", run_once)

    with pytest.raises(SystemExit, match="^0$"):
        svc.main()
    sys.stdout.close()

    self_check = (
        "startup self-check: health probe URL http://127.0.0.1:4321/health/liveliness "
        "(bind host '0.0.0.0', port 4321)"
    )
    assert seen_by_run == [[self_check], [self_check, "restarting in 10s"]]
    assert _messages(log_path) == [self_check, "restarting in 10s"]
    assert slept == [10]


def _messages(log_path):
    return [line.split(" [supervisor] ", 1)[1] for line in log_path.read_text(encoding="utf-8").splitlines()]
