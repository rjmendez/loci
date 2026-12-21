"""The LiteLLM supervisor's health probe must target an address it can connect to.

Probing a wildcard bind address fails on Windows, so the supervisor killed a healthy
proxy every few minutes (2026-12-21).
"""
import importlib.util
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SUPERVISOR = Path(__file__).resolve().parents[2] / "defense" / "litellm" / "litellm_service.py"


def _load(monkeypatch):
    # The module parses these at import; a stray value in the caller's shell must not decide the result.
    for name in ("LITELLM_BIND_HOST", "LITELLM_BIND_PORT"):
        monkeypatch.delenv(name, raising=False)
    spec = importlib.util.spec_from_file_location("litellm_service_under_test", SUPERVISOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def svc(monkeypatch):
    return _load(monkeypatch)


class _Server:
    """A real loopback HTTP server that records each request target and answers with `status`."""

    def __init__(self, status):
        requests = self.requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append(self.path)
                self.send_response(status)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def serve():
    servers = []

    def start(status):
        servers.append(_Server(status))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def _status(opener, url):
    try:
        with opener.open(url, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as exc:
        return exc.code


@pytest.mark.parametrize(
    "service_status, proxy_status, expected",
    [(200, 403, True), (503, 200, False)],
    ids=["proxy-refuses-a-healthy-service", "proxy-would-mask-a-failing-service"],
)
def test_healthy_bypasses_a_configured_proxy(serve, monkeypatch, service_status, proxy_status, expected):
    service, proxy = serve(service_status), serve(proxy_status)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
    for name in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.setenv(name, proxy.url)
    monkeypatch.setattr(urllib.request, "_opener", None)  # urlopen() caches the first opener it builds
    target = f"{service.url}/health/liveliness"
    # Control: an opener that honours the environment really does go through this proxy.
    assert _status(urllib.request.build_opener(), target) == proxy_status
    assert (proxy.requests, service.requests) == ([target], [])
    proxy.requests.clear()

    svc = _load(monkeypatch)  # loaded with the proxy configured, as the scheduled task would be
    monkeypatch.setattr(svc, "HOST", "0.0.0.0")
    monkeypatch.setattr(svc, "PORT", service.port)

    assert svc.healthy() is expected
    assert (proxy.requests, service.requests) == ([], ["/health/liveliness"])


class _Response:
    def __init__(self, status):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _Opener:
    """Records every request and answers with a fixed status, or raises `error`."""

    def __init__(self, status=200, error=None):
        self.status = status
        self.error = error
        self.calls = []

    def open(self, url, timeout=None):
        self.calls.append((url, timeout))
        if self.error is not None:
            raise self.error
        return _Response(self.status)


def _fake(svc, monkeypatch, host, **kwargs):
    fake = _Opener(**kwargs)
    monkeypatch.setattr(svc, "HOST", host)
    monkeypatch.setattr(svc, "PORT", 4321)
    monkeypatch.setattr(svc, "_OPENER", fake)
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
    [{"status": 503}, {"status": 204}, {"error": urllib.error.URLError("connection refused")}],
    ids=["non-200", "other-2xx", "unreachable"],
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
    runs = []
    log_at_run = []

    def sleep(seconds):
        slept.append(seconds)
        if len(slept) > 3:  # backstop in case main() stops reaching run_once
            raise SystemExit("runaway supervisor loop")

    def run_once():
        # Counted before anything that can raise: main() catches Exception and loops forever.
        runs.append(None)
        log_at_run.append(log_path.read_text(encoding="utf-8"))  # raw; parsed after main() has exited
        if len(runs) >= 2:  # one restart happens first; SystemExit then ends main()'s loop
            raise SystemExit(0)

    monkeypatch.setattr(svc.time, "sleep", sleep)
    monkeypatch.setattr(svc, "run_once", run_once)

    with pytest.raises(SystemExit, match="^0$"):
        svc.main()
    sys.stdout.close()

    self_check = (
        "startup self-check: health probe URL http://127.0.0.1:4321/health/liveliness "
        "(bind host '0.0.0.0', port 4321)"
    )
    assert [_messages(text) for text in log_at_run] == [[self_check], [self_check, "restarting in 10s"]]
    assert _messages(log_path.read_text(encoding="utf-8")) == [self_check, "restarting in 10s"]
    assert slept == [10]


def _messages(text):
    return [line.split(" [supervisor] ", 1)[1] for line in text.splitlines()]
