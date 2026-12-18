"""The procedure store a test run writes to is never the live one.

Before testsupport/loci_hermetic.py existed, test_procedure_learning.py and its
neighbours ran with the live QDRANT_URL from mcp/.env: findings went to a temp
MEMORY_DIR but their Qdrant points went to the live collection. 1492 such points
(source "unit-test", investigations proc-learn-observed, lc-0001, ...) were
still returned by the live procedure_search on 2026-12-18.

The procedure store is two places: findings.jsonl under MEMORY_DIR, and the
Qdrant collection _get_qdrant() resolves. These tests pin both to the session
temp root / no client, refuse a connect to the live Qdrant endpoint, and each
negative has a positive twin proving the guard can fire.
"""
import asyncio
import json
import select
import socket
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

import loci_hermetic

pytestmark = pytest.mark.skipif(
    not loci_hermetic.installed(),
    reason=f"{loci_hermetic.OPT_OUT_VAR}=1: isolation deliberately disabled",
)

ACTION_TEXT = "Restart the worker to clear the stuck queue."


def _root() -> Path:
    return Path(loci_hermetic.root()).resolve()


def _promote(server, PL, inv: str) -> tuple[str, dict]:
    server.investigation_start(investigation_id=inv, title="procedure isolation probe")
    stored = json.loads(server.investigation_store(
        investigation_id=inv, finding_type="observed", text=ACTION_TEXT,
        source="unit-test", confidence="medium",
    ))
    result = PL.maybe_promote_to_procedure(
        investigation_id=inv, finding_id=stored["finding_id"],
        verify_verdict={"verdict": "confirmed", "degraded": False},
        gen_fn=lambda prompt, **kw: {"text": "procedure", "ok": True},
    )
    return stored["finding_id"], result


def test_a_promoted_procedure_lands_in_the_temp_root_and_no_qdrant_collection():
    import procedure_learning as PL
    import server

    inv = f"proc-iso-{uuid.uuid4().hex[:8]}"
    fid, result = _promote(server, PL, inv)

    assert result == {"promoted": True, "reason": "promoted", "degraded": False}
    findings = server._inv_dir(inv) / "findings.jsonl"
    assert findings.resolve().is_relative_to(_root())
    rows = [json.loads(line) for line in findings.read_text().splitlines()]
    assert [(r["id"], r["record_type"], r["source"]) for r in rows] == [(fid, "procedure", "unit-test")]
    # The Qdrant half of the store: no client, so the promotion's upsert went nowhere.
    assert server._get_qdrant() == (None, None)
    assert server.QDRANT_COLLECTION_PREFIX == loci_hermetic.TEST_COLLECTION_PREFIX


def test_a_procedure_store_resolved_to_the_live_dir_is_refused(monkeypatch):
    """Positive twin: point MEMORY_DIR at the real ~/.loci and the same write is
    refused and recorded, so the test above would have failed had it resolved there."""
    import server

    live = Path(loci_hermetic.forbidden_roots()[0]) / "memory-sessions"
    monkeypatch.setattr(server, "MEMORY_DIR", live)
    inv = f"proc-iso-{uuid.uuid4().hex[:8]}"
    start = loci_hermetic.violation_count()
    try:
        # _inv_dir is where every procedure write (store, promote, attempt) resolves its dir.
        with pytest.raises(loci_hermetic.LiveStoreAccessError, match="reaches a live Loci store"):
            server._inv_dir(inv)
    finally:
        violations = loci_hermetic.take_violations(start)
    assert violations == [f"os.mkdir({str((live / inv).resolve())!r}) reaches a live Loci store"]


@pytest.fixture
def listener():
    socks = []

    def make():
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        socks.append(s)
        return s.getsockname()[1]

    make.sockets = socks
    yield make
    for s in socks:
        s.close()


def _accept_pending(sock, wait=0.5):
    """Accept whatever connection has reached `sock`'s backlog. select() waits
    up to `wait` s so a ConnectEx still in flight has time to land; the
    non-blocking accept() then raises BlockingIOError when nothing arrived."""
    select.select([sock], [], [], wait)
    sock.setblocking(False)
    conn, peer = sock.accept()
    conn.close()
    return peer[:2]


def test_a_connect_to_the_live_qdrant_endpoint_is_refused_and_recorded(listener, monkeypatch):
    port = listener()
    monkeypatch.setattr(loci_hermetic, "_live_endpoints",
                        loci_hermetic._live_endpoints | {("127.0.0.1", port)})
    start = loci_hermetic.violation_count()
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(loci_hermetic.LiveStoreAccessError,
                           match=rf"socket\.connect\(\('127\.0\.0\.1', {port}\)\) reaches the live Qdrant"):
            c.connect(("127.0.0.1", port))
    finally:
        c.close()
        violations = loci_hermetic.take_violations(start)
    assert violations == [f"socket.connect(('127.0.0.1', {port})) reaches the live Qdrant endpoint"]


def test_a_connect_to_any_other_endpoint_goes_through(listener):
    """Positive twin: a local stub server (what tests legitimately use) still connects."""
    port = listener()
    assert ("127.0.0.1", port) not in loci_hermetic._live_endpoints
    start = loci_hermetic.violation_count()
    c = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        c.connect(("127.0.0.1", port))
        assert c.getpeername() == ("127.0.0.1", port)
    finally:
        c.close()
    assert loci_hermetic.take_violations(start) == []


def test_live_endpoints_are_read_from_env_config_and_dotenv(tmp_path):
    cfg = tmp_path / "backends.toml"
    cfg.write_text('[qdrant]\nurl = "http://127.0.0.1:30633"\napi_key = "k"\n')
    dot = tmp_path / ".env"
    dot.write_text('OTHER=1\nQDRANT_URL="http://localhost:7000/"\n')
    got = loci_hermetic.live_qdrant_endpoints(
        environ={"QDRANT_URL": "https://Qdrant-A.example:8443"},
        config_paths=[cfg, tmp_path / "missing.toml"],
        env_files=[dot],
    )
    assert got == {
        ("qdrant-a.example", 8443),
        ("127.0.0.1", 30633),
        ("127.0.0.1", 7000), ("::1", 7000), ("localhost", 7000),
    }


def test_live_endpoints_are_empty_when_nothing_names_one(tmp_path):
    """Twin: no env, no config, no .env -> nothing blocked (the CI case)."""
    assert loci_hermetic.live_qdrant_endpoints(
        environ={}, config_paths=[tmp_path / "none.toml"], env_files=[tmp_path / ".env"],
    ) == set()


def test_the_unreachable_test_endpoint_is_never_treated_as_live():
    assert loci_hermetic.live_qdrant_endpoints(
        environ={"QDRANT_URL": loci_hermetic.UNREACHABLE}, config_paths=[], env_files=[],
    ) == set()


def test_the_collection_prefix_is_the_test_only_name():
    import qdrant_ops

    assert loci_hermetic.TEST_COLLECTION_PREFIX == "loci_tests_memory"
    assert qdrant_ops.QDRANT_COLLECTION_PREFIX == "loci_tests_memory"


def _install_in_child(tmp_path, extra_env: dict) -> dict:
    """Run install() in a fresh interpreter under a controlled environment."""
    import os
    import subprocess
    import sys

    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP")}
    env.update({"HOME": str(home), "USERPROFILE": str(home), **extra_env})
    code = (
        "import json, os, sys; sys.path.insert(0, sys.argv[1]); import loci_hermetic as h; "
        "h.install(); print(json.dumps({'live': sorted(map(list, h._live_endpoints)), "
        "'prefix': os.environ['QDRANT_COLLECTION_PREFIX'], 'url': os.environ['QDRANT_URL']}))"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", code, str(Path(loci_hermetic.__file__).parent)],
        env=env, capture_output=True, text=True, timeout=60, check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_install_blocks_the_inherited_qdrant_and_collection(tmp_path):
    got = _install_in_child(tmp_path, {"QDRANT_URL": "http://127.0.0.1:45678",
                                       "QDRANT_COLLECTION_PREFIX": "hermes_memory"})
    assert ["127.0.0.1", 45678] in got["live"]
    assert got["prefix"] == "loci_tests_memory"
    assert got["url"] == loci_hermetic.UNREACHABLE


def test_install_without_an_inherited_qdrant_does_not_block_that_port(tmp_path):
    """Twin: same child, no QDRANT_URL inherited -> that endpoint is not blocked."""
    got = _install_in_child(tmp_path, {})
    assert ["127.0.0.1", 45678] not in got["live"]
    assert got["prefix"] == "loci_tests_memory"


# --- review of #569: address spellings, default ports, hostnames ---------------

@pytest.mark.parametrize("url, expected", [
    ("http://[0:0:0:0:0:0:0:1]:7000", {("::1", 7000)}),
    ("http://127.1:7000", {("127.0.0.1", 7000)}),
    ("http://[::ffff:127.0.0.1]:7000", {("127.0.0.1", 7000)}),
    ("http://127.0.0.2:7000", {("127.0.0.2", 7000)}),   # twin: a different host stays distinct
])
def test_endpoint_addresses_are_normalised(url, expected):
    assert loci_hermetic._endpoint_addrs(url) == expected


def test_an_https_url_without_a_port_blocks_443_and_both_qdrant_ports():
    assert loci_hermetic._endpoint_addrs("https://q.example") == {
        ("q.example", 443), ("q.example", 6333), ("q.example", 6334)}


def test_an_explicit_port_blocks_only_that_port():
    """Twin: with a port in the URL nothing is guessed."""
    assert loci_hermetic._endpoint_addrs("https://q.example:8443") == {("q.example", 8443)}


def test_a_connect_spelled_differently_is_still_refused(monkeypatch):
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", 45679)})
    start = loci_hermetic.violation_count()
    try:
        with pytest.raises(loci_hermetic.LiveStoreAccessError, match="reaches the live Qdrant"):
            loci_hermetic._audit("socket.connect", (None, ("::ffff:127.0.0.1", 45679, 0, 0)))
        # Twin: same spelling, another port, goes through.
        assert loci_hermetic._audit("socket.connect", (None, ("::ffff:127.0.0.1", 45680, 0, 0))) is None
    finally:
        violations = loci_hermetic.take_violations(start)
    assert violations == ["socket.connect(('::ffff:127.0.0.1', 45679)) reaches the live Qdrant endpoint"]


def test_a_connect_by_hostname_is_refused_before_resolution(monkeypatch):
    """The connect audit only sees the resolved IP; the name is caught at getaddrinfo."""
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("qdrant-box", 45681)})
    start = loci_hermetic.violation_count()
    try:
        with pytest.raises(loci_hermetic.LiveStoreAccessError,
                           match=r"socket\.getaddrinfo\('qdrant-box', 45681\) reaches the live Qdrant"):
            socket.create_connection(("Qdrant-Box", 45681), timeout=1)
    finally:
        violations = loci_hermetic.take_violations(start)
    assert violations == ["socket.getaddrinfo('qdrant-box', 45681) reaches the live Qdrant endpoint"]


def test_a_connect_by_another_hostname_goes_through(listener, monkeypatch):
    """Twin: a name that is not live resolves and connects."""
    port = listener()
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("qdrant-box", port)})
    start = loci_hermetic.violation_count()
    with socket.create_connection(("localhost", port), timeout=2) as c:
        assert c.getpeername() == ("127.0.0.1", port)
    assert loci_hermetic.take_violations(start) == []


def test_install_time_resolution_adds_the_hosts_addresses():
    got = loci_hermetic.live_qdrant_endpoints(
        environ={"QDRANT_URL": "http://qdrant-box:7001"}, config_paths=[], env_files=[],
        resolve=lambda host: ["10.1.2.3", "::FFFF:10.1.2.4"] if host == "qdrant-box" else [],
    )
    assert got == {("qdrant-box", 7001), ("10.1.2.3", 7001), ("10.1.2.4", 7001)}


def test_install_time_resolution_failure_keeps_the_name():
    """Twin: an unresolvable name is still blocked by name."""
    got = loci_hermetic.live_qdrant_endpoints(
        environ={"QDRANT_URL": "http://qdrant-box:7001"}, config_paths=[], env_files=[],
        resolve=lambda host: [],
    )
    assert got == {("qdrant-box", 7001)}


def test_the_default_resolver_resolves_localhost():
    assert "127.0.0.1" in loci_hermetic._resolve_host("localhost")


def test_a_portless_lookup_of_a_live_host_is_not_refused(monkeypatch):
    """Twin of the hostname refusal: resolving the name without a port is not a
    connect (the connect audit still sees the IP), so it is left alone."""
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("localhost", 45682)})
    start = loci_hermetic.violation_count()
    assert "127.0.0.1" in loci_hermetic._resolve_host("localhost")
    assert loci_hermetic.take_violations(start) == []


def test_install_resolves_a_named_live_qdrant(tmp_path):
    """install() itself resolves names (before HOME/env are rewritten); the
    machine's own hostname resolves without DNS."""
    name = socket.gethostname().lower()
    addrs = {loci_hermetic._norm_host(a) for a in loci_hermetic._resolve_host(name)}
    assert addrs, f"{name} did not resolve"
    got = _install_in_child(tmp_path, {"QDRANT_URL": f"http://{name}:45690"})
    live = {tuple(e) for e in got["live"]}
    assert (name, 45690) in live
    assert {(a, 45690) for a in addrs} <= live



# --- re-review of #569: async connects, local aliases, resolver time limit -------

def _new_loop():
    # On Windows the default loop is the Proactor, which connects through
    # ConnectEx and raises no socket.connect audit event of its own.
    return asyncio.ProactorEventLoop() if sys.platform == "win32" else asyncio.new_event_loop()


async def _open(port):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    assert writer.get_extra_info("peername")[:2] == ("127.0.0.1", port)
    local = writer.get_extra_info("sockname")[:2]
    writer.close()
    return local


def test_an_async_connect_to_the_live_endpoint_is_refused(listener, monkeypatch):
    port = listener()
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", port)})
    start = loci_hermetic.violation_count()
    loop = _new_loop()
    try:
        with pytest.raises(loci_hermetic.LiveStoreAccessError,
                           match=rf"socket\.connect\(\('127\.0\.0\.1', {port}\)\) reaches the live Qdrant"):
            loop.run_until_complete(_open(port))
    finally:
        loop.close()
        violations = loci_hermetic.take_violations(start)
    assert violations == [f"socket.connect(('127.0.0.1', {port})) reaches the live Qdrant endpoint"]
    # The refusal must come before ConnectEx: nothing reached the listener.
    with pytest.raises(BlockingIOError):
        _accept_pending(listener.sockets[0])


def test_an_async_connect_to_another_port_goes_through(listener, monkeypatch):
    """Twin: the same loop reaches a port that is not live."""
    live, other = listener(), listener()
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", live)})
    start = loci_hermetic.violation_count()
    loop = _new_loop()
    try:
        local = loop.run_until_complete(_open(other))
    finally:
        loop.close()
    assert loci_hermetic.take_violations(start) == []
    # The connection really reached the other listener, and from this loop's socket.
    assert _accept_pending(listener.sockets[1]) == local


def _refused(host, port) -> bool:
    start = loci_hermetic.violation_count()
    try:
        loci_hermetic._audit("socket.connect", (None, (host, port)))
        return False
    except loci_hermetic.LiveStoreAccessError:
        return True
    finally:
        loci_hermetic.take_violations(start)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "127.0.0.2", "::1", "10.9.9.9", "172.21.160.1"])
def test_a_non_default_live_loopback_port_is_refused_on_every_host(monkeypatch, host):
    """30633 on loopback is reachable through 0.0.0.0, ::, other loopbacks and a
    portproxy on another address: a non-default live port is blocked everywhere."""
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", 30633)})
    monkeypatch.setattr(loci_hermetic, "_own_addrs", set())
    assert _refused(host, 30633) is True


def test_a_non_default_live_loopback_port_leaves_other_ports_alone(monkeypatch):
    """Twin: the next port on the same hosts goes through."""
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", 30633)})
    monkeypatch.setattr(loci_hermetic, "_own_addrs", set())
    assert [_refused(h, 30634) for h in ("0.0.0.0", "::", "172.21.160.1")] == [False, False, False]


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "127.0.0.5", "10.9.9.9"])
def test_a_default_live_loopback_port_is_refused_on_local_addresses(monkeypatch, host):
    """6333 on loopback: blocked on any loopback/unspecified address and on this
    machine's own addresses (10.9.9.9 stands in for one)."""
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", 6333)})
    monkeypatch.setattr(loci_hermetic, "_own_addrs", {"10.9.9.9"})
    assert _refused(host, 6333) is True


def test_a_default_live_loopback_port_on_a_remote_host_goes_through(monkeypatch):
    """Twin: a test's Qdrant on another machine's default port is not this live one."""
    monkeypatch.setattr(loci_hermetic, "_live_endpoints", {("127.0.0.1", 6333)})
    monkeypatch.setattr(loci_hermetic, "_own_addrs", {"10.9.9.9"})
    assert _refused("10.1.1.1", 6333) is False


def test_unspecified_addresses_normalise():
    assert [loci_hermetic._norm_host(h) for h in ("0.0.0.0", "[::]", "0:0:0:0:0:0:0:0")] == [
        "0.0.0.0", "::", "::"]


def test_install_records_this_machines_own_addresses(tmp_path):
    name = socket.gethostname().lower()
    addrs = {loci_hermetic._norm_host(a) for a in loci_hermetic._resolve_host(name)}
    assert addrs, f"{name} did not resolve"
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import loci_hermetic as h; "
            "h.install(); print(json.dumps(sorted(h._own_addrs)))")
    import os
    import subprocess

    home = tmp_path / "home"
    home.mkdir()
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "SYSTEMROOT", "TEMP", "TMP")}
    env.update({"HOME": str(home), "USERPROFILE": str(home)})
    out = subprocess.run([sys.executable, "-I", "-c", code, str(Path(loci_hermetic.__file__).parent)],
                         env=env, capture_output=True, text=True, timeout=60, check=True)
    assert addrs <= set(json.loads(out.stdout.strip().splitlines()[-1]))


def test_the_resolver_gives_up_at_its_time_limit(monkeypatch):
    release = threading.Event()
    calls = []

    def blocking(host, *args, **kwargs):
        calls.append(host)
        release.wait(3.0)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", blocking)
    t0 = time.monotonic()
    try:
        assert loci_hermetic._resolve_host("slow-host", timeout=0.2) == []
        assert time.monotonic() - t0 < 1.5
    finally:
        release.set()
    assert calls == ["slow-host"]


def test_the_resolver_returns_what_a_prompt_lookup_gives(monkeypatch):
    """Twin: the same stub, already released, answers within the limit."""
    calls = []

    def prompt(host, *args, **kwargs):
        calls.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 0))]

    monkeypatch.setattr(socket, "getaddrinfo", prompt)
    assert loci_hermetic._resolve_host("fast-host", timeout=0.2) == ["10.0.0.1"]
    assert calls == ["fast-host"]


def test_install_time_resolution_resolves_each_host_once():
    calls = []

    def resolve(host):
        calls.append(host)
        return ["10.1.2.3"]

    got = loci_hermetic.live_qdrant_endpoints(
        environ={"QDRANT_URL": "https://qdrant-box"}, config_paths=[], env_files=[], resolve=resolve)
    assert calls == ["qdrant-box"]
    assert got == {(h, p) for h in ("qdrant-box", "10.1.2.3") for p in (443, 6333, 6334)}
