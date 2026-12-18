"""Session-wide isolation for Loci's pytest suites.

Why this exists: mcp/server.py and its backends resolve every store from the
environment -- HOME, LOCI_MEMORY_DIR, ~/.loci/backends.toml, the repo .env files
(mcp/.env with override=True) -- and most of that happens at *import* time. A
test run on the machine in daily use therefore read and wrote the live
investigation store, the live Qdrant collection and ~/.hermes, while the same
run on a clean CI runner found nothing and passed. The memcheck audit-log
incident recorded in mcp/tests/conftest.py is the worked example.

``install()`` is called from a conftest at import time -- before pytest imports
any test module, and so before ``server`` is imported -- and does three things:

1. Points every store at a fresh temp root: HOME, HERMES_HOME, LOCI_CONFIG,
   LOCI_MEMORY_DIR, MNEMOSYNE_DATA_DIR; the GPU load signal
   (LOCI_GPU_LOAD_PATH) at a file that does not exist, so generate() routes as
   on an idle machine; backend URLs at an unreachable port; API keys removed;
   any inherited variable whose value lies under the real ~/.loci or ~/.hermes
   removed. The process temp dir (tempfile.tempdir and TMPDIR) moves under that
   root too: server.audit_log writes the global log to MEMORY_DIR.parent /
   "audit", and the many tests that set MEMORY_DIR to a bare mkdtemp()
   otherwise wrote /tmp/audit on the shared machine, where it outlived the run
   and was read back by later runs.
2. Stops ``dotenv.load_dotenv`` from reading this checkout's own .env files,
   which would otherwise put the live QDRANT_URL/QDRANT_API_KEY back.
   Explicit paths (a test's tmp_path) still load.
3. Installs an audit hook that refuses -- and records -- any open, sqlite
   connect, listdir, mkdir, rename, remove or rmtree under the real ~/.loci or
   ~/.hermes, or of the live GPU load signal /run/user/<uid>/loci_gpu_load.json
   (written by the sidecar; a busy GPU changed test outcomes), and any socket
   connect to the live Qdrant endpoint (read before isolation from QDRANT_URL,
   the real ~/.loci/backends.toml and this checkout's .env files). The refusal
   raises ``LiveStoreAccessError`` (a PermissionError, so fail-open code
   degrades rather than crashes), and because fail-open code may swallow it,
   the conftest also fails the test from the record.
4. Pins QDRANT_COLLECTION_PREFIX to a test-only name, so even a test that
   reaches a real Qdrant cannot write the live collection (an inherited
   QDRANT_COLLECTION_PREFIX=hermes_memory is the live one on the dev machine).

Before this existed, the Qdrant half of every test write went to the live
collection: 1492 "unit-test" points (proc-learn-observed, lc-0001, ...) from
2026-09-01..21 were still returned by the live procedure_search in 2026-12.

Not covered: a subprocess the tests start runs without this audit hook (only
its environment, which points at the temp root and UNREACHABLE, is inherited).

Opt-out, for an intentional live smoke test only: ``LOCI_TESTS_LIVE=1``.
Nothing else disables it.
"""
from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

OPT_OUT_VAR = "LOCI_TESTS_LIVE"
UNREACHABLE = "http://127.0.0.1:1"
# Qdrant collection every test process uses; no live deployment is named this.
TEST_COLLECTION_PREFIX = "loci_tests_memory"
_LOOPBACK_NAMES = {"localhost": ("127.0.0.1", "::1", "localhost")}

REPO_ROOT = Path(__file__).resolve().parent.parent

# Endpoints whose unset default is a localhost probe: pin them to a port nothing
# listens on, so "unset" cannot quietly resolve to the developer's live service.
# Only the base variable of each chain is pinned; the higher-precedence overrides
# (OLLAMA_GEN_URL, LOCI_OLLAMA_GEN_URL, OLLAMA_URL) are removed below, so a test
# that sets OLLAMA_BASE_URL to its own stub server is still the one that wins.
_UNREACHABLE_URLS = (
    "QDRANT_URL",
    "OLLAMA_BASE_URL",
    "LOCI_LOCAL_OLLAMA",
)

# Endpoints whose unset value means "feature off", and credentials. Removed
# rather than pinned, so the code under test sees the same thing as on CI.
_REMOVED = (
    "OLLAMA_URL",
    "OLLAMA_GEN_URL",
    "LOCI_OLLAMA_GEN_URL",
    "LOCI_LITELLM_PROXY_URL",       # set = Loci sends its own model calls there
    "LOCI_LITELLM_API_KEY",
    "LOCI_LLM_LOCAL_MODELS",
    "LOCI_LLM_MODEL_GEN",
    "LOCI_LLM_MODEL_VERIFY",
    "LOCI_LLM_MODEL_EMBED",
    "QDRANT_API_KEY",
    "QDRANT_KEY",
    "EMBED_API_KEY",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "ANTHROPIC_API_KEY",
    "ABLITERATION_API_KEY",
    "ABLITERATION_BASE_URL",
    "GITHUB_COPILOT_OAUTH_TOKEN",
    "LOCI_MCP_TOKEN",
    "HERMES_MCP_TOKEN",
    "HERMES_MEMORY_DIR",
    "LOCI_TRAJECTORY_DIR",  # policy/trajectory/adherence stores then default under LOCI_HOME
    "LOCI_ADHERENCE_DIR",
    "LOCI_MEMORY_MD_DIR",
    "LOCI_EVENT_LOG",
    "RERANK_HTTP_URL",
    "MNEMOSYNE_LLM_BASE_URL",
    "MNEMOSYNE_EMBEDDING_API_URL",
    "EMBED_WORKER_URL",
    "HERMES_A2A_URL",
    "MRPINK_A2A_URL",
)

_SEARCH_PATH_VARS = {"PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "MANPATH", "VIRTUAL_ENV"}

# Audit events whose arguments carry filesystem paths (positions to check).
_PATH_EVENTS = {
    "open": (0,),
    "sqlite3.connect": (0,),
    "os.listdir": (0,),
    "os.scandir": (0,),
    "os.mkdir": (0,),
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.rename": (0, 1),
    "os.symlink": (0, 1),
    "os.link": (0, 1),
    "os.truncate": (0,),
    "os.chmod": (0,),
    "os.utime": (0,),
    "shutil.rmtree": (0,),
    "shutil.copyfile": (0, 1),
    "shutil.move": (0, 1),
    "glob.glob": (0,),
}


class LiveStoreAccessError(PermissionError):
    """A test touched the real ~/.loci or ~/.hermes."""


_state: dict = {"installed": False, "root": None, "forbidden": (), "forbidden_files": (),
                "violations": []}

GPU_LOAD_PATH_VAR = "LOCI_GPU_LOAD_PATH"


def live_gpu_load_path() -> str:
    """The live GPU load signal the sidecar writes (mirrors gpu_load.live_signal_path)."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:  # Windows: no sidecar, no signal
        return ""
    return f"/run/user/{getuid()}/loci_gpu_load.json"


def _forbidden_files() -> tuple[str, ...]:
    files = set()
    live = live_gpu_load_path()
    if live:
        files.add(os.path.abspath(live))
        files.add(os.path.realpath(live))
    return tuple(sorted(files))


def _real_homes() -> set[str]:
    homes = set()
    for var in ("HOME", "USERPROFILE"):
        value = os.environ.get(var)
        if value:
            homes.add(value)
    try:
        import pwd

        homes.add(pwd.getpwuid(os.getuid()).pw_dir)
    except Exception:
        pass
    try:
        homes.add(str(Path.home()))
    except Exception:
        pass
    return {h for h in homes if h and os.path.abspath(h) != os.path.abspath(os.sep)}


def _forbidden_roots() -> tuple[str, ...]:
    roots = set()
    for home in _real_homes():
        for name in (".loci", ".hermes"):
            candidate = os.path.join(home, name)
            roots.add(os.path.abspath(candidate))
            roots.add(os.path.realpath(candidate))
    return tuple(sorted(roots))


def is_forbidden(path) -> bool:
    """True when ``path`` lies under the real ~/.loci or ~/.hermes, or is the live GPU signal."""
    if isinstance(path, int) or path is None:
        return False
    try:
        text = os.fsdecode(os.fspath(path))
    except TypeError:
        return False
    if not text or text == ":memory:" or text.startswith("file:"):
        return False
    absolute = os.path.abspath(os.path.expanduser(text)) if text.startswith("~") else os.path.abspath(text)
    for root in _state["forbidden"]:
        if absolute == root or absolute.startswith(root + os.sep):
            return True
    return absolute in _state["forbidden_files"]


# Qdrant's REST and gRPC ports: a URL without a port may reach either.
_QDRANT_DEFAULT_PORTS = (6333, 6334)


def _norm_host(host) -> str:
    """Canonical spelling: one form per IP ([0:..:1] -> ::1, 127.1 -> 127.0.0.1,
    ::ffff:a.b.c.d -> a.b.c.d); names lowercased."""
    import ipaddress
    import socket

    if isinstance(host, bytes):
        host = host.decode("ascii", "replace")
    text = str(host).strip().strip("[]").split("%", 1)[0].lower()
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        try:  # legacy IPv4 spellings ipaddress rejects: 127.1, 0x7f.1
            if not text or not text[0].isdigit():
                raise OSError
            ip = ipaddress.IPv4Address(socket.inet_aton(text))
        except OSError:
            return text
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.compressed


def _endpoint_addrs(url: str) -> set:
    """(host, port) pairs a connect to ``url`` can use; IP literals and localhost only resolve."""
    from urllib.parse import urlparse

    try:
        parsed = urlparse(url.strip().strip("\"'"))
        host = _norm_host(parsed.hostname or "")
        if parsed.port:
            ports = (parsed.port,)
        else:
            ports = (443 if parsed.scheme == "https" else 80,) + _QDRANT_DEFAULT_PORTS
    except ValueError:
        return set()
    if not host:
        return set()
    return {(h, port) for h in _LOOPBACK_NAMES.get(host, (host,)) for port in ports}


def _resolve_host(host: str, timeout: float = 2.0) -> list:
    """Addresses ``host`` resolves to now, bounded: a hung resolver gives []."""
    import socket
    import threading

    found: list = []

    def run():
        try:
            found.extend(info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM))
        except OSError:
            pass

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(timeout)
    return list(found) if not t.is_alive() else []


def live_qdrant_endpoints(environ=None, config_paths=None, env_files=None, resolve=None) -> set:
    """The live Qdrant endpoints named by the environment, backends.toml and .env files.

    Read before isolation replaces them; the test endpoint UNREACHABLE is never live.
    ``resolve(host) -> [address]`` adds what a hostname resolves to (install()
    passes _resolve_host); the name itself stays blocked at getaddrinfo.
    """
    import re

    env = os.environ if environ is None else environ
    urls = [env.get("QDRANT_URL") or ""]
    if config_paths is None:
        config_paths = [Path(h) / ".loci" / "backends.toml" for h in _real_homes()]
        if env.get("LOCI_CONFIG"):
            config_paths.append(Path(env["LOCI_CONFIG"]))
    for path in config_paths:
        try:
            import tomllib

            data = tomllib.loads(Path(path).read_text("utf-8"))
        except Exception:
            continue
        urls.append(str((data.get("qdrant") or {}).get("url") or ""))
    if env_files is None:
        env_files = [REPO_ROOT / ".env", REPO_ROOT / "mcp" / ".env"]
    for path in env_files:
        try:
            text = Path(path).read_text("utf-8", errors="replace")
        except OSError:
            continue
        urls += re.findall(r"^\s*(?:export\s+)?QDRANT_URL\s*=\s*(\S+)", text, re.MULTILINE)
    unreachable = _endpoint_addrs(UNREACHABLE)
    out: set = set()
    for url in urls:
        if url:
            out |= _endpoint_addrs(url) - unreachable
    if resolve is not None:
        names: dict = {}
        for host, port in out:
            if not host[:1].isdigit() and ":" not in host:
                names.setdefault(host, set()).add(port)
        for host, ports in names.items():  # one lookup per host, not per (host, port)
            addrs = {_norm_host(a) for a in resolve(host)}
            out = out | {(a, port) for a in addrs for port in ports}
    return out


_live_endpoints: set = set()


def _shown(arg) -> str:
    """repr of a path argument as a str, whether the caller passed a str or a Path."""
    try:
        return repr(os.fsdecode(os.fspath(arg)))
    except TypeError:
        return repr(arg)


# This machine's own addresses (its hostname's), filled by install(): a
# loopback-only live service is often reachable through them (a netsh
# portproxy, a 0.0.0.0 bind).
_own_addrs: set = set()
_SCHEME_DEFAULT_PORTS = frozenset({80, 443, *_QDRANT_DEFAULT_PORTS})


def _is_loopback(host: str) -> bool:
    """Loopback or unspecified (0.0.0.0 / :: reach loopback listeners)."""
    import ipaddress

    if host == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified


def _live_port(host, port) -> bool:
    # No port (a bare name lookup) is not a connect; the connect audit still sees the IP.
    try:
        port = int(port)
    except (TypeError, ValueError):
        return False
    if (host, port) in _live_endpoints:
        return True
    if not any(p == port and _is_loopback(h) for h, p in _live_endpoints):
        return False
    # A live service on loopback: its port is live on every local address, and a
    # non-default port (30633) on any address -- a portproxy can sit anywhere.
    return port not in _SCHEME_DEFAULT_PORTS or _is_loopback(host) or host in _own_addrs


def _audit(event: str, args: tuple) -> None:
    if event == "socket.getaddrinfo":
        # A connect by name: the connect audit only ever sees the resolved IP.
        if not _state["installed"] or len(args) < 2 or not isinstance(args[0], (str, bytes)):
            return
        host = _norm_host(args[0])
        if _live_port(host, args[1]):
            port = args[1]
            message = f"socket.getaddrinfo({host!r}, {port!r}) reaches the live Qdrant endpoint"
            _state["violations"].append(message)
            raise LiveStoreAccessError(message)
        return
    if event == "socket.connect":
        if not _state["installed"] or len(args) < 2:
            return
        address = args[1]
        if isinstance(address, tuple) and len(address) >= 2 and isinstance(address[0], str):
            if _live_port(_norm_host(address[0]), address[1]):
                message = f"socket.connect({address[:2]!r}) reaches the live Qdrant endpoint"
                _state["violations"].append(message)
                raise LiveStoreAccessError(message)
        return
    positions = _PATH_EVENTS.get(event)
    if positions is None or not _state["installed"]:
        return
    for pos in positions:
        if pos < len(args) and is_forbidden(args[pos]):
            message = f"{event}({_shown(args[pos])}) reaches a live Loci store"
            _state["violations"].append(message)
            raise LiveStoreAccessError(message)


def _guard_dotenv() -> None:
    """Keep this checkout's .env files out of the test process."""
    try:
        import dotenv
        import dotenv.main
    except Exception:
        return
    original = dotenv.main.load_dotenv
    if getattr(original, "_loci_hermetic", False):
        return
    blocked = {
        os.path.realpath(REPO_ROOT / ".env"),
        os.path.realpath(REPO_ROOT / "mcp" / ".env"),
    }

    def load_dotenv(dotenv_path=None, *args, **kwargs):
        # No explicit path means find_dotenv(), which walks up from the caller
        # and would land on the repo .env: refuse that as well.
        if dotenv_path is None and kwargs.get("stream") is None and not args:
            return False
        if dotenv_path is not None and os.path.realpath(os.fspath(dotenv_path)) in blocked:
            return False
        return original(dotenv_path, *args, **kwargs)

    load_dotenv._loci_hermetic = True
    dotenv.load_dotenv = load_dotenv
    dotenv.main.load_dotenv = load_dotenv


def _guard_proactor_connect() -> None:
    """Windows' Proactor loop connects through ConnectEx, which raises no
    socket.connect audit event (and asyncio skips getaddrinfo for IP literals),
    so httpx/aiohttp/AsyncQdrantClient bypassed the guard. Raise the event first."""
    if sys.platform != "win32":
        return
    try:
        from asyncio import windows_events
    except ImportError:
        return
    original = windows_events.IocpProactor.connect
    if getattr(original, "_loci_hermetic", False):
        return

    def connect(self, conn, address):
        sys.audit("socket.connect", conn, address)
        return original(self, conn, address)

    connect._loci_hermetic = True
    windows_events.IocpProactor.connect = connect


def install() -> dict:
    """Isolate this process. Idempotent; a no-op under LOCI_TESTS_LIVE=1."""
    if _state["installed"] or os.environ.get(OPT_OUT_VAR) == "1":
        return _state

    too_late = [m for m in ("server", "backends", "qdrant_ops", "inv_store") if m in sys.modules]
    if too_late:
        raise RuntimeError(
            f"loci_hermetic.install() ran after {too_late} were imported; those modules "
            "read the environment at import time, so isolation would not apply to them."
        )

    forbidden = _forbidden_roots()
    forbidden_files = _forbidden_files()
    # Before anything below rewrites QDRANT_URL/HOME: what the live endpoint is.
    _live_endpoints.update(live_qdrant_endpoints(resolve=_resolve_host))
    import socket as _socket

    _own_addrs.update(_norm_host(a) for a in _resolve_host(_socket.gethostname()))
    root = Path(tempfile.mkdtemp(prefix="loci-tests-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)

    # An inherited variable that names a live store (LOCI_EVENT_LOG=~/.hermes/...,
    # an exported LOCI_MEMORY_DIR) goes. Search-path variables are left alone:
    # dropping PATH to scrub one entry would break far more than it protects.
    _state["forbidden"] = forbidden
    for key, value in list(os.environ.items()):
        if key in _SEARCH_PATH_VARS or not value:
            continue
        if is_forbidden(value):
            del os.environ[key]
    _state["forbidden"] = ()
    for key in _REMOVED:
        os.environ.pop(key, None)

    home = root / "home"
    home.mkdir()
    os.environ.update({
        "HOME": str(home),
        "USERPROFILE": str(home),
        "HERMES_HOME": str(home / ".hermes"),
        # State root for the policy, trajectory and adherence stores (loci.policy.loci_home()):
        # a default-constructed PolicyBackend()/AdherenceStore() lands here, never in ~/.loci.
        "LOCI_HOME": str(root / "loci-home"),
        "LOCI_CONFIG": str(root / "no-such-backends.toml"),
        "LOCI_MEMORY_DIR": str(root / "memory-sessions"),
        "MNEMOSYNE_DATA_DIR": str(root / "mnemosyne"),
        # Never created: read_gpu_load() finds no signal and fails open, as on CI.
        GPU_LOAD_PATH_VAR: str(root / "gpu-load" / "loci_gpu_load.json"),
    })
    for key in _UNREACHABLE_URLS:
        os.environ[key] = UNREACHABLE
    os.environ["QDRANT_COLLECTION_PREFIX"] = TEST_COLLECTION_PREFIX

    # mkdtemp()/TemporaryDirectory() land under the root, so MEMORY_DIR.parent of
    # a test's temp store (where the global audit log goes) is the root's tmp/,
    # not the machine-wide /tmp.
    tmp = root / "tmp"
    tmp.mkdir()
    os.environ["TMPDIR"] = str(tmp)
    tempfile.tempdir = str(tmp)

    _guard_dotenv()
    _guard_proactor_connect()
    _state.update(root=root, forbidden=forbidden, forbidden_files=forbidden_files, installed=True)
    sys.addaudithook(_audit)
    return _state


def root() -> "Path | None":
    return _state["root"]


def forbidden_roots() -> tuple[str, ...]:
    return _state["forbidden"]


def forbidden_files() -> tuple[str, ...]:
    return _state["forbidden_files"]


def installed() -> bool:
    return _state["installed"]


def violation_count() -> int:
    return len(_state["violations"])


def take_violations(since: int = 0) -> list[str]:
    """Return and clear the recorded live-store accesses from index ``since`` on."""
    out = _state["violations"][since:]
    del _state["violations"][since:]
    return out


def report_header() -> str:
    if not _state["installed"]:
        return f"loci-hermetic: DISABLED ({OPT_OUT_VAR}=1) -- tests may touch live stores"
    return f"loci-hermetic: isolated under {_state['root']}"


def pytest_hooks() -> dict:
    """Conftest members that turn a recorded access into a failure.

    Use as ``globals().update(loci_hermetic.pytest_hooks())`` in a conftest.
    The audit hook already refused the access, but most store code is fail-open
    and would turn that refusal into a quiet degraded result -- a pass -- so the
    test that caused it is failed from the record instead.
    """
    import pytest

    @pytest.fixture(autouse=True)
    def _fail_on_live_store_access():
        # Also puts os.environ back as the test found it. Tests that set or pop
        # variables directly (not via monkeypatch) leaked into every later test:
        # one popped LOCI_MEMORY_DIR, another left QDRANT_API_KEY behind, and the
        # isolation above was silently undone for the rest of the session.
        start = violation_count()
        environ = dict(os.environ)
        yield
        if dict(os.environ) != environ:
            os.environ.clear()
            os.environ.update(environ)
        violations = take_violations(start)
        if violations:
            pytest.fail("test reached a live Loci store:\n  " + "\n  ".join(violations),
                        pytrace=False)

    def pytest_report_header(config):  # noqa: ARG001
        return report_header()

    def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
        # Accesses outside any test: collection, module import, session fixtures.
        violations = take_violations()
        if violations:
            sys.stderr.write("\nloci-hermetic: live-store access outside a test:\n  "
                             + "\n  ".join(violations) + "\n")
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    return {
        "_fail_on_live_store_access": _fail_on_live_store_access,
        "pytest_report_header": pytest_report_header,
        "pytest_sessionfinish": pytest_sessionfinish,
    }
