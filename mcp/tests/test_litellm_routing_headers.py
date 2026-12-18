"""Loci's LiteLLM calls carry the router's session, role and client headers.

The proxy's colony router keys its cells by (arm, task class, tier) and the merge labeller credits a merged PR's
session ``<owner/repo>@<branch>`` (loci-litellm ``merge_labeller``). So every call Loci sends says who it is
(``x-loci-client``), which session it belongs to (``x-loci-session``) and in which role (``x-loci-task-class``:
build, review, scan, chat). Explicit arguments win, then LOCI_SESSION / LOCI_TASK_CLASS / LOCI_CLIENT, then the
session derived from the working directory's git remote and branch; outside a repo no session header is sent.

Only the transport (``urllib.request.urlopen``) is faked; git runs for real on a throwaway repo.
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from _fake_openai import FakeOpenAI, chat_reply, embed_reply  # noqa: E402
from loci import litellm_client as lc  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs the git CLI")


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    # tmp_path may sit inside a checkout (this one): git must not find a repo above it
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    for name in ("LOCI_SESSION", "LOCI_TASK_CLASS", "LOCI_CLIENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(lc, "SESSION_FROM_CWD", True)   # the library default; importing server turns it off
    lc._SESSION_CACHE.clear()
    yield
    lc._SESSION_CACHE.clear()


def git_repo(path: Path, remote: str, branch: str) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    run = lambda *a: subprocess.run(["git", "-C", str(path), *a], check=True, capture_output=True, timeout=30)
    run("init", "-q")
    run("checkout", "-q", "-b", branch)
    run("remote", "add", "origin", remote)
    return path


@pytest.mark.parametrize("remote", [
    "https://github.com/rjmendez/loci.git",
    "https://github.com/rjmendez/loci",
    "git@github.com:rjmendez/loci.git",
    "ssh://git@github.com/rjmendez/loci.git",
])
def test_the_session_is_owner_repo_at_branch_from_the_git_remote(tmp_path, remote):
    repo = git_repo(tmp_path / "r", remote, "feat/router-labels")
    assert lc.git_session(str(repo)) == "rjmendez/loci@feat/router-labels"


def test_outside_a_git_repo_there_is_no_session(tmp_path):
    (tmp_path / "plain").mkdir()
    assert lc.git_session(str(tmp_path / "plain")) == ""


def test_a_detached_head_has_no_session(tmp_path):
    repo = git_repo(tmp_path / "r", "https://github.com/rjmendez/loci.git", "main")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "x"], check=True, capture_output=True, timeout=30)
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "--detach"], check=True, capture_output=True, timeout=30)
    assert lc.git_session(str(repo)) == ""


def test_a_repo_without_an_origin_has_no_session(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True, timeout=30)
    assert lc.git_session(str(repo)) == ""


def test_routing_headers_default_to_the_client_name_and_the_cwd_session(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "r", "https://github.com/rjmendez/loci.git", "feat/x")
    monkeypatch.chdir(repo)
    assert lc.routing_headers() == {"x-loci-client": "loci-mcp", "x-loci-session": "rjmendez/loci@feat/x"}


def test_routing_headers_outside_a_repo_send_no_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert lc.routing_headers(task_class="scan") == {"x-loci-client": "loci-mcp", "x-loci-task-class": "scan"}


def test_env_overrides_the_derived_values(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "r", "https://github.com/rjmendez/loci.git", "feat/x")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("LOCI_SESSION", "rjmendez/other@feat/y")
    monkeypatch.setenv("LOCI_TASK_CLASS", "review")
    monkeypatch.setenv("LOCI_CLIENT", "bma-offload")
    assert lc.routing_headers() == {"x-loci-client": "bma-offload", "x-loci-session": "rjmendez/other@feat/y",
                                    "x-loci-task-class": "review"}


def test_explicit_arguments_win_over_env(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCI_SESSION", "rjmendez/other@feat/y")
    monkeypatch.setenv("LOCI_TASK_CLASS", "review")
    monkeypatch.setenv("LOCI_CLIENT", "env-client")
    assert lc.routing_headers(task_class="build", session="rjmendez/loci@feat/z", client="arg-client") == {
        "x-loci-client": "arg-client", "x-loci-session": "rjmendez/loci@feat/z", "x-loci-task-class": "build"}


def test_header_values_are_cleaned_to_printable_ascii_and_capped(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    out = lc.routing_headers(task_class="bu\nild", session="o/r@" + "b" * 300 + "\u00e9")
    assert out["x-loci-task-class"] == "build"
    assert out["x-loci-session"] == ("o/r@" + "b" * 300)[:200]


def test_the_cwd_session_is_cached_and_re_read_after_the_ttl(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "r", "https://github.com/rjmendez/loci.git", "feat/a")
    now = [1000.0]
    monkeypatch.setattr(lc, "_monotonic", lambda: now[0])
    assert lc.cwd_session(str(repo)) == "rjmendez/loci@feat/a"
    subprocess.run(["git", "-C", str(repo), "checkout", "-q", "-b", "feat/b"], check=True, capture_output=True, timeout=30)
    now[0] += lc.SESSION_TTL_S - 1
    assert lc.cwd_session(str(repo)) == "rjmendez/loci@feat/a"
    now[0] += 1
    assert lc.cwd_session(str(repo)) == "rjmendez/loci@feat/b"


def test_a_chat_call_sends_the_routing_headers(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "r", "git@github.com:rjmendez/loci.git", "feat/headers")
    monkeypatch.chdir(repo)
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    lc.call_litellm_proxy("medium-tier", [{"role": "user", "content": "p"}], task_class="review",
                          base_url="http://proxy:4000")
    headers = fake.calls[0]["headers"]
    assert {k: headers.get(k) for k in ("x-loci-client", "x-loci-session", "x-loci-task-class")} == {
        "x-loci-client": "loci-mcp", "x-loci-session": "rjmendez/loci@feat/headers", "x-loci-task-class": "review"}


def test_a_chat_call_outside_a_repo_without_a_role_sends_only_the_client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    lc.call_litellm_proxy("medium-tier", [{"role": "user", "content": "p"}], base_url="http://proxy:4000")
    headers = fake.calls[0]["headers"]
    assert sorted(k for k in headers if k.startswith("x-loci-")) == ["x-loci-client"]


def test_an_embeddings_call_sends_client_and_session(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "r", "https://github.com/rjmendez/loci.git", "feat/e")
    monkeypatch.chdir(repo)
    fake = FakeOpenAI(monkeypatch, embed_reply([[0.5]]))
    assert lc.create_embeddings("embed", ["x"], base_url="http://proxy:4000") == [[0.5]]
    headers = fake.calls[0]["headers"]
    assert (headers["x-loci-client"], headers["x-loci-session"]) == ("loci-mcp", "rjmendez/loci@feat/e")


def test_explicit_caller_headers_still_win_over_routing_headers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake = FakeOpenAI(monkeypatch, embed_reply([[0.5]]))
    lc.create_embeddings("embed", ["x"], base_url="http://proxy:4000", headers={"x-loci-client": "special"})
    assert fake.calls[0]["headers"]["x-loci-client"] == "special"


def _tools():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import litellm_tools

    class FakeServer:
        def __init__(self):
            self.tools = {}

        def tool(self):
            return lambda fn: self.tools.setdefault(fn.__name__, fn)

    server = FakeServer()
    litellm_tools.register(server)
    return server.tools


def test_the_litellm_call_tool_forwards_session_role_and_client(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCI_TIER_MODEL_MAP", json.dumps({"medium": ["medium-tier"]}))
    monkeypatch.setattr(lc, "LITELLM_PROXY_URL", "http://proxy:4000")
    fake = FakeOpenAI(monkeypatch, chat_reply("answer"))
    out = json.loads(_tools()["litellm_call"](
        model="medium-tier", messages=[{"role": "user", "content": "p"}], tier="medium",
        task_class="review", session="rjmendez/bma360dx-firmware@zynq/feat", client="bma-offload"))
    assert out["content"] == "answer"
    headers = fake.calls[0]["headers"]
    assert {k: headers.get(k) for k in ("x-loci-client", "x-loci-session", "x-loci-task-class")} == {
        "x-loci-client": "bma-offload", "x-loci-session": "rjmendez/bma360dx-firmware@zynq/feat",
        "x-loci-task-class": "review"}


def test_the_litellm_call_tool_without_them_sends_the_server_defaults(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCI_TIER_MODEL_MAP", json.dumps({"medium": ["medium-tier"]}))
    monkeypatch.setattr(lc, "LITELLM_PROXY_URL", "http://proxy:4000")
    fake = FakeOpenAI(monkeypatch, chat_reply("answer"))
    json.loads(_tools()["litellm_call"](model="medium-tier", messages=[{"role": "user", "content": "p"}]))
    headers = fake.calls[0]["headers"]
    assert {k: v for k, v in headers.items() if k.startswith("x-loci-")} == {"x-loci-client": "loci-mcp"}


# --- review fixes ------------------------------------------------------------------------------

def test_a_deleted_working_directory_gives_no_session_and_the_call_still_goes_out(tmp_path, monkeypatch):
    seen = []

    def gone():
        seen.append("getcwd")
        raise FileNotFoundError(2, "No such file or directory")

    monkeypatch.setattr(lc.os, "getcwd", gone)
    assert (lc.git_session(), lc.cwd_session()) == ("", "")
    fake = FakeOpenAI(monkeypatch, chat_reply("hi"))
    assert lc.call_litellm_proxy("m", [{"role": "user", "content": "p"}], base_url="http://proxy:4000").content == "hi"
    assert sorted(k for k in fake.calls[0]["headers"] if k.startswith("x-loci-")) == ["x-loci-client"]
    assert seen == ["getcwd"] * 3


def test_with_cwd_derivation_off_no_session_is_derived(tmp_path, monkeypatch):
    repo = git_repo(tmp_path / "r", "https://github.com/rjmendez/loci.git", "feat/x")
    monkeypatch.chdir(repo)
    monkeypatch.setattr(lc, "SESSION_FROM_CWD", False)
    assert lc.routing_headers(task_class="build") == {"x-loci-client": "loci-mcp", "x-loci-task-class": "build"}
    monkeypatch.setenv("LOCI_SESSION", "rjmendez/loci@feat/y")
    assert lc.routing_headers()["x-loci-session"] == "rjmendez/loci@feat/y"   # an explicit session still goes out


_SERVER_PROBE = """
import importlib.util, sys
spec = importlib.util.spec_from_file_location("loci_hermetic", sys.argv[1] + "/testsupport/loci_hermetic.py")
h = importlib.util.module_from_spec(spec); sys.modules["loci_hermetic"] = h; spec.loader.exec_module(h); h.install()
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/mcp"]
from loci import litellm_client as lc
before = lc.SESSION_FROM_CWD
if sys.argv[2] == "server":
    import server  # noqa: F401
print(before, lc.SESSION_FROM_CWD)
"""


@pytest.mark.parametrize("imports, expected", [("server", "True False"), ("library", "True True")])
def test_importing_the_mcp_server_turns_cwd_derivation_off(imports, expected):
    root = str(Path(__file__).resolve().parents[2])
    env = {k: v for k, v in os.environ.items() if k != "LOCI_TESTS_LIVE"}
    proc = subprocess.run([sys.executable, "-c", _SERVER_PROBE, root, imports], capture_output=True, text=True,
                          timeout=300, env=env)
    assert (proc.returncode, proc.stdout.strip().splitlines()[-1]) == (0, expected), proc.stderr[-2000:]


@pytest.mark.parametrize("remote, branch, expected", [
    ("https://github.com/RJMendez/Loci.git", "Feat/Mixed", "rjmendez/loci@Feat/Mixed"),
    ("https://gitlab.com/group/sub/repo.git", "main", "group/sub/repo@main"),
    ("git@gitlab.com:group/sub/repo.git", "dev", "group/sub/repo@dev"),
])
def test_the_whole_repo_path_is_kept_and_owner_repo_is_case_folded(tmp_path, remote, branch, expected):
    assert lc.git_session(str(git_repo(tmp_path / "r", remote, branch))) == expected


@pytest.mark.parametrize("remote", ["/srv/git/repo.git", "C:/srv/repo.git", "file:///srv/git/repo.git", "../repo"])
def test_a_local_path_remote_has_no_session(tmp_path, remote):
    assert lc.git_session(str(git_repo(tmp_path / "r", remote, "main"))) == ""


def test_an_explicit_or_env_session_has_its_owner_repo_case_folded(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert lc.routing_headers(session="RJMendez/Loci@Feat/X")["x-loci-session"] == "rjmendez/loci@Feat/X"
    monkeypatch.setenv("LOCI_SESSION", "RJMendez/BMA@zynq/A")
    assert lc.routing_headers()["x-loci-session"] == "rjmendez/bma@zynq/A"


_INTERNAL_PROBE = """
import importlib.util, json, sys
spec = importlib.util.spec_from_file_location("loci_hermetic", sys.argv[1] + "/testsupport/loci_hermetic.py")
h = importlib.util.module_from_spec(spec); sys.modules["loci_hermetic"] = h; spec.loader.exec_module(h); h.install()
sys.path[:0] = [sys.argv[1], sys.argv[1] + "/mcp"]
from loci import litellm_client as lc
if sys.argv[2] != "library":
    __import__(sys.argv[2])
print(json.dumps(lc.routing_headers(), sort_keys=True))
"""


@pytest.mark.parametrize("imports, expected", [
    ("llm_gateway", {"x-loci-client": "loci-mcp"}),      # Loci's own calls: its cwd is the deploy checkout
    ("teacher", {"x-loci-client": "loci-mcp"}),
    ("library", {"x-loci-client": "loci-mcp", "x-loci-session": "rjmendez/loci@feat/deploy"}),   # a CLI client
])
def test_loci_internal_callers_send_no_session_from_their_cwd(tmp_path, imports, expected):
    repo = git_repo(tmp_path / "deploy", "https://github.com/rjmendez/loci.git", "feat/deploy")
    root = str(Path(__file__).resolve().parents[2])
    env = {k: v for k, v in os.environ.items() if k != "LOCI_TESTS_LIVE"}
    proc = subprocess.run([sys.executable, "-c", _INTERNAL_PROBE, root, imports], capture_output=True, text=True,
                          timeout=300, env=env, cwd=str(repo))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == expected


@pytest.mark.parametrize("url, expected", [
    ("ftp://github.com/rjmendez/loci.git", ""),
    ("file://server/rjmendez/loci.git", ""),
    ("rsync://github.com/rjmendez/loci.git", ""),
    ("https://github.com/rjmendez/loci.git", "rjmendez/loci"),
    ("http://git.local/rjmendez/loci.git", "rjmendez/loci"),
    ("ssh://git@github.com/rjmendez/loci.git", "rjmendez/loci"),
    ("git://github.com/rjmendez/loci.git", "rjmendez/loci"),
])
def test_only_hosted_git_schemes_name_a_repo(url, expected):
    assert lc.remote_repo(url) == expected


@pytest.mark.parametrize("url, expected", [
    ("git@host:/abs/path.git", ""),                       # an absolute path on the host: not owner/repo
    ("github-work:owner/repo.git", ""),                   # an ssh alias without user@: not recognised
    ("git@github-work:Owner/Repo.git", "owner/repo"),     # the twin: user@alias:owner/repo
])
def test_scp_remotes_need_user_at_host_and_a_relative_path(url, expected):
    assert lc.remote_repo(url) == expected
