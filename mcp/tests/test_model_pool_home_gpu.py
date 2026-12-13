"""A pool entry's ``gpu`` is the card the ``warm`` planner budgets the model against. It is not sent with requests:
``/v1`` has no ``main_gpu``, and a lease reload that pinned a card no other caller names would make Ollama reload the
model on the next call.
"""
import sys
from pathlib import Path

import pytest

_MCP_DIR = Path(__file__).resolve().parent.parent
if str(_MCP_DIR) not in sys.path:
    sys.path.insert(0, str(_MCP_DIR))

import model_lease  # noqa: E402
import model_pool as M  # noqa: E402


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    M.clear_cache()
    yield
    M.clear_cache()


def _config(monkeypatch, pool):
    monkeypatch.setattr(M, "_config", lambda: {"models": {"pool": pool}})


POOL = [
    {"name": "spec:Q4_K_M", "roles": ["gen"], "gpu": 1},
    {"name": "home:latest", "roles": ["gen"], "gpu": 0},
    {"name": "free:Q4_K_M", "roles": ["gen"]},
]


class TestSchema:
    @pytest.mark.parametrize("value,expected", [
        (0, 0), (1, 1), ("1", 1), (" 0 ", 0), (7, 7),
    ])
    def test_a_whole_number_is_a_home_card(self, monkeypatch, value, expected):
        _config(monkeypatch, [{"name": "a", "roles": ["gen"], "gpu": value}])
        assert [e.gpu for e in M.entries()] == [expected]

    @pytest.mark.parametrize("value", [-1, True, False, 1.5, "x", "", "-1", None, [1], {"id": 1}])
    def test_anything_else_is_no_pin_and_never_drops_the_entry(self, monkeypatch, value):
        _config(monkeypatch, [{"name": "a", "roles": ["gen"], "gpu": value}])
        assert [(e.name, e.gpu) for e in M.entries()] == [("a", None)]

    def test_an_entry_without_gpu_is_unpinned(self, monkeypatch):
        _config(monkeypatch, [{"name": "a", "roles": ["gen"]}])
        assert [e.gpu for e in M.entries()] == [None]


class TestModelLease:
    @pytest.mark.parametrize("model", ["spec:Q4_K_M", "free:Q4_K_M"])
    def test_a_reload_sends_no_placement_pinned_or_not(self, monkeypatch, model):
        import ollama_admin
        _config(monkeypatch, POOL)
        sent = []
        monkeypatch.setattr(ollama_admin, "http_json", lambda url, body=None, timeout=5.0: (sent.append((url, body)), {})[1])
        assert model_lease.load("http://ollama", model, keep_alive="9m") is True
        assert sent == [("http://ollama/api/generate", {"model": model, "prompt": "", "stream": False, "keep_alive": "9m"})]
