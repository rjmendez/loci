"""scripts/qdrant_backup.py against an in-memory Qdrant: only the HTTP layer and the disk-size call are fake."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "qdrant_backup.py"
NEW = "2026-12-26T01:40:00"


def payload(name):
    return f"snapshot bytes of {name}".encode()


def digest(name):
    return hashlib.sha256(payload(name)).hexdigest()


class Response:
    def __init__(self, result=None, body=b""):
        self.result, self.body = result, body

    def raise_for_status(self):
        pass

    def json(self):
        return {"result": self.result}

    def iter_content(self, _size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeQdrant:
    def __init__(self, points):
        self.points = points
        self.snapshots = {n: [] for n in points}
        self.bad_checksum = set()
        self.down = False

    def add_old_snapshot(self, name, sname):
        self.snapshots[name].append({"name": sname, "creation_time": "2026-12-01T00:00:00", "size": 1})

    def server_names(self, name):
        return [s["name"] for s in self.snapshots[name]]

    def request(self, method, url, headers=None, **kw):
        if self.down:
            raise ConnectionError("qdrant is down")
        parts = url.removeprefix("http://qdrant.test/collections").strip("/").split("/")
        if parts == [""]:
            return Response({"collections": [{"name": n} for n in self.points]})
        name = parts[0]
        if len(parts) == 1:
            return Response({"points_count": self.points[name]})
        if len(parts) == 2 and method == "GET":
            return Response(list(self.snapshots[name]))
        if len(parts) == 2 and method == "POST":
            checksum = "0" * 64 if name in self.bad_checksum else digest(name)
            snap = {"name": f"{name}-2026-12-26.snapshot", "creation_time": NEW,
                    "size": len(payload(name)), "checksum": checksum}
            self.snapshots[name].append(snap)
            return Response(snap)
        if method == "GET":
            return Response(body=payload(name))
        self.snapshots[name] = [s for s in self.snapshots[name] if s["name"] != parts[2]]
        return Response(True)


@pytest.fixture
def job(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("qdrant_backup_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "backends.toml").write_text('[qdrant]\nurl = "http://qdrant.test"\n', encoding="utf-8")
    monkeypatch.setattr(mod, "LOCI", str(tmp_path))
    monkeypatch.setattr(mod, "DEST", str(tmp_path / "dest"))
    monkeypatch.setattr(mod, "HEALTH", str(tmp_path / "health.json"))
    monkeypatch.setattr(mod, "LOG", str(tmp_path / "backup.log"))
    disk = SimpleNamespace(free=500 * 2**30)
    monkeypatch.setattr(mod, "shutil", SimpleNamespace(disk_usage=lambda _path: disk))
    qdrant = FakeQdrant({"hermes_memory": 192129, "ops_logs_agent": 842045, "small": 5})
    monkeypatch.setitem(sys.modules, "requests", SimpleNamespace(request=qdrant.request))

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["qdrant_backup.py", *args])
        return mod.main()

    def health():
        return json.loads((tmp_path / "health.json").read_text(encoding="utf-8"))

    def local(name):
        folder = tmp_path / "dest" / name
        return sorted(p.name for p in folder.glob("*.snapshot")) if folder.exists() else []

    return SimpleNamespace(run=run, health=health, local=local, qdrant=qdrant, disk=disk, root=tmp_path)


def test_required_collection_is_backed_up_above_max_points_and_others_are_not(job):
    assert job.run() == 0
    final = job.root / "dest" / "hermes_memory" / "hermes_memory-2026-12-26.snapshot"
    assert final.read_bytes() == payload("hermes_memory")
    assert Path(f"{final}.sha256").read_text() == f"{digest('hermes_memory')}  {final.name}\n"
    assert json.loads(Path(f"{final}.meta.json").read_text()) == {
        "points_before": 192129, "points_after": 192129,
        "server_size": len(payload("hermes_memory")), "server_checksum": digest("hermes_memory")}
    assert job.local("ops_logs_agent") == []
    health = job.health()
    assert health["ok"] is True
    assert health["backed_up"] == 2
    assert health["errors"] == []
    assert health["skipped_large"] == [{"name": "ops_logs_agent", "points": 842045}]


def test_missing_required_collection_fails_the_run(job):
    del job.qdrant.points["hermes_memory"]
    assert job.run() == 1
    health = job.health()
    assert health["ok"] is False
    assert health["backed_up"] == 1
    assert health["errors"] == [
        {"name": "hermes_memory", "error": "not backed up: missing from Qdrant or over --max-points"}]
    assert job.local("small") == ["small-2026-12-26.snapshot"]


def test_only_fails_for_an_unknown_name_and_passes_for_a_known_one(job):
    assert job.run("--only", "small") == 0
    assert job.health()["backed_up"] == 1
    assert job.run("--only", "nope") == 1
    assert job.health()["errors"] == [
        {"name": "nope", "error": "not backed up: missing from Qdrant or over --max-points"}]


def test_disk_guard_fails_the_run_and_keeps_the_older_server_snapshot(job):
    job.qdrant.add_old_snapshot("hermes_memory", "older.snapshot")
    job.disk.free = 2**30
    assert job.run() == 1
    health = job.health()
    assert health["ok"] is False
    assert health["backed_up"] == 0
    assert [e["name"] for e in health["errors"]] == ["hermes_memory", "small"]
    assert health["errors"][0]["error"].startswith("RuntimeError: disk guard: 1.0 GB free at ")
    assert job.local("hermes_memory") == []
    assert job.qdrant.server_names("hermes_memory") == ["older.snapshot"]


def test_crash_replaces_a_stale_ok_health_file(job):
    assert job.run() == 0
    job.qdrant.down = True
    assert job.run() == 1
    health = job.health()
    assert health["ok"] is False
    assert health["backed_up"] == 0
    assert health["errors"] == [{"name": "*", "error": "ConnectionError: qdrant is down"}]
    assert "qdrant_backup: FAILED ConnectionError: qdrant is down" in (job.root / "backup.log").read_text()


def test_download_that_differs_from_the_server_checksum_is_not_kept(job):
    job.qdrant.bad_checksum.add("hermes_memory")
    assert job.run() == 1
    assert job.health()["errors"] == [{"name": "hermes_memory", "error":
        f"RuntimeError: sha256 mismatch: server 000000000000, downloaded {digest('hermes_memory')[:12]}"}]
    assert list((job.root / "dest" / "hermes_memory").iterdir()) == []
    assert job.local("small") == ["small-2026-12-26.snapshot"]


def seed_old_copies(job):
    folder = job.root / "dest" / "hermes_memory"
    folder.mkdir(parents=True)
    for day in (1, 2, 3, 4):
        (folder / f"hermes_memory-2026-12-0{day}.snapshot").write_bytes(b"old")
    job.qdrant.add_old_snapshot("hermes_memory", "older.snapshot")


def test_keep_existing_deletes_only_what_this_run_made(job):
    seed_old_copies(job)
    assert job.run("--keep-existing") == 0
    assert job.local("hermes_memory") == [f"hermes_memory-2026-12-{d}.snapshot" for d in ("01", "02", "03", "04", "26")]
    assert job.qdrant.server_names("hermes_memory") == ["older.snapshot"]


def test_default_run_keeps_three_local_and_one_server_snapshot(job):
    seed_old_copies(job)
    assert job.run() == 0
    assert job.local("hermes_memory") == [f"hermes_memory-2026-12-{d}.snapshot" for d in ("03", "04", "26")]
    assert job.qdrant.server_names("hermes_memory") == ["hermes_memory-2026-12-26.snapshot"]
