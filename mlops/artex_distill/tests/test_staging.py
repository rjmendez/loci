"""staging.py on real files in a temporary folder. Creating a symbolic link needs a right Windows users often lack, so
those tests skip there and run on Linux (CI). The folder is changed during a check by wrapping staging's own open
and hash helpers: the wrapper does the change, then calls the real helper.

Proving mutations (each run on its own, each turned the named test red, each reverted):
  test_a_stub_under_the_name_of_the_original_is_refused      size check off; hash check off.
  test_a_file_replaced_while_another_is_hashed_is_refused    no second listing.
  test_a_file_swapped_for_a_link_before_it_is_opened_is_refused
                                                             (covered with the ordinary-file swap below)
  test_containment_is_decided_by_identity_not_path_text      path-text containment (Windows).
  test_the_manifest_is_read_once_and_its_hash_is_of_what_was_parsed
                                                             manifest hashed from disk again.
  test_the_report_never_overwrites_an_input                  input check off; staged-folder check off.
  test_a_path_named_twice_is_listed_once                     --path not canonical before dedup; listed name not
                                                             looked up (case, 8.3).
  test_a_file_swapped_before_it_is_opened_is_never_hashed    handle identity not compared with the listing.
  test_a_hard_link_added_during_the_check_is_refused         link count not compared in the second listing.
  test_the_snapshot_holds_the_bytes_that_were_checked        hashed bytes not written to the snapshot.
  test_a_file_written_while_it_is_read_leaves_no_snapshot    refused snapshot kept.
  test_the_snapshot_is_a_new_read_only_folder                not made read-only; an existing folder reused; inside
                                                             the staged folder allowed.
  test_a_snapshot_that_stays_writable_is_refused             mode check after chmod off.
  test_a_short_write_is_completed_and_no_progress_refuses    write result ignored; zero progress accepted; copy
                                                             error not caught.
  test_the_snapshot_comes_from_the_reads_that_were_hashed    snapshot copied by opening the source again.
  test_a_snapshot_that_cannot_be_read_back_is_refused        walk errors ignored in the read-only check.
  test_an_early_exit_leaves_no_snapshot                      no cleanup on an early exit.
  test_the_report_is_always_a_new_file                       report opened with truncation; existing --report not
                                                             refused up front.
  test_missing_and_unlisted_files_are_refused                unlisted off; missing off; a folder taken as the file.
  test_a_hard_link_to_a_file_outside_is_refused              st_nlink compared with 1 only inside; check off.
  test_hard_links_inside_the_folder_are_fine                 every st_nlink > 1 refused.
  test_a_link_that_leaves_the_folder_is_refused_and_not_read link check off; links to folders entered; a refused
                                                             link opened and hashed.
  test_a_link_that_stays_inside_is_checked_like_a_file       every link refused.
  test_a_bad_manifest_line_is_an_error                       each condition of ``load`` dropped.
  test_every_goal_names_a_listed_file                        prefix ignored; a goal without file accepted.
  test_cli_writes_a_manifest_and_refuses_a_wrong_folder      exit 0 when refused; manifest overwritten.
"""
import hashlib
import json
import os

from pathlib import Path

import pytest

from mlops.artex_distill import cli, staging as S
from mlops.artex_distill.errors import ArtexDistillError


def sha(b):
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def staged(tmp_path):
    """(source folder, staging folder, manifest rows by path) that agree."""
    for top in ("src", "stage"):
        (tmp_path / top / "fw").mkdir(parents=True)
        (tmp_path / top / "fw" / "app.img").write_bytes(b"ORIGINAL" * 4000)
        (tmp_path / top / "notes.md").write_bytes(b"hi\n")
    return tmp_path / "src", tmp_path / "stage", {r["path"]: r for r in S.build(tmp_path / "src", "repo@abc")}


def link(target, at, folder=False):
    try:
        os.symlink(target, at, target_is_directory=folder)
    except OSError as e:
        pytest.skip(f"no right to create a symbolic link: {e.strerror}")


def test_manifest_is_taken_from_the_source(staged):
    src, _, rows = staged
    assert list(rows.values()) == [
        {"path": "fw/app.img", "sha256": sha(b"ORIGINAL" * 4000), "size": 32000, "source": "repo@abc"},
        {"path": "notes.md", "sha256": sha(b"hi\n"), "size": 3, "source": "repo@abc"}]
    assert [r["path"] for r in S.build(src, "x", ["notes.md"])] == ["notes.md"]
    for bad in ("../stage/notes.md", "gone.md", "fw"):
        with pytest.raises(ArtexDistillError, match="not a file inside the source folder"):
            S.build(src, "x", [bad])
    with pytest.raises(ArtexDistillError, match="--source must say where"):
        S.build(src, " ")


def test_a_stub_under_the_name_of_the_original_is_refused(staged):
    """The incident: a 10 KB stub was staged where the 148 MB original of the same name belonged."""
    _, stage, rows = staged
    assert S.check(stage, rows) == []
    (stage / "fw" / "app.img").write_bytes(b"stub")
    assert S.check(stage, rows) == [{"problem": "size", "path": "fw/app.img", "want": 32000, "got": 4}]
    (stage / "fw" / "app.img").write_bytes(b"0RIGINAL" + b"ORIGINAL" * 3999)          # same size, one byte differs
    assert S.check(stage, rows) == [{"problem": "hash", "path": "fw/app.img"}]


def test_missing_and_unlisted_files_are_refused(staged):
    _, stage, rows = staged
    (stage / "notes.md").rename(stage / "fw" / "extra.md")
    assert S.check(stage, rows) == [{"problem": "unlisted", "path": "fw/extra.md"},
                                    {"problem": "missing", "path": "notes.md"}]
    (stage / "notes.md").mkdir()                                              # a folder is not the file
    assert S.check(stage, rows)[1] == {"problem": "not_a_file", "path": "notes.md"}


def test_a_hard_link_to_a_file_outside_is_refused(staged):
    """The incident: one hard link outside the folder stopped ARTEX from starting."""
    src, stage, rows = staged
    (stage / "notes.md").unlink()
    os.link(src / "notes.md", stage / "notes.md")
    assert S.check(stage, rows) == [{"problem": "hard_link_outside", "path": "notes.md", "names": 2, "inside": 1}]


def test_hard_links_inside_the_folder_are_fine(staged):
    _, stage, rows = staged
    os.link(stage / "notes.md", stage / "copy.md")
    assert S.check(stage, {**rows, "copy.md": dict(rows["notes.md"], path="copy.md")}) == []


def opened(monkeypatch):
    """Records every file staging.py opens, and opens it."""
    seen, real = [], S._open
    monkeypatch.setattr(S, "_open", lambda path, follow=False: seen.append(Path(path).name) or real(path, follow))
    return seen


def test_a_link_that_leaves_the_folder_is_refused_and_not_read(staged, monkeypatch):
    src, stage, rows = staged
    (stage / "notes.md").unlink()
    link(src / "notes.md", stage / "notes.md")
    seen = opened(monkeypatch)
    assert S.check(stage, rows) == [{"problem": "link_leaves_folder", "path": "notes.md"}]
    assert seen == ["app.img"]                                  # the file inside is read, the one outside never
    link(src / "fw", stage / "more", folder=True)
    assert S.check(stage, rows) == [
        {"problem": "link_leaves_folder", "path": "more"}, {"problem": "unlisted", "path": "more"},      # not entered
        {"problem": "link_leaves_folder", "path": "notes.md"}]


def test_a_link_that_stays_inside_is_checked_like_a_file(staged):
    _, stage, rows = staged
    link("notes.md", stage / "again.md")
    listed = {**rows, "again.md": dict(rows["notes.md"], path="again.md")}
    assert S.check(stage, listed) == []
    listed["again.md"] = dict(listed["again.md"], size=4)
    assert S.check(stage, listed) == [{"problem": "size", "path": "again.md", "want": 4, "got": 3}]


@pytest.mark.parametrize("change, match", [
    ({"path": "../x"}, "line 2 needs"), ({"path": "/x"}, "line 2 needs"), ({"size": -1}, "line 2 needs"),
    ({"size": "3"}, "line 2 needs"), ({"sha256": "ab"}, "line 2 needs"), ({"source": ""}, "line 2 needs"),
    ({"note": "x"}, "line 2 needs"), ({"path": "fw/app.img"}, "line 2 repeats a path")])
def test_a_bad_manifest_line_is_an_error(staged, tmp_path, change, match):
    rows, m = list(staged[2].values()), tmp_path / "m.jsonl"
    m.write_bytes(S.dump(rows))
    assert S.load(m) == staged[2]
    m.write_bytes(S.dump([rows[0], {**rows[1], **change}]))
    with pytest.raises(ArtexDistillError, match=match):
        S.load(m)


def test_an_empty_or_absent_manifest_is_an_error(tmp_path):
    (tmp_path / "m").write_bytes(b"\n")
    with pytest.raises(ArtexDistillError, match="it lists no file"):
        S.load(tmp_path / "m")
    with pytest.raises(ArtexDistillError, match=r"cannot read \(FileNotFoundError\)"):
        S.load(tmp_path / "none")


def test_every_goal_names_a_listed_file(staged, tmp_path):
    slate = tmp_path / "s.txt"
    line = "{} | Who? | Path: {} | Acceptance: Quote it.\n"
    slate.write_text(line.format("G1", "app.img:0x40") + line.format("G2", "gone.img:0x40") + line.format("G3", "pad"),
                     encoding="utf-8")
    assert S.check_goals(slate, staged[2], "fw") == (3, [
        {"problem": "goal_file_not_listed", "path": "gone.img", "gid": "G2"},
        {"problem": "goal_names_no_file", "path": "", "gid": "G3"}])
    assert S.check_goals(slate, staged[2])[1][0] == {"problem": "goal_file_not_listed", "path": "app.img", "gid": "G1"}
    slate.write_text("no goal here\n", encoding="utf-8")
    assert S.check_goals(slate, staged[2]) == (0, [{"problem": "no_goals", "path": "s.txt"}])


def test_cli_writes_a_manifest_and_refuses_a_wrong_folder(staged, tmp_path, capsys):
    src, stage, _ = staged
    m = tmp_path / "m.jsonl"
    make = ["stage-manifest", "--from", str(src), "--source", "repo@abc", "--out", str(m)]
    assert cli.main(make) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"schema": "artex-stage-manifest/v1", "files": 2, "bytes": 32003,
                   "manifest_sha256": sha(m.read_bytes())}
    assert cli.main(make) == 2                                                          # never overwritten
    assert "cannot write a new m.jsonl" in capsys.readouterr().err
    slate = tmp_path / "s.txt"
    slate.write_text("G1 | Who? | Path: notes.md:hi | Acceptance: Quote it.\n", encoding="utf-8")
    look = ["stage-check", "--staged", str(stage), "--manifest", str(m), "--slate", str(slate)]
    assert cli.main(look) == 0
    assert json.loads(capsys.readouterr().out) == {
        "schema": "artex-stage-check/v1", "accepted": True, "files": 2, "goals": 1,
        "manifest_sha256": sha(m.read_bytes()), "problems": {}, "report_written": False}
    (stage / "fw" / "app.img").write_bytes(b"stub")
    assert cli.main(look) == 1
    text = capsys.readouterr().out
    assert (json.loads(text)["accepted"], json.loads(text)["problems"], json.loads(text)["report_written"]) == (
        False, {"size": 1}, True)
    assert "app.img" not in text and "problems.jsonl" not in text                       # counts only
    assert json.loads((tmp_path / "m.jsonl.problems.1.jsonl").read_text(encoding="utf-8")) == {
        "problem": "size", "path": "fw/app.img", "want": 32000, "got": 4}
    assert cli.main(look) == 1                                   # a second report is a new file too
    assert json.loads((tmp_path / "m.jsonl.problems.2.jsonl").read_text(encoding="utf-8"))["problem"] == "size"


def test_a_file_replaced_while_another_is_hashed_is_refused(staged, monkeypatch):
    """A file already checked is swapped for another of the same size while the next one is hashed."""
    _, stage, rows = staged
    real = S._hash_fd

    def swap_then_hash(fd, out=None):
        if not swapped:
            (stage / "new.img").write_bytes(b"0RIGINAL" + b"ORIGINAL" * 3999)
            os.replace(stage / "new.img", stage / "fw" / "app.img")
            swapped.append(1)
        return real(fd, out)
    swapped = []
    assert S.check(stage, rows) == []                           # nothing swapped: accepted
    monkeypatch.setattr(S, "_hash_fd", lambda fd, out=None: swap_then_hash(fd) if os.fstat(fd).st_size == 3
                        else real(fd, out))
    assert S.check(stage, rows) == [{"problem": "changed_during_check", "path": "fw/app.img"}]


def test_a_file_swapped_for_a_link_before_it_is_opened_is_refused(staged, tmp_path, monkeypatch):
    src, stage, rows = staged
    real = S._open

    def swap_then_open(path, follow=False):
        if Path(path).name == "notes.md":
            (stage / "notes.md").unlink()
            link(src / "notes.md", stage / "notes.md")
        return real(path, follow)
    hashed, real_hash = [], S._hash_fd
    monkeypatch.setattr(S, "_open", swap_then_open)
    monkeypatch.setattr(S, "_hash_fd", lambda fd, out=None: hashed.append(S._identity(os.fstat(fd))) or
                        real_hash(fd, out))
    assert S.check(stage, rows) == [{"problem": "changed_during_check", "path": "notes.md"}]
    # what the link leads to is never read; the file inside is
    assert hashed == [S._identity(os.stat(stage / "fw" / "app.img"))]


def test_containment_is_decided_by_identity_not_path_text(tmp_path):
    """Windows compares path text without regard to case: the Kelvin sign folds to K. Two folders, one name to it."""
    (tmp_path / "K").mkdir()
    (tmp_path / "\u212a").mkdir()
    (tmp_path / "\u212a" / "f").write_bytes(b"x")
    (tmp_path / "K" / "f").write_bytes(b"x")
    root_id = S._identity(os.stat(tmp_path / "K"))
    assert S.inside(tmp_path / "K" / "f", root_id) is True
    assert S.inside(tmp_path / "\u212a" / "f", root_id) is False


def test_the_manifest_is_read_once_and_its_hash_is_of_what_was_parsed(staged, tmp_path, monkeypatch, capsys):
    _, stage, rows = staged
    m = tmp_path / "m.jsonl"
    m.write_bytes(S.dump(rows.values()))
    first, real = m.read_bytes(), S.check

    def check_then_replace(folder, manifest, snapshot=None):
        m.write_bytes(S.dump([dict(r, size=1) for r in rows.values()]))
        return real(folder, manifest, snapshot)
    monkeypatch.setattr(S, "check", check_then_replace)
    assert cli.main(["stage-check", "--staged", str(stage), "--manifest", str(m)]) == 0
    assert json.loads(capsys.readouterr().out)["manifest_sha256"] == sha(first)


@pytest.mark.parametrize("where", ["manifest", "staged"])
def test_the_report_never_overwrites_an_input(staged, tmp_path, capsys, where):
    _, stage, rows = staged
    m = tmp_path / "m.jsonl"
    m.write_bytes(S.dump(rows.values()))
    (stage / "notes.md").write_bytes(b"no\n")
    report = {"manifest": m, "staged": stage / "report.jsonl"}[where]
    args = ["stage-check", "--staged", str(stage), "--manifest", str(m)]
    assert cli.main([*args, "--report", str(report)]) == 2
    assert capsys.readouterr().err.startswith("artex_distill: stage-check: --report ")
    assert m.read_bytes() == S.dump(rows.values()) and not (stage / "report.jsonl").exists()
    assert cli.main([*args, "--report", str(tmp_path / "r.jsonl")]) == 1                 # anywhere else: written
    assert json.loads((tmp_path / "r.jsonl").read_text(encoding="utf-8"))["problem"] == "hash"


def test_a_path_named_twice_is_listed_once(staged):
    src = staged[0]
    names = ["notes.md", "./notes.md"] + (["NOTES.MD"] if (src / "NOTES.MD").exists() else [])   # folds case: Windows
    assert [r["path"] for r in S.build(src, "x", names)] == ["notes.md"]
    assert [r["path"] for r in S.build(src, "x", ["fw/app.img", "notes.md"])] == ["fw/app.img", "notes.md"]


def test_a_file_swapped_before_it_is_opened_is_never_hashed(staged, monkeypatch):
    """An ordinary file of another identity takes the name between the listing and the open."""
    _, stage, rows = staged
    real_open, real_hash, hashed = S._open, S._hash_fd, []

    def swap_then_open(path, follow=False):
        if Path(path).name == "notes.md":
            (stage / "other").write_bytes(b"hi\n")
            os.replace(stage / "other", stage / "notes.md")
        return real_open(path, follow)
    monkeypatch.setattr(S, "_hash_fd", lambda fd, out=None: hashed.append(S._identity(os.fstat(fd))) or
                        real_hash(fd, out))
    assert S.check(stage, rows) == [] and len(hashed) == 2                    # positive twin: both hashed
    hashed.clear()
    monkeypatch.setattr(S, "_open", swap_then_open)
    assert S.check(stage, rows) == [{"problem": "changed_during_check", "path": "notes.md"}]
    assert hashed == [S._identity(os.stat(stage / "fw" / "app.img"))]          # the substitute never was


def test_a_hard_link_added_during_the_check_is_refused(staged, monkeypatch):
    src, stage, rows = staged
    real = S._hash_fd

    def link_then_hash(fd, out=None):
        if not os.path.exists(src / "extra"):
            os.link(stage / "notes.md", src / "extra")
        return real(fd, out)
    monkeypatch.setattr(S, "_hash_fd", link_then_hash)
    assert S.check(stage, rows) == [{"problem": "changed_during_check", "path": "notes.md"}]


def _rewrite_in_place(path, data):
    """Same length, and the old time put back: nothing the folder listing shows changes."""
    st = os.stat(path)
    with open(path, "r+b") as f:
        f.write(data)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))


def check_with_snapshot(stage, tmp_path, rows, *more):
    m = tmp_path / "m.jsonl"
    m.write_bytes(S.dump(rows.values()))
    return cli.main(["stage-check", "--staged", str(stage), "--manifest", str(m), *more])


def test_the_snapshot_holds_the_bytes_that_were_checked(staged, tmp_path, monkeypatch, capsys):
    """fw/app.img is rewritten in place once the check has read the folder, keeping size and time. ARTEX gets the
    snapshot, which holds what was checked."""
    _, stage, rows = staged
    real, calls = S._snapshot, []

    def list_then_rewrite(root):
        got = real(root)
        calls.append(1)
        if len(calls) == 2:                       # the final listing is done: the check is over
            _rewrite_in_place(stage / "fw" / "app.img", b"EVIL")
        return got
    monkeypatch.setattr(S, "_snapshot", list_then_rewrite)
    snap = tmp_path / "snap"
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(snap)) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["accepted"], out["snapshot_written"]) == (True, True)
    assert (stage / "fw" / "app.img").read_bytes()[:4] == b"EVIL"
    assert {n: sha((snap / n).read_bytes()) for n in rows} == {n: r["sha256"] for n, r in rows.items()}
    assert sorted(p.relative_to(snap).as_posix() for p in snap.rglob("*") if p.is_file()) == sorted(rows)
    for d, _, fs in os.walk(snap):                             # let pytest clean up
        os.chmod(d, 0o755)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o644)


def test_a_file_written_while_it_is_read_leaves_no_snapshot(staged, tmp_path, monkeypatch, capsys):
    _, stage, rows = staged
    rows = dict(rows)
    big = b"A" * (S.CHUNK + 10)
    (stage / "fw" / "app.img").write_bytes(big)
    rows["fw/app.img"] = dict(rows["fw/app.img"], size=len(big), sha256=sha(big))
    real, reads = S._read, []

    def write_between_reads(fd):
        if reads:
            _rewrite_in_place(stage / "fw" / "app.img", b"B" * (S.CHUNK + 10))
        reads.append(1)
        return real(fd)
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(tmp_path / "ok")) == 0   # positive twin
    capsys.readouterr()
    monkeypatch.setattr(S, "_read", write_between_reads)
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(tmp_path / "snap")) == 1
    assert (json.loads(capsys.readouterr().out)["snapshot_written"], (tmp_path / "snap").exists()) == (False, False)


def test_the_snapshot_is_a_new_read_only_folder(staged, tmp_path, capsys):
    _, stage, rows = staged
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "keep").write_bytes(b"k")
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(taken)) == 2
    assert capsys.readouterr().err.startswith("artex_distill: stage-check: --snapshot must be a new folder")
    assert [p.name for p in taken.iterdir()] == ["keep"]
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(stage / "snap")) == 2
    assert "--snapshot must be outside the staging folder" in capsys.readouterr().err
    snap = tmp_path / "snap"
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(snap)) == 0
    files = [p for p in snap.rglob("*") if p.is_file()]
    assert len(files) == 2 and all(p.stat().st_mode & 0o222 == 0 for p in files)       # nobody may write a file
    if getattr(os, "geteuid", lambda: 1)() != 0:              # root writes anyway
        with pytest.raises(PermissionError):
            open(files[0], "r+b")
    if os.name == "posix":                                     # Windows has no write bit on a folder
        assert all(d.stat().st_mode & 0o222 == 0 for d in [snap, *(p for p in snap.rglob("*") if p.is_dir())])
    assert S._is_read_only(snap) is True
    for d, _, fs in os.walk(snap):                             # let pytest clean up
        os.chmod(d, 0o755)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o644)


def test_a_snapshot_that_stays_writable_is_refused(staged, tmp_path, monkeypatch, capsys):
    """A file system that ignores modes (a Windows drive seen from WSL) cannot protect the snapshot."""
    _, stage, rows = staged
    monkeypatch.setattr(S, "_read_only", lambda root: None)                  # what such a file system does
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(tmp_path / "snap")) == 1
    out = json.loads(capsys.readouterr().out)
    assert (out["accepted"], out["problems"], out["snapshot_written"]) == (False, {"snapshot_not_read_only": 1}, False)
    assert not (tmp_path / "snap").exists()


def test_a_short_write_is_completed_and_no_progress_refuses(staged, tmp_path, monkeypatch, capsys):
    _, stage, rows = staged
    monkeypatch.setattr(S, "_write", lambda fd, data: os.write(fd, bytes(data[:2])))     # two bytes at a time
    snap = tmp_path / "snap"
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(snap)) == 0
    capsys.readouterr()
    assert {n: sha((snap / n).read_bytes()) for n in rows} == {n: r["sha256"] for n, r in rows.items()}
    _writable(snap)
    monkeypatch.setattr(S, "_write", lambda fd, data: 0)                                 # no progress
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(tmp_path / "s2")) == 1
    out = json.loads(capsys.readouterr().out)
    assert (out["problems"], out["snapshot_written"]) == ({"snapshot_write_failed": 2}, False)
    assert not (tmp_path / "s2").exists()


def test_the_snapshot_comes_from_the_reads_that_were_hashed(staged, tmp_path, monkeypatch, capsys):
    """notes.md changes right after its one read, keeping size and time: a copy made by opening it again would
    hold the new bytes."""
    _, stage, rows = staged
    real = S._read

    def read_then_change(fd):
        block = real(fd)
        if block == b"hi\n":
            _rewrite_in_place(stage / "notes.md", b"HI\n")
        return block
    monkeypatch.setattr(S, "_read", read_then_change)
    snap = tmp_path / "snap"
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(snap)) == 0
    capsys.readouterr()
    assert ((stage / "notes.md").read_bytes(), (snap / "notes.md").read_bytes()) == (b"HI\n", b"hi\n")
    _writable(snap)


def test_a_snapshot_that_cannot_be_read_back_is_refused(staged, tmp_path, monkeypatch, capsys):
    _, stage, rows = staged
    snap, real_scandir, real_check = tmp_path / "snap", os.scandir, S._is_read_only

    def unreadable(path="."):
        if Path(path) == snap.resolve() / "fw":
            raise PermissionError(13, "denied", str(path))
        return real_scandir(path)

    def check_unreadable(root):
        monkeypatch.setattr(os, "scandir", unreadable)
        try:
            return real_check(root)
        finally:
            monkeypatch.setattr(os, "scandir", real_scandir)
    monkeypatch.setattr(S, "_is_read_only", check_unreadable)
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(snap)) == 1
    assert json.loads(capsys.readouterr().out)["problems"] == {"snapshot_not_read_only": 1}
    assert not snap.exists()


def test_an_early_exit_leaves_no_snapshot(staged, tmp_path, capsys):
    _, stage, rows = staged
    snap = tmp_path / "snap"
    assert check_with_snapshot(stage, tmp_path, rows, "--snapshot", str(snap), "--slate", str(tmp_path / "none")) == 2
    assert "artex_distill: " in capsys.readouterr().err
    assert not snap.exists()


def _writable(root):
    """Let pytest remove a read-only snapshot."""
    for d, _, fs in os.walk(root):
        os.chmod(d, 0o755)
        for f in fs:
            os.chmod(os.path.join(d, f), 0o644)


def test_the_report_is_always_a_new_file(staged, tmp_path, capsys):
    _, stage, rows = staged
    m = tmp_path / "m.jsonl"
    m.write_bytes(S.dump(rows.values()))
    other = tmp_path / "other.jsonl"
    other.write_bytes(b"keep")
    args = ["stage-check", "--staged", str(stage), "--manifest", str(m), "--report"]
    assert cli.main([*args, str(other)]) == 2                    # refused before the check, even for a good folder
    assert cli.main([*args, str(tmp_path / "new.jsonl")]) == 0   # positive twin
    (stage / "notes.md").write_bytes(b"no\n")
    assert cli.main([*args, str(other)]) == 2
    assert other.read_bytes() == b"keep"
    with pytest.raises(ArtexDistillError, match="--report must be a new file"):
        S._write_new(other, m, b"x")                           # exclusive create, even if the name appears late
    assert other.read_bytes() == b"keep"
