"""staging.py on real files in a temporary folder. Creating a symbolic link needs a right Windows users often lack, so
those tests skip there and run on Linux (CI). The folder is changed during a check by wrapping staging's own open
and hash helpers: the wrapper does the change, then calls the real helper.

Proving mutations (each run on its own, each turned the named test red, each reverted):
  test_a_stub_under_the_name_of_the_original_is_refused      size check off; hash check off.
  test_a_file_replaced_while_another_is_hashed_is_refused    no second listing.
  test_a_file_swapped_for_a_link_before_it_is_opened_is_refused
                                                             handle identity not compared with the listing.
  test_containment_is_decided_by_identity_not_path_text      path-text containment (Windows).
  test_the_manifest_is_read_once_and_its_hash_is_of_what_was_parsed
                                                             manifest hashed from disk again.
  test_the_report_never_overwrites_an_input                  input check off; staged-folder check off.
  test_a_path_named_twice_is_listed_once                     --path not canonical before dedup.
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
    assert json.loads((tmp_path / "m.jsonl.problems.jsonl").read_text(encoding="utf-8")) == {
        "problem": "size", "path": "fw/app.img", "want": 32000, "got": 4}


def test_a_file_replaced_while_another_is_hashed_is_refused(staged, monkeypatch):
    """A file already checked is swapped for another of the same size while the next one is hashed."""
    _, stage, rows = staged
    real = S._hash_fd

    def swap_then_hash(fd):
        if not swapped:
            (stage / "new.img").write_bytes(b"0RIGINAL" + b"ORIGINAL" * 3999)
            os.replace(stage / "new.img", stage / "fw" / "app.img")
            swapped.append(1)
        return real(fd)
    swapped = []
    assert S.check(stage, rows) == []                           # nothing swapped: accepted
    monkeypatch.setattr(S, "_hash_fd", lambda fd: swap_then_hash(fd) if os.fstat(fd).st_size == 3 else real(fd))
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
    monkeypatch.setattr(S, "_hash_fd", lambda fd: hashed.append(S._identity(os.fstat(fd))) or real_hash(fd))
    assert S.check(stage, rows) == [{"problem": "changed_during_check", "path": "notes.md"}]
    # what the link leads to is never read; the file inside is
    assert hashed == [S._identity(os.stat(stage / "fw" / "app.img"))]


def test_containment_is_decided_by_identity_not_path_text(tmp_path):
    """Windows compares path text without regard to case: the Kelvin sign folds to K. Two folders, one name to it."""
    (tmp_path / "K").mkdir()
    try:
        (tmp_path / "\u212a").mkdir()
    except OSError as e:
        pytest.skip(f"this file system refuses the name: {e.strerror}")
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

    def check_then_replace(folder, manifest):
        m.write_bytes(S.dump([dict(r, size=1) for r in rows.values()]))
        return real(folder, manifest)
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
    assert [r["path"] for r in S.build(staged[0], "x", ["notes.md", "./notes.md"])] == ["notes.md"]
