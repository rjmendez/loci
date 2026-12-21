"""staging.py on real files in a temporary folder. Creating a symbolic link needs a right Windows users often lack, so
those tests skip there and run on Linux (CI).

Proving mutations (each run on its own, each turned the named test red, each reverted):
  test_a_stub_under_the_name_of_the_original_is_refused      size check off; hash check off.
  test_missing_and_unlisted_files_are_refused                unlisted off; missing off; a folder taken as the file.
  test_a_hard_link_to_a_file_outside_is_refused              st_nlink compared with 1 only inside; check off.
  test_hard_links_inside_the_folder_are_fine                 every st_nlink > 1 refused.
  test_a_link_that_leaves_the_folder_is_refused_and_not_read link check off; links to folders entered.
  test_a_link_that_stays_inside_is_checked_like_a_file       every link refused.
  test_a_bad_manifest_line_is_an_error                       each condition of ``load`` dropped.
  test_every_goal_names_a_listed_file                        prefix ignored; a goal without file accepted.
  test_cli_writes_a_manifest_and_refuses_a_wrong_folder      exit 0 when refused; manifest overwritten.
"""
import hashlib
import json
import os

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


def test_a_link_that_leaves_the_folder_is_refused_and_not_read(staged):
    src, stage, rows = staged
    (stage / "notes.md").unlink()
    link(src / "notes.md", stage / "notes.md")
    assert S.check(stage, rows) == [{"problem": "link_leaves_folder", "path": "notes.md"}]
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
        "manifest_sha256": sha(m.read_bytes()), "problems": {}}
    (stage / "fw" / "app.img").write_bytes(b"stub")
    assert cli.main(look) == 1
    text = capsys.readouterr().out
    assert (json.loads(text)["accepted"], json.loads(text)["problems"], json.loads(text)["report"]) == (
        False, {"size": 1}, "m.jsonl.problems.jsonl")
    assert "app.img" not in text                                                        # counts only
    assert json.loads((tmp_path / "m.jsonl.problems.jsonl").read_text(encoding="utf-8")) == {
        "problem": "size", "path": "fw/app.img", "want": 32000, "got": 4}
