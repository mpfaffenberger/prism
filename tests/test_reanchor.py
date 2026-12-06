"""Moving a finding's line from the last reviewed head to the new one (diff.reanchor), against real git output."""

from __future__ import annotations

from pathlib import Path

from autoreviewer.review.diff import reanchor
from tests.review_fakes import git

OLD = "".join(f"line {n}\n" for n in range(1, 21))


def diff(tmp_path: Path, before: dict[str, str], after: dict[str, str | None]) -> str:
    """`git diff -U0 -M` between two commits of a scratch repository."""
    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q")
    for name, text in before.items():
        (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "before")
    for name, text in after.items():
        if text is None:
            (repo / name).unlink()
        else:
            (repo / name).write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "after")
    return git(repo, "diff", "-U0", "-M", "--no-color", "HEAD~1", "HEAD")


def at(line: int, path: str = "a.py") -> dict[str, object]:
    return {"path": path, "line": line, "title": "t"}


def moved(findings: list[dict[str, object]], text: str) -> list[tuple[object, object, object, object]]:
    return [(f["path"], f["line"], f["was"], f["since"]) for f in reanchor(findings, text)]


def test_lines_shift_past_insertions_and_deletions(tmp_path: Path) -> None:
    lines = OLD.splitlines(keepends=True)
    new = "new 0\n" + "".join(lines[:9]) + "".join(lines[11:])  # one line added on top, lines 10-11 removed
    text = diff(tmp_path, {"a.py": OLD}, {"a.py": new})
    assert moved([at(1), at(9), at(10), at(12), at(20)], text) == [
        ("a.py", 2, "a.py:1", ""),
        ("a.py", 10, "a.py:9", ""),
        ("a.py", 10, "", "changed"),  # its code is gone: anchored just above where it was
        ("a.py", 11, "a.py:12", ""),
        ("a.py", 19, "a.py:20", ""),
    ]


def test_a_rewritten_line_is_marked_changed(tmp_path: Path) -> None:
    text = diff(tmp_path, {"a.py": OLD}, {"a.py": OLD.replace("line 5\n", "five\nand more\n")})
    assert moved([at(4), at(5), at(6)], text) == [
        ("a.py", 4, "", ""),
        ("a.py", 5, "", "changed"),
        ("a.py", 7, "a.py:6", ""),
    ]


def test_renames_deletions_and_untouched_files(tmp_path: Path) -> None:
    text = diff(
        tmp_path,
        {"a.py": OLD, "b.py": OLD + "tail\n", "c.py": "x\n"},
        {"a.py": None, "moved.py": "top\n" + OLD, "b.py": None},
    )
    assert moved([at(3), at(3, "b.py"), at(1, "c.py")], text) == [
        ("moved.py", 4, "a.py:3", ""),
        ("b.py", 3, "", "deleted"),
        ("c.py", 1, "", ""),
    ]


def test_other_fields_are_kept_and_odd_ones_left_alone() -> None:
    finding = {"path": "a.py", "line": "7", "title": "t", "reason": "r"}
    assert reanchor([finding], "") == [{**finding, "was": "", "since": ""}]


def test_file_content_never_reads_as_a_file_header(tmp_path: Path) -> None:
    """A line "++ b/x" added to a file shows as "+++ b/x" in the diff: it must not redirect findings."""
    doc = "".join(f"doc {n}\n" for n in range(1, 6))
    sneaky = doc + "++ b/elsewhere.py\n-- a/core.py\n"
    text = diff(tmp_path, {"docs.md": doc, "core.py": OLD}, {"docs.md": sneaky, "core.py": None})
    assert "+++ b/elsewhere.py" in text
    assert moved([at(2, "docs.md"), at(3, "core.py")], text) == [
        ("docs.md", 2, "", ""),
        ("core.py", 3, "", "deleted"),
    ]
