"""Facts about a change, parsed from git's output. Pure functions: no git calls here."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatch

MAX_CHANGED_LINES = 60_000
"""Above this, a PR is too big to review well; we say so instead of guessing."""

SKIPPED_PATTERNS = (
    "*.lock", "*-lock.json", "*-lock.yaml", "go.sum", "*.min.js", "*.min.css", "*.map", "*.snap",
    "vendor/*", "*/vendor/*", "node_modules/*", "*/node_modules/*", "third_party/*", "*/third_party/*",
)  # fmt: skip

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
"""A hunk header: old start, old count, new start, new count (a count left out is 1)."""


@dataclass(frozen=True)
class ChangedPath:
    path: str
    """Path in the head commit (the new name, for renames)."""
    status: str
    """git's status letter: A(dded), M(odified), D(eleted), R(enamed), C(opied), T(ype change)."""
    added: int | None
    removed: int | None
    """None for binary files."""
    old_path: str | None = None
    """The path in the merge-base, for renames and copies."""

    @property
    def base_path(self) -> str | None:
        """Where this file was in the merge-base; None for a file the PR adds."""
        return None if self.status == "A" else self.old_path or self.path

    @property
    def reviewable(self) -> bool:
        lowered = self.path.lower()
        return self.status != "D" and self.added is not None and not any(fnmatch(lowered, p) for p in SKIPPED_PATTERNS)


@dataclass(frozen=True)
class Selection:
    reviewable: list[ChangedPath]
    skipped: list[ChangedPath]
    changed_lines: int


def parse_changes(name_status_z: str, numstat_z: str) -> list[ChangedPath]:
    """Combine `git diff --name-status -z -M` and `git diff --numstat -z -M` output."""
    statuses: dict[str, tuple[str, str | None]] = {}
    fields = iter(name_status_z.split("\0"))
    for status in fields:
        if not status:
            continue
        old = next(fields) if status[0] in "RC" else None  # rename/copy: old path, then new path
        statuses[next(fields)] = (status[0], old)

    counts: dict[str, tuple[int | None, int | None]] = {}
    fields = iter(numstat_z.split("\0"))
    for record in fields:
        if not record:
            continue
        added, removed, path = record.split("\t", 2)
        if not path:  # rename: the old and new paths follow as separate fields
            next(fields)
            path = next(fields)
        counts[path] = (None, None) if added == "-" else (int(added), int(removed))

    return [
        ChangedPath(path, status, *counts.get(path, (None, None)), old_path=old)
        for path, (status, old) in statuses.items()
    ]


def select(changes: list[ChangedPath]) -> Selection:
    reviewable = [c for c in changes if c.reviewable]
    skipped = [c for c in changes if not c.reviewable]
    return Selection(reviewable, skipped, sum((c.added or 0) + (c.removed or 0) for c in reviewable))


def split_git_diff(text: str) -> dict[str, str]:
    """Split a multi-file `git diff` into {new path: hunks}. Deleted and binary files are left out."""
    patches: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line in text.splitlines():
        if line.startswith("diff --git "):
            current = None
        elif current is None and line.startswith("+++ "):
            target = line[4:]
            current = patches.setdefault(target[2:], []) if target.startswith("b/") else None
        elif current is not None:
            current.append(line)
    return {path: "\n".join(lines) for path, lines in patches.items() if lines}


def _new_side_lines(patch: str) -> Iterable[tuple[int | None, str]]:
    """Yield (new-file line number, or None for removed and header lines, raw line) for one file's hunks."""
    line = 0
    for raw in patch.splitlines():
        if match := _HUNK.match(raw):
            line = int(match.group(3))
            yield None, raw
        elif raw.startswith("-"):
            yield None, raw
        elif raw.startswith("\\"):  # "\ No newline at end of file"
            continue
        else:  # added ("+") or context (" ") line: both exist in the new file
            yield line, raw
            line += 1


def commentable_lines(patch: str) -> frozenset[int]:
    """New-file lines GitHub accepts a RIGHT-side review comment on: those shown in the hunks."""
    return frozenset(number for number, _ in _new_side_lines(patch) if number is not None)


def added_lines(patch: str) -> frozenset[int]:
    """New-file line numbers this patch adds: what a PR can be held responsible for."""
    return frozenset(line for line, raw in _new_side_lines(patch) if line and raw.startswith("+"))


def annotate_git_diff(text: str) -> str:
    """Prefix each line that exists in the new file with its line number, so models cite lines exactly."""
    out: list[str] = []
    line, in_hunk = 0, False
    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            in_hunk = False
        elif match := _HUNK.match(raw):
            line, in_hunk = int(match.group(3)), True
        elif in_hunk and raw[:1] in ("+", " "):
            out.append(f"{line:>6} {raw}")
            line += 1
            continue
        out.append(f"       {raw}")
    return "\n".join(out)


@dataclass(frozen=True)
class _Moved:
    path: str | None
    """Where the file is now; None if it was deleted."""
    hunks: tuple[tuple[int, int, int, int], ...]
    """(old start, old count, new start, new count) per hunk, in order."""


def _moves(diff: str) -> dict[str, _Moved]:
    """{old path: where it went} for each file a `git diff -U0 -M` touched. Files it doesn't name didn't change."""
    moved: dict[str, _Moved] = {}
    old: str | None = None
    new: str | None = None
    deleted = in_hunks = False
    hunks: list[tuple[int, int, int, int]] = []

    def flush() -> None:
        if old is not None:
            moved[old] = _Moved(None if deleted else new or old, tuple(hunks))

    for raw in diff.splitlines():
        if raw.startswith("diff --git "):
            flush()
            old, new, deleted, in_hunks, hunks = None, None, False, False, []
        elif match := _HUNK.match(raw):
            a, b, c, d = match.groups()
            hunks.append((int(a), 1 if b is None else int(b), int(c), 1 if d is None else int(d)))
            in_hunks = True
        elif in_hunks:
            continue  # the file's own lines ("+++ b/x" may be content): only its header names files
        elif raw.startswith("rename from "):
            old = raw.removeprefix("rename from ")
        elif raw.startswith("rename to "):
            new = raw.removeprefix("rename to ")
        elif raw.startswith("deleted file mode"):
            deleted = True
        elif raw.startswith("--- a/"):
            old = raw.removeprefix("--- a/")
        elif raw.startswith("+++ b/"):
            new = raw.removeprefix("+++ b/")
    flush()
    return moved


def _new_line(line: int, hunks: Sequence[tuple[int, int, int, int]]) -> tuple[int, bool]:
    """Where old line `line` is in the new file, and whether the code on it changed."""
    shift = 0
    for a, b, c, d in hunks:
        if b == 0:  # lines inserted after old line `a`
            if line <= a:
                break
            shift += d
            continue
        if line < a:
            break
        if line < a + b:  # this line was rewritten or removed: anchor to where its replacement starts
            return max(c, 1), True
        shift += d - b
    return line + shift, False


def reanchor(findings: Sequence[Mapping[str, object]], diff: str) -> list[dict[str, object]]:
    """Move each finding (path, line, ...) from the previous head to the new one through `diff`, the output of
    `git diff -U0 -M previous head`. Each comes back with `was` (its old "path:line", when that moved) and
    `since` ("changed": the code on that line changed; "deleted": the file is gone; "" otherwise)."""
    moves = _moves(diff)
    anchored: list[dict[str, object]] = []
    for finding in findings:
        path, line = finding.get("path"), finding.get("line")
        moved = moves.get(path) if isinstance(path, str) else None
        if moved is None or not isinstance(line, int):
            anchored.append({**finding, "was": "", "since": ""})
            continue
        if moved.path is None:
            anchored.append({**finding, "was": "", "since": "deleted"})
            continue
        new, changed = _new_line(line, moved.hunks)
        was = f"{path}:{line}" if (moved.path, new) != (path, line) else ""
        anchored.append({**finding, "path": moved.path, "line": new, "was": was, "since": "changed" if changed else ""})
    return anchored
