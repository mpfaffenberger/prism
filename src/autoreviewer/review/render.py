"""Turn findings into GitHub markdown. All model text passes through `sanitize` before it is posted."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from autoreviewer.review.schemas import Finding

if TYPE_CHECKING:  # pipeline imports progress, which imports this module
    from autoreviewer.review.pipeline import Outcome

MAX_TEXT = 3000

_MENTION = re.compile(r"(?<![\w`])@(?=[A-Za-z0-9])")
_SECRETS = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{20,}|sk_bood_[A-Za-z0-9_-]{8,})\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"),
)


def has_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in _SECRETS)


def sanitize(text: str, *, limit: int = MAX_TEXT) -> str:
    """Make model text safe to post: no pings, no secrets echoed back, bounded length."""
    for pattern in _SECRETS:
        text = pattern.sub("[redacted]", text)
    text = _MENTION.sub("@\u200b", text)  # a zero-width space after "@" stops GitHub notifying anyone
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _fence(text: str, *, minimum: int = 1) -> str:
    """Backticks that nothing in `text` can close: one more than its longest run of them, at least `minimum`."""
    return "`" * max(minimum, max(map(len, re.findall("`+", text)), default=0) + 1)


def code_span(text: str, *, limit: int = MAX_TEXT, suffix: str = "") -> str:
    """`text` as an inline code span that nothing inside it can close. A PR's author chooses its file names, so
    a path may hold backticks or line breaks meant to break out and plant links or mentions in the bot's review.

    Line breaks and tabs become a space; spaces stay as they are, so the name shown is the file's name.
    `text` is clipped to `limit`; `suffix` is our own text, added after the clip so it is never cut."""
    text = sanitize(re.sub(r"[^\S ]+", " ", text), limit=limit) + suffix
    fence = _fence(text)
    pad = " " if text.startswith("`") or text.endswith("`") else ""
    return f"{fence}{pad}{text}{pad}{fence}"


MAX_PATH = 200
"""Characters of a file's path shown in a location; the line number after it is never cut."""


def location(path: str, line: int) -> str:
    """Where a finding is, as a code span: `path:line`, with an overlong path clipped before the line number."""
    return code_span(path, limit=MAX_PATH, suffix=f":{line}")


_HEADING = "**{rank}{title}** ({kind}{gate})"
"""A finding comment's first line: comment_body writes it, posted_title reads it back."""
_POSTED_TITLE = re.compile(
    r"\A"
    + re.escape(_HEADING.partition("{rank}")[0])
    + r"(\[P[0-3]\] )?([^\n]*)"
    + re.escape(_HEADING.partition("{title}")[2].partition("{kind}")[0])
)


def posted_title(body: str, *, ranked: bool = True) -> str | None:
    """The title of a finding as comment_body wrote it, or None for a body it didn't write. With `ranked`, None
    for a simplification's too (it has no priority)."""
    if (match := _POSTED_TITLE.match(body)) is None or (ranked and match[1] is None):
        return None
    return match[2]


def comment_body(finding: Finding, *, blocking: bool = True) -> str:
    gate = "" if blocking else ", non-blocking"
    rank = "" if finding.kind == "simplify" else f"[P{finding.priority}] "
    parts = [_HEADING.format(rank=rank, title=finding.title, kind=finding.kind, gate=gate), finding.explanation]
    if finding.suggestion:
        parts.append(f"**Suggested fix:** {finding.suggestion}")
    body = sanitize("\n\n".join(parts))
    if finding.replacement is None:
        return body
    # Not sanitized: it's code the author applies with one click (a zero-width space after an "@" would
    # break a decorator), GitHub doesn't ping mentions inside code blocks, and suggestions with secrets
    # never get this far. The fence outgrows any backtick run inside.
    fence = _fence(finding.replacement, minimum=3)
    return f"{body}\n\n{fence}suggestion\n{finding.replacement}\n{fence}"


def review_body(outcome: Outcome, *, footer: str) -> str:
    """The review's summary: blocking findings first, advisory ones after, then where they are."""
    posted = outcome.posted
    cut_short = (
        f"**Partially reviewed:** {outcome.why_partial}, so it doesn't approve. Push again or comment a review "
        "request to retry.\n\n"
        if outcome.cut_short
        else ""
    )
    standing = (
        "**Still blocked:** a blocking finding from an earlier review of this commit stands. The code hasn't "
        "changed, so this review can't approve over it. Reply in its thread to contest it, or push a fix.\n\n"
        if outcome.standing
        else ""
    )
    # Where the unchecked candidates are, without their text: an unverified claim is never posted.
    unchecked = (
        f"Not checked before the time limit: {', '.join(location(f.path, f.line) for f in outcome.unchecked)}.\n\n"
        if outcome.unchecked
        else ""
    )
    if not posted:
        found = "No new issues found" if standing else "No issues found"
        where = " in the part reviewed" if cut_short else ""
        return f"{cut_short}{unchecked}{standing}{found}{where}.\n\n{footer}"
    blocking = [f for f in posted if outcome.is_blocking(f)]
    advisory = [f for f in posted if not outcome.is_blocking(f)]
    lines = [note.rstrip() for note in (cut_short, unchecked, standing) if note]
    if blocking:
        lines.append(f"Found {_count(blocking)} to fix before merging.")
    simplify = [f for f in advisory if f.kind == "simplify"]
    advisory = [f for f in advisory if f.kind != "simplify"]
    if advisory:
        lines.append(f"{_count(advisory, 'advisory')} worth a look (non-blocking).")
    if simplify:
        cut = sum(f.lines_cut for f in simplify)
        share = f" ({cut / outcome.added_lines:.0%} of the {outcome.added_lines} added)" if outcome.added_lines else ""
        lines.append(f"{len(simplify)} optional one-click simplification(s), cutting {cut} line(s){share}.")
    if outcome.general:
        lines.append("\nOutside the changed lines:")
        lines.extend(
            f"- {location(f.path, f.line)}: {comment_body(f, blocking=outcome.is_blocking(f))}" for f in outcome.general
        )
    lines.append(f"\n{footer}")
    return "\n".join(lines)


def _count(findings: list[Finding], kind: str = "") -> str:
    return f"{len(findings)} {kind + ' ' if kind else ''}issue{'s' if len(findings) != 1 else ''}"
