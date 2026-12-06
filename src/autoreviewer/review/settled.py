"""Settled mode: once a PR has nothing left to discuss, small pushes get only the blocking review.

The advisory lenses (DRY, docs, tests, simplify) review fresh every time, with no memory of what they said, so each
push finds new things to say and the thread count never converges (#65: rounds added 6, 11, 18 and 19 threads,
mostly advisory, although every thread was resolved each time). A PR is settled when every thread the bot started
is resolved (by a person, or minimized as resolved by the bot) and every check run on the last reviewed head
finished green. A small push on top of a settled PR then runs the blocking finder (correctness + security) alone; a
large one still gets everything. Doubt (a failed read, a check still running) means not settled: run everything.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

from autoreviewer.github import CheckRun, PostedComment, Repo, ReviewThread
from autoreviewer.review.diff import ChangedPath, select

logger = logging.getLogger("autoreviewer.settled")

DEFAULT_MAX_LINES = 200
"""A push changing more reviewable lines than this since the last review still gets the advisory lenses."""
DEFAULT_MAX_FILES = 10
"""A push changing more reviewable files than this since the last review still gets the advisory lenses."""

GREEN = frozenset({"success", "neutral", "skipped"})
"""Check run conclusions that don't hold a PR back, as GitHub's merge box counts them."""


@dataclass(frozen=True)
class SettledMode:
    """How big a push on a settled PR may be and still skip the advisory lenses."""

    max_lines: int = DEFAULT_MAX_LINES
    max_files: int = DEFAULT_MAX_FILES

    def too_large(self, changed_since: Sequence[ChangedPath]) -> str | None:
        """Why this push still gets the advisory lenses because of its size; None when it's small enough."""
        push = select(list(changed_since))
        if push.changed_lines > self.max_lines:
            return f"{push.changed_lines} changed lines since the last review (more than {self.max_lines})"
        if len(push.reviewable) > self.max_files:
            return f"{len(push.reviewable)} changed files since the last review (more than {self.max_files})"
        return None


class SettledReader(Protocol):
    """What deciding whether a PR is settled reads from GitHub."""

    async def posted_comments(self, repo: Repo, number: int, *, author: str) -> list[PostedComment]: ...

    async def review_threads(self, repo: Repo, number: int) -> list[ReviewThread]: ...

    async def check_runs(self, repo: Repo, sha: str) -> list[CheckRun]: ...


SettledCheck = Callable[[str, Sequence[ChangedPath]], Awaitable[str | None]]
"""(last reviewed head, files changed since) -> why the advisory lenses are skipped on this push, or None to run
them."""


def settled_check(mode: SettledMode, github: SettledReader, repo: Repo, number: int, *, bot_login: str) -> SettledCheck:
    """Decide, for one PR, whether a push continuing its last review skips the advisory lenses."""

    async def check(previous_head: str, changed_since: Sequence[ChangedPath]) -> str | None:
        if (large := mode.too_large(changed_since)) is not None:
            logger.info("%s/%s#%d: advisory lenses run: %s", repo.owner, repo.name, number, large)
            return None
        try:
            unsettled = await why_unsettled(github, repo, number, previous_head=previous_head, bot_login=bot_login)
        except Exception:  # doubt costs only the shortcut: the full review runs
            logger.warning("could not tell whether %s/%s#%d is settled", repo.owner, repo.name, number, exc_info=True)
            return None
        if unsettled is not None:
            logger.info("%s/%s#%d: not settled: %s", repo.owner, repo.name, number, unsettled)
            return None
        return (
            "settled: every review thread is resolved and every check passed on the last reviewed commit, "
            "so this small push gets only the blocking (correctness and security) review"
        )

    return check


async def why_unsettled(
    github: SettledReader, repo: Repo, number: int, *, previous_head: str, bot_login: str
) -> str | None:
    """Why the PR isn't settled, or None when it is: every thread `bot_login` started is resolved or minimized as
    resolved, and every check run on `previous_head` (the last reviewed commit) completed green."""
    roots = {c.id for c in await github.posted_comments(repo, number, author=bot_login) if c.in_reply_to is None}
    threads = [t for t in await github.review_threads(repo, number) if t.root_comment_id in roots]
    if unresolved := sum(not (t.resolved or t.settled) for t in threads):
        return f"{unresolved} review thread(s) still open"
    runs = await github.check_runs(repo, previous_head)
    if not runs:
        return f"no check runs on {previous_head[:7]}"
    if red := sorted(run.name for run in runs if run.status != "completed" or run.conclusion not in GREEN):
        return f"checks not green on {previous_head[:7]}: {', '.join(red)}"
    return None
