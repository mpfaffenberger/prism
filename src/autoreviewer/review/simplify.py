"""Optional one-click simplifications of the code a PR adds, guided by pstack's principles.

A model proposes exact replacements, code rejects any it can prove wrong (outside the PR's added lines,
not shorter, unparseable, overlapping, or carrying a secret), and a second model checks the rest
behave identically. What survives is posted as GitHub suggestions: never blocking, and a failure
anywhere here costs only the suggestions, never the review.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic_ai import Agent
from pydantic_ai.capabilities import AbstractCapability

from autoreviewer.review.agents import LENS_LIMITS
from autoreviewer.review.deadline import Deadline, Finishing, before_cutoff, until_cutoff
from autoreviewer.review.diff import added_lines
from autoreviewer.review.pipeline import (
    CheckAgent,
    Publish,
    PullRequestText,
    check_candidate,
    current_workspace,
    finder_prompt,
    in_delta,
    lens_prompt,
    normal_title,
    with_recall,
)
from autoreviewer.review.progress import Progress
from autoreviewer.review.render import has_secret
from autoreviewer.review.schemas import Finding, SimplifyReport, SimplifyVerdict, Suggestion
from autoreviewer.review.sessions import run_role
from autoreviewer.review.workspace import Workspace

if TYPE_CHECKING:
    from autoreviewer.review.sessions import RoleSessions

logger = logging.getLogger("autoreviewer.simplify")

MAX_SUGGESTIONS = 15
CHECK_CONCURRENCY = 3


@dataclass(frozen=True)
class Simplifier:
    propose: Agent[None, SimplifyReport]
    check: CheckAgent[SimplifyVerdict]


SimplifierFactory = Callable[[Workspace], Simplifier]


@dataclass
class SimplifyRun:
    """Everything one pass produced: what gets posted, and what was dropped and why."""

    posted: list[Finding] = field(default_factory=list[Finding])
    dropped_by_code: list[tuple[Suggestion, str]] = field(default_factory=list[tuple[Suggestion, str]])
    dropped_by_checker: list[Suggestion] = field(default_factory=list[Suggestion])
    """What the checker turned down."""
    unchecked: list[Suggestion] = field(default_factory=list[Suggestion])
    """What the checker failed on (it raised): no verdict, so not posted, and not remembered as rejected either."""

    @property
    def rejected(self) -> list[tuple[Finding, str]]:
        """What the checker turned down, as findings with why: remembered, so a continued review doesn't propose
        them again. Code's drops aren't verdicts on the idea (it may come back well-formed), so they're left out."""
        return [(_finding(suggestion), CHECKER_REJECTED) for suggestion in self.dropped_by_checker]


CHECKER_REJECTED = "the checker found it doesn't behave identically or isn't simpler"


async def suggest(
    pr: PullRequestText,
    simplifier: Simplifier,
    root: Path,
    progress: Progress,
    *,
    sessions: RoleSessions | None = None,
    paths: Collection[str] | None = None,
    publish: Publish | None = None,
    capabilities: Sequence[AbstractCapability[None]] = (),
    deadline: Deadline | None = None,
    recall: str = "",
    rejected: list[tuple[Finding, str]] | None = None,
) -> list[Finding]:
    """Checked suggestions for the PR's added lines, limited to `paths` if given (e.g. what changed since
    the last review, so each push doesn't repeat the same suggestions). Never raises: suggestions are
    optional, so any failure here costs only them, never the review. `recall` (pipeline.recall_prompt) tells a
    continued review what earlier reviews said; what the checker turns down is added to `rejected`."""
    try:
        run = await simplify(
            pr,
            simplifier,
            root,
            progress,
            paths=paths,
            publish=publish,
            capabilities=capabilities,
            sessions=sessions,
            deadline=deadline,
            recall=recall,
        )
        if rejected is not None:
            rejected += run.rejected
        return run.posted
    except Exception:
        logger.warning("simplifications failed; posting none", exc_info=True)
        return []


async def simplify(
    pr: PullRequestText,
    simplifier: Simplifier,
    root: Path,
    progress: Progress,
    *,
    sessions: RoleSessions | None = None,
    paths: Collection[str] | None = None,
    publish: Publish | None = None,
    capabilities: Sequence[AbstractCapability[None]] = (),
    deadline: Deadline | None = None,
    recall: str = "",
) -> SimplifyRun:
    """One unguarded pass with its full accounting (the eval reads it; the bot uses `suggest`). At the
    `deadline`'s checking cutoff it stops: suggestions are optional, so the unchecked ones are just not posted."""
    result = SimplifyRun()
    scoped = [change for change in pr.reviewable if paths is None or change.path in paths]
    if not scoped:
        return result
    propose = simplifier.propose
    run = await before_cutoff(
        deadline,
        lambda: run_role(
            sessions,
            "simplify",
            propose,
            lambda messages, resuming, recorders: propose.run(
                None
                if resuming
                else finder_prompt(
                    with_recall(lens_prompt(replace(pr, reviewable=scoped)), recall),
                    messages,
                    delta=pr.since_last_review is not None,
                ),
                message_history=messages,
                workspace=current_workspace(messages),
                usage_limits=LENS_LIMITS,
                capabilities=[*recorders, *capabilities, progress.watch("simplifier")],
            ),
        ),
    )
    if run is None:
        progress.note("simplifications not proposed in time")
        return result

    allowed = {change.path for change in scoped}
    return await verify_suggestions(
        run.output.suggestions,
        pr,
        simplifier.check,
        root,
        progress,
        allowed=allowed,
        sessions=sessions,
        publish=publish,
        deadline=deadline,
    )


async def verify_suggestions(
    suggestions: Sequence[Suggestion],
    pr: PullRequestText,
    checker: CheckAgent[SimplifyVerdict],
    root: Path,
    progress: Progress,
    *,
    allowed: set[str],
    sessions: RoleSessions | None = None,
    publish: Publish | None = None,
    deadline: Deadline | None = None,
) -> SimplifyRun:
    """Validate proposed simplifications in code, check survivors with `checker`, and publish confirmed ones."""
    result = SimplifyRun()
    accepted: list[Suggestion] = []
    for suggestion in suggestions:
        if reason := _invalid(suggestion, pr, root, allowed, accepted):
            result.dropped_by_code.append((suggestion, reason))
            progress.note(f"dropped suggestion {suggestion.path}:{suggestion.start_line}: {reason}")
        else:
            accepted.append(suggestion)
    accepted = accepted[:MAX_SUGGESTIONS]
    if accepted:
        progress.set_phase(f"Checking {len(accepted)} simplification(s)")

    slots = asyncio.Semaphore(CHECK_CONCURRENCY)

    async def confirmed(suggestion: Suggestion) -> bool | None:
        """The checker's verdict, or None if it failed."""
        async with slots:
            try:
                watch = progress.watch(f"simplify checker ({suggestion.path}:{suggestion.start_line})")
                subject = json.dumps(
                    [
                        suggestion.path,
                        suggestion.start_line,
                        suggestion.end_line,
                        normal_title(suggestion.title),
                        suggestion.replacement,
                    ]
                )
                verdict = await check_candidate(
                    checker, "simplify", subject, _check_prompt(suggestion), watch, sessions
                )
            except Exception:  # unchecked means unposted
                logger.warning("checking a suggestion failed", exc_info=True)
                return None
            progress.note(f"{'kept' if verdict.confirmed else 'dropped'} simplification: {suggestion.title}")
            return verdict.confirmed

    posting = Finishing()  # checks with their verdict in and their suggestion on the way to GitHub

    async def check(suggestion: Suggestion) -> None:
        """Check one suggestion and, if it holds, post it at once."""
        if not (verdict := await confirmed(suggestion)):
            (result.unchecked if verdict is None else result.dropped_by_checker).append(suggestion)
            return
        finding = _finding(suggestion)
        result.posted.append(finding)
        if publish is not None:
            posting.mark()
            await publish(finding)

    checks = [asyncio.create_task(check(suggestion)) for suggestion in accepted]
    try:
        if cut := await until_cutoff(deadline, checks, finishing=posting):
            progress.note(f"{len(cut)} simplification(s) not checked in time")
    except BaseException:
        for task in checks:
            task.cancel()
        raise
    return result


def _invalid(
    suggestion: Suggestion, pr: PullRequestText, root: Path, allowed: set[str], accepted: list[Suggestion]
) -> str | None:
    """Why code can rule this suggestion out, or None."""
    start, end = suggestion.start_line, suggestion.end_line
    if suggestion.path not in allowed:
        return "not one of the files in scope"
    if not 1 <= start <= end:
        return "bad line range"
    if not set(range(start, end + 1)) <= added_lines(pr.patches.get(suggestion.path, "")):
        return "touches lines this PR didn't add"
    if not all(in_delta(pr, suggestion.path, line, line) for line in range(start, end + 1)):
        return "touches lines that didn't change since the last review"
    if any(s.path == suggestion.path and s.start_line <= end and start <= s.end_line for s in accepted):
        return "overlaps another suggestion"
    if has_secret(suggestion.replacement):
        return "contains something that looks like a secret"
    lines = (root / suggestion.path).read_text(errors="replace").splitlines()
    original = "\n".join(lines[start - 1 : end])
    if _weight(suggestion.replacement) >= _weight(original):
        return "not shorter"
    if len(suggestion.replacement.splitlines()) > end - start + 1:
        return "adds lines"
    if suggestion.path.endswith(".py"):
        patched = [*lines[: start - 1], *suggestion.replacement.splitlines(), *lines[end:]]
        if _parses("\n".join(lines)) and not _parses("\n".join(patched)):
            return "the file no longer parses"
    return None


def _weight(code: str) -> int:
    return sum(not char.isspace() for char in code)


def _parses(source: str) -> bool:
    """Parse only: compile with ONLY_AST never runs anything."""
    try:
        compile(source, "<suggestion>", "exec", flags=ast.PyCF_ONLY_AST, dont_inherit=True)
    except (SyntaxError, ValueError):
        return False
    return True


def _check_prompt(suggestion: Suggestion) -> str:
    return (
        f"File: {suggestion.path}\nReplace lines {suggestion.start_line}-{suggestion.end_line} (new-file numbers) "
        f"with:\n```\n{suggestion.replacement}\n```\n\nClaimed: {suggestion.title}. {suggestion.explanation}"
    )


def _finding(suggestion: Suggestion) -> Finding:
    return Finding(
        path=suggestion.path,
        line=suggestion.end_line,
        start_line=suggestion.start_line,
        replacement=suggestion.replacement.rstrip("\n"),
        priority=3,
        confidence=10,
        title=suggestion.title,
        explanation=suggestion.explanation,
        kind="simplify",
    )
