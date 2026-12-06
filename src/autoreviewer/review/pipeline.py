"""lens -> verify -> dedupe -> anchor. No GitHub here: input is the PR's text and git facts, output is findings.

The models explore the change with their git and file tools; the prompts carry only the PR's text and
the list of changed files, so prompt size no longer grows with the diff.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, cast

from pydantic_ai import Agent, Tool
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart
from pydantic_ai.toolsets import FunctionToolset

from autoreviewer.review.agents import FOCUS, LENS_LIMITS, LENS_RULES, REPORT_TOOL, VERIFIER_LIMITS
from autoreviewer.review.checkpoints import Ran
from autoreviewer.review.compaction import compaction_stats
from autoreviewer.review.deadline import Deadline, Finishing, before_cutoff, until_cutoff
from autoreviewer.review.diff import ChangedPath, commentable_lines
from autoreviewer.review.memory import PriorReview
from autoreviewer.review.progress import Progress
from autoreviewer.review.render import sanitize
from autoreviewer.review.schemas import (
    ADVISORY_KINDS,
    AdvisoryKind,
    AdvisoryReport,
    BlockingFinding,
    BlockingKind,
    BlockingReport,
    Finding,
    LensKind,
    LensReport,
    SimplifyVerdict,
    Verification,
)
from autoreviewer.review.sessions import run_role
from autoreviewer.web.config import AgentKind, verifier_role

if TYPE_CHECKING:
    from autoreviewer.review.sessions import RoleSessions

logger = logging.getLogger("autoreviewer.review")

MAX_FINDINGS = 25
MIN_CONFIDENCE = 4
"""Findings below this confidence (PR-Agent's "a hunch") aren't worth a verifier call."""
BLOCK_AT_PRIORITY = 1
"""Confirmed findings at this priority or more urgent (P0, P1) block the merge; the rest are advisory."""
OUT_OF_TIME = "ran out of time"
"""Why a candidate is unverified when the deadline cut its verification off (Outcome.unchecked)."""
OVER_CAP = "over finding limit"
"""Why a blocking candidate is unverified when its kind hit the per-kind verification cap (Outcome.over_cap)."""
OUT_OF_SCOPE = "path is not among the changed files"
"""Why a candidate is rejected unseen by any verifier: its file isn't one the lens was asked to review."""
MAX_DESCRIPTION_CHARS = 4000
MAX_LISTED_FILES = 300
VERIFY_CONCURRENCY = 3


@dataclass(frozen=True)
class PullRequestText:
    title: str
    body: str
    reviewable: list[ChangedPath]
    skipped: list[ChangedPath]
    patches: dict[str, str]
    """Hunks per reviewable path, from git: decides which lines take an inline comment."""
    since_last_review: Mapping[str, frozenset[int]] | None = None
    """For the advisory lenses on a continued review: the new-file lines each file changed since the last reviewed
    head (what diff_since_last_review shows). Their findings must land on one (`in_delta`). None: the whole PR."""


def touches(lines: Mapping[str, frozenset[int]], path: str, first: int, last: int) -> bool:
    """Whether any of lines `first`..`last` of `path` is among `lines` (new-file lines by path)."""
    return not lines.get(path, frozenset[int]()).isdisjoint(range(first, last + 1))


def in_delta(pr: PullRequestText, path: str, first: int, last: int) -> bool:
    """Whether a finding on lines `first`..`last` of `path` is in scope: always, unless `pr` is limited to what
    changed since the last review, and then only if one of those lines changed since."""
    return pr.since_last_review is None or touches(pr.since_last_review, path, first, last)


OUTSIDE_DELTA = "outside the lines changed since the last review"
"""Why an advisory finding is dropped unverified on a continued review (`in_delta`)."""


def blocks(finding: Finding, block_at: int) -> bool:
    """Whether a confirmed finding blocks the merge: urgent enough, and not merely advice."""
    return blocks_at(finding.kind, finding.priority, block_at)


def blocks_at(kind: str | None, priority: int, block_at: int) -> bool:
    """The blocking rule on its own; a kind of None (a marker from before kinds were recorded) may block."""
    return kind not in ADVISORY_KINDS and priority <= block_at


@dataclass(frozen=True)
class Withdrawal:
    """A finding the bot withdrew in its thread, whose comment GitHub still shows on the current head."""

    path: str
    line: int
    kind: str
    priority: int
    title: str
    """As posted, normalised (see `covers`)."""

    def covers(self, finding: Finding) -> bool:
        """Whether `finding` is this one found again: same place, kind, and title, and no more urgent. Anything
        else blocks as usual: another defect on that line, or the same one found more urgent."""
        same = (finding.path, finding.line, finding.kind) == (self.path, self.line, self.kind)
        return same and finding.priority >= self.priority and normal_title(finding.title) == self.title


def normal_title(title: str) -> str:
    """A title as a comment shows it (sanitised), with case and spacing ignored."""
    return " ".join(sanitize(title).split()).casefold()


type ThreadState = Literal["fixed", "declined", "open"]


@dataclass(frozen=True)
class EarlierThread:
    """One of the bot's advisory finding threads from an earlier review, as GitHub shows it now
    (posting.earlier_threads): what a continued advisory review is told, so it doesn't raise it again."""

    kind: str
    path: str
    line: int | None
    """On the current head; None once the code under it changed (GitHub shows it as outdated)."""
    title: str
    state: ThreadState
    """fixed: resolved after its code changed. declined: resolved with no code change, withdrawn, or replied to by
    someone else with no code change. open: anything else, still on the PR."""


@dataclass
class Outcome:
    inline: list[Finding] = field(default_factory=list[Finding])
    """Confirmed and on a line GitHub accepts a review comment on."""
    general: list[Finding] = field(default_factory=list[Finding])
    """Confirmed, but outside the diff hunks: goes in the review body."""
    rejected: list[tuple[Finding, str]] = field(default_factory=list[tuple[Finding, str]])
    """The verifier's verdict was "not a bug", or the finding was dropped without one: its path isn't in the PR, or
    it is advice outside the lines changed since the last review (OUTSIDE_DELTA). A simplification's checker turning
    it down counts too."""
    unverified: list[tuple[Finding, str]] = field(default_factory=list[tuple[Finding, str]])
    """The verifier never reached a verdict (e.g. the model server failed). Not posted, but not judged
    either: later reviews must check these again rather than treat them as rejected."""
    low_confidence: list[Finding] = field(default_factory=list[Finding])
    """Below MIN_CONFIDENCE, so never sent to the verifier. Not judged, so never remembered as rejected:
    a later review is free to report them again with more confidence."""
    block_at: int = BLOCK_AT_PRIORITY
    overall_correct: bool = True
    """The lens's overall verdict on the change (Codex-style), alongside its findings."""
    reviewed: list[str] = field(default_factory=list[str])
    cut_short: bool = False
    """A lens that can block hit the time limit before covering the whole change, or failed: never an approval."""
    failed: set[str] = field(default_factory=set[str])
    """Lenses that raised (a model error after the client's retries, say), so found nothing (job._survive)."""
    added_lines: int = 0
    """Lines the PR adds in reviewable files: what simplifications are measured against."""
    covered: set[tuple[str, str]] = field(default_factory=set[tuple[str, str]])
    """(kind, path) pairs this review checked in full: the lens finished over that file, and wasn't cut short or
    capped. Only a comment on a covered pair can be called fixed (posting.settle_fixed)."""
    merged: list[Finding] = field(default_factory=list[Finding])
    """Findings `absorb` folded into another lens's on the same line: not posted, but still reported."""
    withdrawn: tuple[Withdrawal, ...] = ()
    """Findings withdrawn in conversation on unchanged code (posting.Publisher.withdrawn): one found again is not
    posted again, and doesn't block."""
    cut: set[str] = field(default_factory=set[str])
    """Kinds whose checking the deadline cut off (deadline.py): not every candidate of theirs was judged. A
    kind that can block leaves the review cut short; an advisory one only loses the candidates in question."""
    held_back: list[Finding] = field(default_factory=list[Finding])
    """Confirmed advisory findings the PR's advisory budget kept from being posted (budget.AdvisoryGate.hold_back):
    reported, so a thread of their kind in their file never counts as fixed, but never posted."""
    standing: bool = False
    """An earlier review of this same commit left a blocking finding that still stands
    (posting.Publisher.standing): unchanged code can't be approved over it, whatever this review found."""
    advisory_skipped: str = ""
    """Why the advisory lenses didn't run on this push (settled.py), or empty when they ran."""

    @property
    def posted(self) -> list[Finding]:
        return [*self.inline, *self.general]

    @property
    def failed_blocking(self) -> list[str]:
        """The lenses that could block and failed: without them, the review can't approve."""
        return sorted(self.failed - ADVISORY_KINDS)

    @property
    def why_partial(self) -> str:
        """Why a cut-short review covers only part of the change."""
        if failed := self.failed_blocking:
            return f"the {' and '.join(failed)} review failed"
        if unchecked := self.unchecked:
            return f"the review ran out of time before checking {len(unchecked)} candidate finding(s)"
        if over_cap := self.over_cap:
            return (
                f"the review hit its {MAX_FINDINGS}-finding limit with {len(over_cap)} candidate finding(s) unchecked"
            )
        return "the review hit its time limit before covering the whole change"

    @property
    def unchecked(self) -> list[Finding]:
        """Candidates from lenses that can block whose verification the deadline cut off. They are neither
        posted nor dismissed, so the review can't approve over them."""
        return [finding for finding, why in self.unverified if why == OUT_OF_TIME]

    @property
    def over_cap(self) -> list[Finding]:
        """Blocking candidates refused because their kind already reached the per-kind verification limit."""
        return [finding for finding, why in self.unverified if why == OVER_CAP]

    @property
    def verifier_failed(self) -> list[tuple[Finding, str]]:
        """The rest of `unverified`: candidates whose verifier raised, each with why."""
        return [(finding, why) for finding, why in self.unverified if why not in (OUT_OF_TIME, OVER_CAP)]

    @property
    def reported(self) -> list[Finding]:
        """Everything the lenses reported, whatever became of it: posted, unverified, rejected, or a hunch."""
        return [
            *self.posted,
            *(f for f, _ in [*self.unverified, *self.rejected]),
            *self.low_confidence,
            *self.merged,
            *self.held_back,
        ]

    def uncover(self, kinds: Iterable[str]) -> None:
        """Take `kinds` out of what this review checked in full (cut short, or capped)."""
        kinds = set(kinds)
        self.covered = {(kind, path) for kind, path in self.covered if kind not in kinds}

    def absorb(self, other: Outcome) -> None:
        """Add another lens's results. Where correctness and security posted on one line (likely one defect
        seen twice), the more urgent finding stays; other kinds (types, DRY, simplify) are separate issues."""
        self.rejected += other.rejected
        self.unverified += other.unverified
        self.failed |= other.failed
        self.cut |= other.cut
        self.covered |= other.covered
        self.merged += other.merged
        self.held_back += other.held_back
        self.low_confidence += other.low_confidence
        for target, findings in ((self.inline, other.inline), (self.general, other.general)):
            for finding in findings:
                if (same := next((f for f in target if same_defect(f, finding)), None)) is None:
                    target.append(finding)
                elif finding.priority < same.priority:
                    target[target.index(same)] = finding
                    self.merged.append(same)
                else:
                    self.merged.append(finding)

    def is_blocking(self, finding: Finding) -> bool:
        return blocks(finding, self.block_at) and not any(w.covers(finding) for w in self.withdrawn)

    @property
    def blocking(self) -> bool:
        return self.standing or any(self.is_blocking(f) for f in self.posted)


@dataclass(frozen=True)
class Continuation:
    """Continue the last review of this PR instead of starting over."""

    prior: PriorReview
    history: list[ModelMessage]
    head_sha: str
    changed_since: list[ChangedPath]
    """What changed between the head the last review saw and this one."""


@dataclass(frozen=True)
class Carried:
    """What the last review of this PR knew, when its conversation can't be continued (another prompt or model, a
    moved merge-base, a rewritten history): a fresh conversation starts from its results instead of from nothing."""

    prior: PriorReview
    reasons: tuple[str, ...]
    """Why the conversation isn't continued: VERSION_CHANGED, BASE_MOVED, FORCE_PUSH, ..."""
    findings: list[dict[str, object]]
    unverified: list[dict[str, object]]
    dropped: list[dict[str, object]]
    """The prior review's lists, re-anchored to this head when `anchored` (see diff.reanchor)."""
    anchored: bool
    """False when the last reviewed head couldn't be read: line numbers still refer to it."""


# Why a review didn't continue the last one's conversation (job.review_change logs them; see memory.STARTS_LOG).
NO_PRIOR = "no prior review"
SAME_HEAD = "same head"
VERSION_CHANGED = "version changed"
BASE_MOVED = "base moved"
FORCE_PUSH = "force-push"
ANCESTRY_UNKNOWN = "ancestry unknown"
NO_HISTORY = "no history"
OLD_HEAD_GONE = "old head gone"

_WHY_NOT_CONTINUED = {
    VERSION_CHANGED: "the review's prompt, model or tools changed",
    BASE_MOVED: "the base moved (the base branch was merged in, or the branch was rebased)",
    FORCE_PUSH: "the branch's history was rewritten",
    ANCESTRY_UNKNOWN: "GitHub couldn't say how the branch moved",
    NO_HISTORY: "the earlier conversation couldn't be read",
    OLD_HEAD_GONE: "the last reviewed head couldn't be fetched",
}


def _listed(finding: Mapping[str, object], *, reason: bool = False) -> str:
    row = f"- {finding['path']}:{finding['line']} {finding['title']}"
    if reason:
        row += f": {finding['reason']}"
    notes = []
    if finding.get("since") == "deleted":
        notes.append("the file has been deleted since")
    elif finding.get("was"):
        notes.append(f"was {finding['was']}")
    if finding.get("since") == "changed":
        notes.append("the code there has changed since")
    return row + (f" ({'; '.join(notes)})" if notes else "")


def _prior_sections(
    findings: Sequence[Mapping[str, object]],
    unverified: Sequence[Mapping[str, object]],
    dropped: Sequence[Mapping[str, object]],
    *,
    posted: str,
    unverifiable: str,
    rejected: str,
) -> list[str]:
    """What an earlier review concluded, under the given headings: posted, unverified and rejected candidates."""
    lines = [f"# {posted}\n", *(_listed(f) for f in findings)]
    if not findings:
        lines.append("- none")
    if unverified:
        lines.append(f"\n# {unverifiable} (check them again)\n")
        lines.extend(_listed(f) for f in unverified)
    if dropped:
        lines.append(f"\n# {rejected} (don't re-report unless the code changed)\n")
        lines.extend(_listed(f, reason=True) for f in dropped)
    return lines


def carried_prompt(carried: Carried) -> str:
    prior = carried.prior
    why = "; ".join(_WHY_NOT_CONTINUED.get(reason, reason) for reason in carried.reasons) or "it can't be continued"
    where = (
        "Line numbers have been moved to the current head."
        if carried.anchored
        else f"Line numbers refer to `{prior.head_sha[:7]}`, which can't be read any more: find each by its title."
    )
    lines = [
        f"# An earlier review of this pull request\n\nAn earlier review saw `{prior.head_sha[:7]}`. This is a new "
        f"conversation ({why}), so here is what it concluded. {where}\n",
        # The blocking finder's prompt: the advisory lenses are told theirs through recall_prompt.
        *_prior_sections(
            *map(_blocking_only, (carried.findings, carried.unverified, carried.dropped)),
            posted="Findings it posted",
            unverifiable="Candidates it could not verify",
            rejected="Candidates its verifier rejected",
        ),
    ]
    lines.append(
        "\nReview the whole pull request as usual. Re-check each finding above against the current code (it may be "
        "fixed, moved, or still there) and include those that still hold in your report, with line numbers in the "
        "current head."
    )
    return "\n".join(lines)


def _row(change: ChangedPath) -> str:
    return f"- {change.status} {change.path} (+{change.added} -{change.removed})"


def lens_prompt(pr: PullRequestText) -> str:
    listed = pr.reviewable[:MAX_LISTED_FILES]
    more = len(pr.reviewable) - len(listed)
    lines = [
        f"# Pull request\n\nTitle: {pr.title}\n\nDescription:\n{pr.body[:MAX_DESCRIPTION_CHARS] or '(none)'}\n",
        f"# Changed files to review ({len(pr.reviewable)})\n",
        *(_row(change) for change in listed),
    ]
    if more:
        lines.append(f"- ... and {more} more: call changed_files() for the full list")
    if pr.skipped:
        lines.append(f"\n{len(pr.skipped)} generated, vendored, binary, or deleted file(s) are not reviewed.")
    if pr.since_last_review is None:
        lines.append("\nStart with diff(path) for each file above.")
    else:
        lines.extend(_delta_scope(pr.since_last_review, [change.path for change in listed]))
    return "\n".join(lines)


def _delta_scope(delta: Mapping[str, frozenset[int]], paths: Sequence[str]) -> list[str]:
    """The continued review's scope for an advisory lens: only the lines changed since the last review."""
    lines = [
        "\n# Scope: only what changed since the last review\n",
        "This pull request was reviewed before, at an earlier head, and the code that review saw has had its "
        "advice. Review only the lines changed since then: start with diff_since_last_review(path) for each file "
        "above, and use diff(path) and the file tools only for context. Report findings only on the new-file "
        "lines listed below. Code the earlier review already saw is out of scope, even where you would flag it "
        "now: findings anywhere else are discarded unchecked.\n",
    ]
    for path in paths:
        ranges = _ranges(delta.get(path, frozenset()))
        lines.append(f"- {path}: {ranges or 'only removals: nothing to comment on'}")
    return lines


def _ranges(numbers: Iterable[int]) -> str:
    """Line numbers as compact ranges: {1, 2, 3, 7} -> "1-3, 7"."""
    spans: list[list[int]] = []
    for number in sorted(numbers):
        if spans and number == spans[-1][1] + 1:
            spans[-1][1] = number
        else:
            spans.append([number, number])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in spans)


def _blocking_only(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """The remembered rows of kinds that can block. A row from before kinds were recorded is one: only the
    blocking finder's findings were remembered then."""
    return [row for row in rows if row.get("kind") not in ADVISORY_KINDS]


def continuation_prompt(pr: PullRequestText, continuation: Continuation) -> str:
    prior = continuation.prior
    findings, unverified, dropped = map(_blocking_only, (prior.findings, prior.unverified, prior.dropped))
    listed = continuation.changed_since[:MAX_LISTED_FILES]
    more = len(continuation.changed_since) - len(listed)
    lines = [
        f"# New commits\n\nThe pull request moved from `{prior.head_sha[:7]}` (your last review) to "
        f"`{continuation.head_sha[:7]}`. Tool results earlier in this conversation describe the old head; the "
        "checkout and every tool now show the new one.\n",
        f"Title: {pr.title}\n",
        f"# Changed since your last review ({len(continuation.changed_since)} files)\n",
        *(_row(change) for change in listed),
    ]
    if more:
        lines.append(f"- ... and {more} more: use diff_since_last_review() to see them")
    lines.append("")
    lines.extend(
        _prior_sections(
            findings,
            unverified,
            dropped,
            posted="Findings you posted last time (line numbers refer to the old head)",
            unverifiable="Candidates that could not be verified last time",
            rejected="Candidates the verifier rejected last time",
        )
    )
    lines.append(
        "\nRe-check each finding above against the new code (it may be fixed, moved, or still there), review "
        "what changed with diff_since_last_review(path), and return the complete list of findings for the PR "
        "as it is now, with line numbers in the new head."
    )
    return "\n".join(lines)


MAX_RECALLED = 40
"""Rows per section of `recall_prompt`: enough for a busy PR, without letting the prompt grow without bound."""


def recall_prompt(
    prior: PriorReview,
    threads: Sequence[EarlierThread] | None,
    *,
    kinds: Collection[str],
    paths: Collection[str],
) -> str:
    """What earlier reviews said about `paths` in the advisory `kinds`, for a continued review: the threads they
    left, as GitHub shows them now, and what the verifier rejected or never judged. Advisory lenses keep no
    conversation, so without this every push brings a fresh crop of advice. `threads` None (GitHub couldn't be
    read) falls back to what the last review posted. Empty when there is nothing to say."""

    def ours(row: Mapping[str, object]) -> bool:
        return row.get("kind") in kinds and row.get("path") in paths

    def one_line(text: object) -> str:
        return " ".join(str(text).split())

    def row(kind: object, path: object, line: object, title: object, reason: object = None) -> str:
        where = f"{path}:{line}" if line is not None else f"{path} (outdated)"
        return f"- [{kind}] {where} {one_line(title)}" + (f": {one_line(reason)}" if reason else "")

    sections: list[str] = []

    def section(heading: str, rows: list[str]) -> None:
        if rows:
            more = len(rows) - MAX_RECALLED
            sections.append(
                "\n".join([f"## {heading}", *rows[:MAX_RECALLED], *([f"- ... and {more} more"] if more > 0 else [])])
            )

    if threads is not None:
        mine = [t for t in threads if ours({"kind": t.kind, "path": t.path})]
        headings: dict[ThreadState, str] = {
            "fixed": "Fixed: the code changed and the thread was resolved",
            "declined": (
                "Declined: resolved or withdrawn without a code change, or someone other than the bot replied "
                "without changing the code"
            ),
            "open": "Still open on the pull request: already posted, so don't post it again",
        }
        for state, heading in headings.items():
            section(heading, [row(t.kind, t.path, t.line, t.title) for t in mine if t.state == state])
    else:
        posted = [row(f["kind"], f["path"], f["line"], f["title"]) for f in prior.findings if ours(f)]
        section("Posted by the last review (line numbers refer to its head)", posted)
    dropped = [row(f["kind"], f["path"], f["line"], f["title"], f.get("reason")) for f in prior.dropped if ours(f)]
    section("Rejected by the verifier (line numbers refer to the review that judged them)", dropped)
    unverified = [row(f["kind"], f["path"], f["line"], f["title"]) for f in prior.unverified if ours(f)]
    section("Not verified last time, because the verifier failed: check these again", unverified)
    if not sections:
        return ""
    return "\n\n".join(
        [
            "# What earlier reviews of this pull request already said\n\n"
            "Don't report again a finding listed below as fixed, declined, or rejected by the verifier, reworded or on "
            "another line, unless the code it is about changed since. A finding still open is already on the pull "
            "request: don't repeat it. Report only what is new.",
            *sections,
        ]
    )


def with_recall(prompt: str, recall: str) -> str:
    return f"{prompt}\n\n{recall}" if recall else prompt


def verifier_prompt(pr: PullRequestText, finding: Finding) -> str:
    return (
        f"# Reported finding\n```json\n{json.dumps(finding.model_dump(), indent=2)}\n```\n\n"
        f"# Pull request title\n{pr.title}\n\n"
        f'Check it: start with diff(path="{finding.path}") and read the surrounding code.\n'
    )


def same_defect(a: Finding, b: Finding) -> bool:
    """Correctness and security findings on one line: likely one defect seen by two lenses."""
    return {a.kind, b.kind} <= {"correctness", "security"} and (a.path, a.line) == (b.path, b.line)


def _dedupe(findings: Sequence[Finding]) -> list[Finding]:
    seen: set[tuple[str, str, int]] = set()
    unique: list[Finding] = []
    # Most urgent, then most confident, first: they win ties on a line and survive the per-kind cap.
    for finding in sorted(findings, key=lambda f: (f.priority, -f.confidence)):
        if (key := (finding.kind, finding.path, finding.line)) not in seen:
            seen.add(key)
            unique.append(finding)
    return unique


def place(outcome: Outcome, finding: Finding, patch: str) -> bool:
    """File `finding` as inline (on a line GitHub can comment on) or general; True if inline."""
    inline = finding.line in commentable_lines(patch)
    (outcome.inline if inline else outcome.general).append(finding)
    return inline


Publish = Callable[[Finding], Awaitable[None]]
"""Post one confirmed inline finding right away (see posting.Publisher). Must not raise."""


type CheckAgent[T] = Agent[None, T] | Callable[[], Agent[None, T]]


def select_checker[T](checker: CheckAgent[T]) -> Agent[None, T]:
    return checker if isinstance(checker, Agent) else checker()


def current_workspace(history: list[ModelMessage] | None) -> Literal["new"] | None:
    """Never restore a previous checkout; agents without a workspace don't need a new one."""
    if history:
        last = next((msg for msg in reversed(history) if isinstance(msg, ModelResponse)), None)
        if last and last.workspace_ref is not None:
            return "new"
    return None


def finder_prompt(prompt: str, history: list[ModelMessage] | None, *, delta: bool = False) -> str:
    """`prompt`, with a note to re-read the code if the finder has a history. With `delta`, its scope is the lines
    changed since the last review (lens_prompt's scope), not the whole PR."""
    if not history:
        return prompt
    if delta:
        return (
            prompt + "\nEarlier tool results are stale. Re-read the current code and review, for the current HEAD, "
            "the lines changed since the last review given above: nothing else is in scope."
        )
    return (
        prompt + "\nEarlier tool results are stale. Re-read the current code and complete the whole "
        "review in scope for the current HEAD, not just a delta from the previous review."
    )


async def check_candidate[T](
    checker: CheckAgent[T],
    kind: AgentKind,
    subject: str,
    prompt: str,
    watch: AbstractCapability[None],
    sessions: RoleSessions | None,
) -> T:
    agent = select_checker(checker)
    verify = (
        prompt + "\nIndependently verify this candidate: you MUST re-read the current HEAD code. "
        "Earlier tool results are stale and a previous verdict is not evidence."
    )
    ran = await run_role(
        sessions,
        verifier_role(kind),
        agent,
        lambda messages, resuming, recorders: agent.run(
            None if resuming else verify,
            message_history=messages,
            workspace=current_workspace(messages),
            usage_limits=VERIFIER_LIMITS,
            capabilities=[*recorders, watch],
        ),
        subject=subject,
    )
    return ran.output


class Judge:
    """Verifies a lens's findings as they arrive (from `report_finding` mid-run, then the final report) and
    sorts each into `outcome`. Each confirmed inline finding is handed to `publish` at once."""

    def __init__(
        self,
        pr: PullRequestText,
        verifier: CheckAgent[Verification],
        progress: Progress,
        outcome: Outcome,
        *,
        kind: Literal["correctness"] | LensKind = "correctness",
        verifiers: Mapping[BlockingKind, CheckAgent[Verification]] | None = None,
        label: str,
        publish: Publish | None = None,
        limit: int = MAX_FINDINGS,
        sessions: RoleSessions | None = None,
        deadline: Deadline | None = None,
    ) -> None:
        """`limit`: how many findings are verified at most, counting only those past the free filters.
        `verifiers`: when set, routes each finding by its own `kind` to that kind's independent checker.
        `deadline`: its checking cutoff ends the wait for verdicts (see `finish`)."""
        self._pr, self._verifier, self._progress, self._outcome = pr, verifier, progress, outcome
        self._kind: Literal["correctness"] | LensKind = kind
        self._verifiers = dict(verifiers) if verifiers is not None else None
        self._label, self._publish, self._limit = label, publish, limit
        self._sessions, self._deadline = sessions, deadline
        self._reviewable = {change.path for change in pr.reviewable}
        self._slots = asyncio.Semaphore(VERIFY_CONCURRENCY)
        self._tasks: dict[asyncio.Task[None], Finding] = {}
        self._judged = Finishing()
        """Verifications with their verdict in, which only have their finding left to post. Per task, not per
        line: a replaced report's task shares its line with the replacement and must not pass for it."""
        self._latest: dict[tuple[str, str, int], Finding] = {}
        """The most urgent finding reported for each (kind, path, line): only its verdict counts."""
        self._filtered: set[tuple[str, str, int]] = set()

    def toolset(self) -> FunctionToolset[None]:
        if self._verifiers is not None:

            async def report_blocking(finding: BlockingFinding) -> str:
                """Report one correctness or security finding now, while you keep reviewing."""
                return self.submit(finding)

            return FunctionToolset([Tool(report_blocking, name=REPORT_TOOL)])

        async def report(finding: Finding) -> str:
            """Report one finding now, while you keep reviewing. Same fields as a finding in the final report."""
            return self.submit(finding)

        return FunctionToolset([Tool(report, name=REPORT_TOOL)])

    def replay(self, history: Sequence[ModelMessage]) -> None:
        """Rebuild what an interrupted lens run reported: resubmit, in order, each `report_finding` call that was
        recorded (answered with success, not retried or closed out as interrupted). Verdicts that finished before
        the restart come back from their checkpoints; only unfinished ones run again. A report that compaction
        summarized away is recovered later, from the final report, which lists every finding."""
        answered = {
            part.tool_call_id
            for message in history
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == REPORT_TOOL and part.outcome == "success"
        }
        schema = BlockingFinding if self._verifiers is not None else Finding
        for message in history:
            if not isinstance(message, ModelResponse):
                continue
            for part in message.parts:
                if isinstance(part, ToolCallPart) and part.tool_name == REPORT_TOOL and part.tool_call_id in answered:
                    try:
                        finding = schema.model_validate(part.args_as_dict()["finding"])
                    except (KeyError, ValueError):
                        continue  # it was answered with a retry, not recorded
                    self.submit(finding)

    def submit(self, finding: Finding) -> str:
        """Start verifying `finding`, unless it's out of scope, a hunch, or not more urgent than what was
        already reported for its kind on that line (a strictly more urgent report of the same kind replaces
        the earlier one)."""
        if self._verifiers is None:
            finding = finding.model_copy(update={"kind": self._kind})
        elif finding.kind not in self._verifiers:
            return f"Unknown finding kind {finding.kind!r}: not reported."
        key = (finding.kind, finding.path, finding.line)
        current = self._latest.get(key)
        if current is not None and finding.priority >= current.priority:
            return "Already reported for this line. Keep reviewing."
        if finding.path not in self._reviewable:  # hallucinated or out of scope, not worth a verifier call
            self._record(self._outcome.rejected, key, (finding, OUT_OF_SCOPE))
            return f"{finding.path} is not among the changed files: not reported."
        if finding.kind in ADVISORY_KINDS and not in_delta(
            self._pr, finding.path, finding.start_line or finding.line, finding.line
        ):  # a continued review's advice is on what changed since the last one, not what that one saw
            self._record(self._outcome.rejected, key, (finding, OUTSIDE_DELTA))
            return f"{finding.path}:{finding.line} didn't change since the last review: not reported."
        if finding.confidence < MIN_CONFIDENCE:
            self._record(self._outcome.low_confidence, key, finding)
            return "Below the confidence needed to verify it: not reported."
        if current is None and sum(1 for k, _, _ in self._latest if k == finding.kind) >= self._limit:
            if finding.kind not in ADVISORY_KINDS:
                self._outcome.cut.add(finding.kind)
                self._record(self._outcome.unverified, key, (finding, OVER_CAP))
            return f"You have reported {self._limit} {finding.kind} findings, the most that are checked: not reported."
        if current is not None:  # superseded: its verdict (if any) no longer counts
            self._outcome.unverified[:] = [
                (f, why) for f, why in self._outcome.unverified if (f.kind, f.path, f.line) != key
            ]
            self._outcome.rejected[:] = [
                (f, why) for f, why in self._outcome.rejected if (f.kind, f.path, f.line) != key
            ]
        self._latest[key] = finding
        self._tasks[asyncio.create_task(self._verify(finding))] = finding
        self._progress.note(f"reported: {finding.title}")
        return "Recorded: it is being verified now and will be posted if confirmed. Keep reviewing."

    def _record[T](self, records: list[T], key: tuple[str, str, int], record: T) -> None:
        """Note a finding filtered out without verification, once per (kind, path, line)."""
        if key not in self._filtered:
            self._filtered.add(key)
            records.append(record)

    async def finish(self, findings: Sequence[Finding]) -> None:
        """Verify the final report's findings that weren't reported along the way, and wait for their verdicts
        until the checking cutoff. A candidate still unjudged then is not posted: from a lens that can block
        it is recorded as unchecked, which keeps the review from approving; an advisory one is dropped."""
        for finding in _dedupe(findings):
            self.submit(finding)
        if pending := [task for task in self._tasks if not task.done()]:
            self._progress.set_phase(f"Verifying {len(pending)} candidate finding(s)")
        # A candidate with its verdict in is only being posted: that write completes, so the comment and the
        # record of it can't come apart (a cancelled post that still reached GitHub would be posted twice).
        cut = await until_cutoff(self._deadline, self._tasks, finishing=self._judged)
        # A report a more urgent one replaced isn't a candidate any more: only its replacement counts.
        unjudged = [f for f in map(self._tasks.__getitem__, cut) if self._latest.get((f.kind, f.path, f.line)) is f]
        if not unjudged:
            return
        for finding in unjudged:
            self._outcome.cut.add(finding.kind)
        advisory_only = [f for f in unjudged if f.kind in ADVISORY_KINDS]
        blocking_cut = [f for f in unjudged if f.kind not in ADVISORY_KINDS]
        if advisory_only:
            self._progress.note(f"{len(advisory_only)} {self._kind} candidate(s) not checked in time: dropped")
        for finding in blocking_cut:
            self._progress.note(f"not checked in time: {finding.path}:{finding.line}")
            self._outcome.unverified.append((finding, OUT_OF_TIME))

    def cancel(self) -> None:
        for task in self._tasks:
            task.cancel()

    async def _verify(self, reported: Finding) -> None:
        finding = reported
        key = (finding.kind, finding.path, finding.line)
        checker = self._verifiers[cast(BlockingKind, finding.kind)] if self._verifiers is not None else self._verifier
        label = f"{finding.kind} verifier" if self._verifiers is not None else self._label
        check_kind = cast(AgentKind, finding.kind)
        async with self._slots:
            try:
                watch = self._progress.watch(f"{label} ({finding.path}:{finding.line})")
                prompt = verifier_prompt(self._pr, finding)
                subject = json.dumps([finding.path, finding.line, normal_title(finding.title)])
                verdict = await check_candidate(checker, check_kind, subject, prompt, watch, self._sessions)
            except Exception as error:  # precision first: an unverifiable finding is not posted
                logger.warning("verifying %s:%s failed: %r", finding.path, finding.line, error)
                if self._latest.get(key) is reported:  # not superseded meanwhile
                    self._outcome.unverified.append((finding, f"verification failed: {type(error).__name__}"))
                return
        self._progress.note(f"{'confirmed' if verdict.confirmed else 'rejected'}: {finding.title}")
        if self._latest.get(key) is not reported:
            return  # a more urgent report for this line superseded it while it was being verified
        self._judged.mark()
        if not verdict.confirmed:
            self._outcome.rejected.append((finding, verdict.reason))
            return
        # The verifier read the code too: its corrections win.
        corrections = {"priority": verdict.priority, "explanation": verdict.explanation}
        finding = finding.model_copy(update={k: v for k, v in corrections.items() if v is not None})
        # Dedupe against the same line from either correctness or security, keeping the more urgent one.
        for confirmed in (self._outcome.inline, self._outcome.general):
            if (same := next((f for f in confirmed if same_defect(f, finding)), None)) is not None:
                if finding.priority < same.priority:
                    confirmed.remove(same)
                    self._outcome.merged.append(same)
                else:
                    self._outcome.merged.append(finding)
                    return
            confirmed[:] = [
                f for f in confirmed if (f.kind, f.path, f.line) != (finding.kind, finding.path, finding.line)
            ]
        if place(self._outcome, finding, self._pr.patches.get(finding.path, "")) and self._publish is not None:
            await self._publish(finding)


class _FindingsReport(Protocol):
    @property
    def findings(self) -> Sequence[Finding]: ...


class _PrimaryReport(_FindingsReport, Protocol):
    @property
    def overall_correct(self) -> bool: ...
    @property
    def reviewed(self) -> list[str]: ...


type LensRun[R: _FindingsReport] = Callable[
    [list[FunctionToolset[None]], Callable[[list[ModelMessage]], None]], Awaitable[Ran[R]]
]
"""Starts a lens run with these extra toolsets, and what to call with its history if it resumes after a restart."""


async def _run_judged[R: _FindingsReport](
    judge: Judge, run: LensRun[R], *, label: str, deadline: Deadline | None = None, report_as_you_go: bool = True
) -> Ran[R] | None:
    """Run a lens (with `report_finding` if it reports as it goes), then judge its final report; no verification
    outlives a failure.

    None if the checking cutoff arrived before the lens reported. What it reported along the way is still
    judged, and `label` joins the lenses that were cut off, since it never said what it covered."""
    try:
        result = await before_cutoff(deadline, lambda: run([judge.toolset()] if report_as_you_go else [], judge.replay))
        if result is None and deadline is not None:  # None means its cutoff fired; the second test is for Pyright
            deadline.wrapped_up.add(label)
        await judge.finish(result.output.findings if result else [])
    except BaseException:
        judge.cancel()
        raise
    return result


async def review_lens(
    pr: PullRequestText,
    lens: Agent[None, LensReport],
    verifier: CheckAgent[Verification],
    *,
    kind: LensKind,
    instructions: str | None,
    progress: Progress,
    block_at: int = BLOCK_AT_PRIORITY,
    publish: Publish | None = None,
    capabilities: Sequence[AbstractCapability[None]] = (),
    max_posted: int = MAX_FINDINGS,
    sessions: RoleSessions | None = None,
    deadline: Deadline | None = None,
    recall: str = "",
) -> Outcome:
    """An extra lens (security, DRY) over the current `pr`, checked by its own verifier.

    With a `max_posted` cap, only its best findings are verified (and so posted): it doesn't report as it goes,
    so the cut is made on its ranked final report rather than on whatever it found first. `recall`
    (`recall_prompt`) tells a continued advisory lens what earlier reviews already said."""
    outcome = Outcome(block_at=block_at)
    judge = Judge(
        pr,
        verifier,
        progress,
        outcome,
        kind=kind,
        label=f"{kind} verifier",
        publish=publish,
        limit=max_posted,
        sessions=sessions,
        deadline=deadline,
    )
    report_as_you_go = max_posted >= MAX_FINDINGS
    combined = "\n\n".join(part for part in (instructions, LENS_RULES if report_as_you_go else FOCUS) if part)
    run = await _run_judged(
        judge,
        lambda toolsets, replay: run_role(
            sessions,
            kind,
            lens,
            lambda messages, resuming, recorders: lens.run(
                None
                if resuming
                else finder_prompt(
                    with_recall(lens_prompt(pr), recall), messages, delta=pr.since_last_review is not None
                ),
                message_history=messages,
                workspace=current_workspace(messages),
                instructions=combined,
                toolsets=toolsets,
                capabilities=[*recorders, *capabilities, progress.watch(kind)],
                usage_limits=LENS_LIMITS,
            ),
            on_resume=replay,
        ),
        label=kind,
        deadline=deadline,
        report_as_you_go=report_as_you_go,
    )
    if run is None:
        logger.warning("%s: cut off before its report, %d posted", kind, len(outcome.posted))
        return outcome
    logger.info("%s: %d requests, %d posted", kind, run.usage.requests, len(outcome.posted))
    return outcome


async def _review_primary[R: _PrimaryReport](
    pr: PullRequestText,
    finder: Agent[None, R],
    verifier: CheckAgent[Verification],
    *,
    role: str,
    label: str,
    phase: str,
    instructions: str,
    verifiers: Mapping[BlockingKind, CheckAgent[Verification]] | None = None,
    continuation: Continuation | None = None,
    carried: Carried | None = None,
    sessions: RoleSessions | None = None,
    lens_capabilities: Sequence[AbstractCapability[None]] = (),
    conversation: str | None = None,
    block_at: int = BLOCK_AT_PRIORITY,
    checked: Sequence[Finding] = (),
    progress: Progress | None = None,
    publish: Publish | None = None,
    deadline: Deadline | None = None,
) -> Outcome:
    progress = progress or Progress()
    outcome = Outcome(block_at=block_at)
    for finding in checked:  # proven by a tool, not a model: nothing to verify, so post at once
        if place(outcome, finding, pr.patches.get(finding.path, "")) and publish is not None:
            await publish(finding)
    prompt = lens_prompt(pr)
    if continuation:
        history = continuation.history
        prompt = continuation_prompt(pr, continuation) + "\n\n" + prompt
    else:
        if carried:
            prompt = carried_prompt(carried) + "\n\n" + prompt
        history = await sessions.history(role, finder) if sessions else None
    progress.set_phase("Continuing the last review" if continuation or history else phase)
    judge = Judge(
        pr,
        verifier,
        progress,
        outcome,
        verifiers=verifiers,
        label="verifier",
        publish=publish,
        sessions=sessions,
        deadline=deadline,
    )
    lens_run = await _run_judged(
        judge,
        lambda toolsets, replay: run_role(
            sessions,
            role,
            finder,
            lambda messages, resuming, recorders: finder.run(
                None if resuming else finder_prompt(prompt, messages),
                instructions=instructions,
                toolsets=toolsets,
                message_history=messages,
                capabilities=[*recorders, *lens_capabilities, progress.watch(label)],
                conversation_id=conversation,
                # The history names the last review's checkout; this review has a new one (the new head).
                workspace="new" if continuation else current_workspace(messages),
                usage_limits=LENS_LIMITS,
            ),
            history=history,
            on_resume=replay,
        ),
        label=label,
        deadline=deadline,
    )
    if lens_run is None:
        logger.warning("%s: cut off before its report; %d posted", role, len(outcome.posted))
        return outcome
    report, usage = lens_run.output, lens_run.usage
    outcome.overall_correct, outcome.reviewed = report.overall_correct, report.reviewed
    compacted = compaction_stats(lens_run.all_messages())
    logger.info(
        "%s: finder made %d requests and %d tool calls (compaction cleared %d, deduplicated %d results); "
        "%d found, %d inline, %d general, %d rejected, %d unverified, %d low-confidence",
        role,
        usage.requests,
        usage.tool_calls,
        compacted["cleared"],
        compacted["superseded"],
        len(report.findings),
        len(outcome.inline),
        len(outcome.general),
        len(outcome.rejected),
        len(outcome.unverified),
        len(outcome.low_confidence),
    )
    return outcome


async def review(
    pr: PullRequestText,
    lens: Agent[None, LensReport],
    verifier: CheckAgent[Verification],
    *,
    continuation: Continuation | None = None,
    carried: Carried | None = None,
    sessions: RoleSessions | None = None,
    lens_capabilities: Sequence[AbstractCapability[None]] = (),
    conversation: str | None = None,
    block_at: int = BLOCK_AT_PRIORITY,
    checked: Sequence[Finding] = (),
    progress: Progress | None = None,
    publish: Publish | None = None,
    deadline: Deadline | None = None,
) -> Outcome:
    return await _review_primary(
        pr,
        lens,
        verifier,
        role="correctness",
        label="reviewer",
        phase="Reviewing the change",
        instructions=LENS_RULES,
        continuation=continuation,
        carried=carried,
        sessions=sessions,
        lens_capabilities=lens_capabilities,
        conversation=conversation,
        block_at=block_at,
        checked=checked,
        progress=progress,
        publish=publish,
        deadline=deadline,
    )


async def review_blocking(
    pr: PullRequestText,
    finder: Agent[None, BlockingReport],
    verifiers: Mapping[BlockingKind, CheckAgent[Verification]],
    *,
    instructions: str | None = None,
    continuation: Continuation | None = None,
    carried: Carried | None = None,
    sessions: RoleSessions | None = None,
    lens_capabilities: Sequence[AbstractCapability[None]] = (),
    conversation: str | None = None,
    block_at: int = BLOCK_AT_PRIORITY,
    checked: Sequence[Finding] = (),
    progress: Progress | None = None,
    publish: Publish | None = None,
    deadline: Deadline | None = None,
) -> Outcome:
    """Focused blocking agent: finds correctness and security defects in one repo pass, routing each
    finding to its own independent verifier (`correctness.verifier` or `security.verifier`)."""
    combined = "\n\n".join(part for part in (instructions, LENS_RULES) if part)
    return await _review_primary(
        pr,
        finder,
        verifiers["correctness"],
        role="blocking",
        label="blocking",
        phase="Reviewing correctness & security",
        instructions=combined,
        verifiers=verifiers,
        continuation=continuation,
        carried=carried,
        sessions=sessions,
        lens_capabilities=lens_capabilities,
        conversation=conversation,
        block_at=block_at,
        checked=checked,
        progress=progress,
        publish=publish,
        deadline=deadline,
    )


async def review_advisory(
    pr: PullRequestText,
    finder: Agent[None, AdvisoryReport],
    *,
    kinds: Sequence[AdvisoryKind],
    verifiers: Mapping[AdvisoryKind, CheckAgent[Verification]],
    simplify_checker: CheckAgent[SimplifyVerdict] | None,
    root: Path,
    progress: Progress,
    block_at: int = BLOCK_AT_PRIORITY,
    max_posted: int = 5,
    publish: Publish | None = None,
    capabilities: Sequence[AbstractCapability[None]] = (),
    sessions: RoleSessions | None = None,
    deadline: Deadline | None = None,
    recall: str = "",
) -> Outcome:
    """Focused advisory agent: finds enabled DRY/docs/tests and one-click simplifications in one repo pass,
    then verifies each category with its own independent checker and cap. `recall` (`recall_prompt`) tells a
    continued review what earlier reviews already said."""
    from autoreviewer.review.simplify import SimplifyRun, verify_suggestions

    outcome = Outcome(block_at=block_at)
    run = await before_cutoff(
        deadline,
        lambda: run_role(
            sessions,
            "advisory",
            finder,
            lambda messages, resuming, recorders: finder.run(
                None
                if resuming
                else finder_prompt(
                    with_recall(lens_prompt(pr), recall), messages, delta=pr.since_last_review is not None
                ),
                instructions=FOCUS,
                message_history=messages,
                workspace=current_workspace(messages),
                capabilities=[*recorders, *capabilities, progress.watch("advisory")],
                usage_limits=LENS_LIMITS,
            ),
        ),
    )
    if run is None:
        if deadline is not None:
            deadline.wrapped_up.add("advisory")
        logger.warning("advisory: cut off before its report")
        return outcome

    report = run.output
    judges: list[tuple[AdvisoryKind, Judge, Outcome, list[Finding]]] = []
    for kind in kinds:
        candidates: list[Finding] = [f for f in report.findings if f.kind == kind]
        if candidates:
            sub = Outcome(block_at=block_at)
            judges.append(
                (
                    kind,
                    Judge(
                        pr,
                        verifiers[kind],
                        progress,
                        sub,
                        kind=kind,
                        label=f"{kind} verifier",
                        publish=publish,
                        limit=max_posted,
                        sessions=sessions,
                        deadline=deadline,
                    ),
                    sub,
                    candidates,
                )
            )

    allowed = {change.path for change in pr.reviewable}

    async def _finish_kind(judge: Judge, sub: Outcome, candidates: list[Finding]) -> Outcome:
        try:
            await judge.finish(candidates)
        except BaseException:
            judge.cancel()
            raise
        return sub

    async def _run_simplify() -> SimplifyRun:
        if simplify_checker is None or not report.suggestions:
            return SimplifyRun()
        try:
            return await verify_suggestions(
                report.suggestions,
                pr,
                simplify_checker,
                root,
                progress,
                allowed=allowed,
                sessions=sessions,
                publish=publish,
                deadline=deadline,
            )
        except Exception:
            logger.warning("advisory simplifications failed; posting none", exc_info=True)
            return SimplifyRun()

    async with asyncio.TaskGroup() as group:
        kind_tasks = [group.create_task(_finish_kind(judge, sub, candidates)) for _, judge, sub, candidates in judges]
        simplify_task = group.create_task(_run_simplify())
    for task in kind_tasks:
        outcome.absorb(task.result())
    simplify_run = simplify_task.result()
    for suggestion in simplify_run.posted:
        place(outcome, suggestion, pr.patches.get(suggestion.path, ""))
    outcome.rejected += simplify_run.rejected  # remembered, so a continued review doesn't propose them again
    logger.info(
        "advisory: %d requests, %d finding(s), %d simplification(s)",
        run.usage.requests,
        sum(f.kind != "simplify" for f in outcome.posted),
        len(simplify_run.posted),
    )
    return outcome
