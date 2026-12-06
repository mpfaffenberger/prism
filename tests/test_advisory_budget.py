"""A PR's advisory budget (#79): advisory findings taper off over pushes instead of coming back with each one."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import PostedComment, Repo
from autoreviewer.review.budget import AdvisoryGate, advisory_counts, load_gate
from autoreviewer.review.job import AdvisoryReview, ReviewDeps, review_and_post
from autoreviewer.review.memory import ReviewMemory, conversation_id
from autoreviewer.review.pipeline import Outcome
from autoreviewer.review.posting import Publisher, answer_markers, fingerprint, inline_comment
from autoreviewer.review.schemas import AdvisoryFinding, AdvisoryReport, Finding, Verification
from autoreviewer.web.config import DEFAULT_ADVISORY_BUDGET, Settings, advisory_budget_from
from autoreviewer.web.routing import PullRequestUpdated
from tests.review_fakes import BOT, FakeGitHub, GitRepo, LocalSource, add_commit, git, job_deps

pytestmark = pytest.mark.anyio

REPO = Repo(1, "o", "r")


def advice(line: int, *, kind: str = "dry", priority: int = 2, path: str = "a.py", start: int | None = None) -> Finding:
    return Finding(
        path=path,
        line=line,
        priority=priority,
        confidence=9,
        title=f"{kind} at {line}",
        explanation="x",
        kind=kind,  # type: ignore[arg-type]
        start_line=start,
    )


def comment(finding: Finding, id: int, *, reply_to: int | None = None) -> PostedComment:
    body = inline_comment(finding, head_sha="old", block_at=1).body
    return PostedComment(finding.path, finding.line, body, id, reply_to)


def test_counts_only_the_bots_advisory_finding_comments_by_kind() -> None:
    comments = [
        comment(advice(1), 1),
        comment(advice(2), 2),
        comment(advice(3, kind="simplify"), 3),
        comment(advice(4, kind="correctness", priority=1), 4),  # blocking: never budgeted
        comment(advice(5), 5, reply_to=1),  # a reply isn't a finding
        PostedComment("a.py", 6, "a plain answer", 6),
        PostedComment("a.py", None, comment(advice(7), 7).body, 7),  # outdated: posted all the same
        comment(advice(8), 8),
        PostedComment("a.py", 8, "No longer applies.\n\n" + answer_markers(8, withdrawn=True), 9, 8),  # withdrawn
    ]
    assert advisory_counts(comments) == Counter({"dry": 4, "simplify": 1})


def test_each_advisory_category_posts_at_most_its_budget_over_the_prs_life() -> None:
    gate = AdvisoryGate(3, Counter({"dry": 2}))
    assert gate.admit(advice(1)) is True  # the third dry finding
    assert gate.admit(advice(2)) is False  # the fourth
    assert gate.admit(advice(2, kind="docs")) is True  # its own budget
    assert gate.admit(advice(9, kind="correctness", priority=3)) is True  # blocking kinds are never held back
    # Asking again changes nothing, and takes nothing more from the budget.
    assert gate.admit(advice(1)) is True and gate.admit(advice(2)) is False
    assert gate.used == Counter({"dry": 3, "docs": 1})


def test_no_lifetime_cap_when_the_budget_is_off() -> None:
    gate = AdvisoryGate(None, Counter({"dry": 500}))
    assert gate.admit(advice(1))


def test_a_budget_of_zero_posts_no_advice() -> None:
    """0 is a budget, not "off" (None)."""
    gate = AdvisoryGate(0)
    assert gate.admit(advice(1)) is False
    assert gate.admit(advice(1, kind="correctness", priority=3)) is True


def test_after_the_first_round_only_urgent_advice_or_lines_the_latest_push_changed() -> None:
    gate = AdvisoryGate(10, later_round=True, fresh={"a.py": frozenset({4, 5})})
    assert gate.admit(advice(4)) is True  # P2 on a changed line
    assert gate.admit(advice(7)) is False  # P2 on old code
    assert gate.admit(advice(7, priority=1)) is True  # P1 anywhere
    assert gate.admit(advice(7, path="b.py")) is False  # a file the push didn't touch
    assert gate.admit(advice(9, kind="simplify", start=5)) is True  # a suggestion spanning a changed line
    assert gate.admit(advice(7, kind="lint", priority=3)) is True  # ruff-proven: an unused import no push touched
    # Can't tell what the push changed: only P0/P1.
    unknown = AdvisoryGate(10, later_round=True)
    assert unknown.admit(advice(4)) is False and unknown.admit(advice(4, priority=0)) is True


def test_the_first_round_posts_advice_anywhere() -> None:
    assert AdvisoryGate(10).admit(advice(7, priority=3))


def test_hold_back_moves_refused_advice_out_of_the_verdict_but_keeps_it_reported() -> None:
    head = "h" * 40
    already = advice(1)
    gate = AdvisoryGate(1, Counter({"dry": 1}))  # budget used up
    blocking = advice(2, kind="correctness", priority=1)
    over = advice(3)
    general = advice(50, kind="docs")
    outside = advice(60)  # outside the hunks: never seen by the publisher, only here
    outcome = Outcome(inline=[already, blocking, over], general=[general, outside])
    gate.head_sha, gate.posted = head, {fingerprint(head, already): 2}
    gate.hold_back(outcome)
    assert outcome.inline == [already, blocking]  # its comment exists already, and blocking stays
    assert outcome.general == [general]  # docs has its own budget
    assert outcome.held_back == [over, outside]
    assert over in outcome.reported  # never makes an old thread of its kind look fixed


def test_hold_back_admits_the_most_urgent_first() -> None:
    gate = AdvisoryGate(1)
    low, high = advice(1, priority=3), advice(2, priority=2)
    outcome = Outcome(inline=[low, high])
    gate.hold_back(outcome)
    assert outcome.inline == [high] and outcome.held_back == [low]


def test_hold_back_admits_by_urgency_across_inline_and_general() -> None:
    gate = AdvisoryGate(1)
    inline, general = advice(1, priority=3), advice(50, priority=1)
    outcome = Outcome(inline=[inline], general=[general])
    gate.hold_back(outcome)
    assert outcome.general == [general] and outcome.inline == [] and outcome.held_back == [inline]


def test_hold_back_admits_the_more_confident_of_equally_urgent_findings() -> None:
    gate = AdvisoryGate(1)
    confident, shakier = advice(1), advice(2).model_copy(update={"confidence": 4})
    outcome = Outcome(inline=[shakier, confident])
    gate.hold_back(outcome)
    assert outcome.inline == [confident] and outcome.held_back == [shakier]


async def test_publisher_never_posts_what_the_gate_refuses(repo: GitRepo) -> None:
    github = FakeGitHub(repo)
    gate = AdvisoryGate(1)
    publisher = Publisher(github, REPO, 7, head_sha=repo.head, author=BOT, block_at=1, admit=gate.admit)
    await publisher(advice(1, path="stats.py"))
    await publisher(advice(2, path="stats.py"))
    assert len(github.review_comments) == 1
    assert publisher.findings == [advice(1, path="stats.py")]


async def test_load_gate_counts_the_prs_comments_and_tells_a_later_round(repo: GitRepo) -> None:
    github = FakeGitHub(repo)
    publisher = Publisher(github, REPO, 7, head_sha=repo.base, author=BOT, block_at=1)
    await publisher(advice(1, path="stats.py"))
    first = await load_gate(github, REPO, 7, head_sha=repo.base, author=BOT, budget=10)
    assert first.used == Counter({"dry": 1}) and not first.later_round  # no review of another commit yet
    github.reviews.append({"author": BOT, "commit_sha": repo.base, "event": "APPROVE", "body": ""})
    assert not (await load_gate(github, REPO, 7, head_sha=repo.base, author=BOT, budget=10)).later_round
    assert (await load_gate(github, REPO, 7, head_sha=repo.head, author=BOT, budget=10)).later_round


@pytest.mark.parametrize("failing", ["fail_posted_comments", "fail_posted_reviews"])
async def test_load_gate_limits_advice_to_p0_p1_when_github_cant_be_read(repo: GitRepo, failing: str) -> None:
    github = FakeGitHub(repo)
    publisher = Publisher(github, REPO, 7, head_sha=repo.head, author=BOT, block_at=1)
    await publisher(advice(1, path="stats.py"))  # a comment the failed read can't count
    setattr(github, failing, 1)
    gate = await load_gate(github, REPO, 7, head_sha=repo.head, author=BOT, budget=1)
    assert gate.later_round and gate.used == Counter()
    assert not gate.admit(advice(1)) and gate.admit(advice(1, priority=1))
    assert not gate.admit(advice(2, priority=1))  # the budget still holds


def test_the_budget_setting() -> None:
    assert advisory_budget_from({}) == DEFAULT_ADVISORY_BUDGET == 10
    assert advisory_budget_from({"PRISM_ADVISORY_BUDGET": " 4 "}) == 4
    assert advisory_budget_from({"PRISM_ADVISORY_BUDGET": "0"}) == 0
    assert advisory_budget_from({"PRISM_ADVISORY_BUDGET": "off"}) is None
    with pytest.raises(ValueError, match="PRISM_ADVISORY_BUDGET"):
        advisory_budget_from({"PRISM_ADVISORY_BUDGET": "ten"})
    assert Settings.advisory_budget == DEFAULT_ADVISORY_BUDGET


def test_the_bot_reads_its_budget_from_its_env() -> None:
    env = {"GITHUB_APP_ID": "1", "GITHUB_APP_SLUG": "s", "GITHUB_WEBHOOK_SECRET": "w", "BOODLETON_API_KEY": "b",
           "PRISM_PRIVATE_KEY_PATH": __file__}  # fmt: skip
    assert Settings.from_env(env).advisory_budget == 10
    assert Settings.from_env({**env, "PRISM_ADVISORY_BUDGET": "3"}).advisory_budget == 3
    assert Settings.from_env({**env, "PRISM_ADVISORY_BUDGET": "off"}).advisory_budget is None


# End to end: two pushes, through the job.


def _report(lines: list[int]) -> Agent[None, AdvisoryReport]:
    report = AdvisoryReport(
        findings=[
            AdvisoryFinding(
                kind="dry", path="a.py", line=n, priority=2, confidence=9, title=f"Dup {n}", explanation="x"
            )
            for n in lines
        ],
        suggestions=[],
        reviewed=["a.py"],
    )

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report.model_dump())])

    return Agent(FunctionModel(respond), output_type=AdvisoryReport)


def _confirm() -> Agent[None, Verification]:
    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        verdict: dict[str, Any] = Verification(confirmed=True, reason="checked").model_dump()
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, verdict)])

    return Agent(FunctionModel(respond), output_type=Verification)


def _repo(root: Path) -> GitRepo:
    path = root / "repo"
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "uploadpack.allowAnySHA1InWant", "true")
    (path / "a.py").write_text("v0 = 0\n")
    git(path, "add", "-A")
    git(path, "commit", "-qm", "base")
    base = git(path, "rev-parse", "HEAD")
    (path / "a.py").write_text("".join(f"v{i} = {i}\n" for i in range(1, 9)))
    git(path, "add", "-A")
    git(path, "commit", "-qm", "head")
    return GitRepo(path, base, git(path, "rev-parse", "HEAD"))


def _deps(github: FakeGitHub, tmp_path: Path, lines: list[int], *, budget: int) -> ReviewDeps:
    advisory = AdvisoryReview(
        finder=_report(lines), kinds=("dry",), verifiers={"dry": _confirm()}, simplify_checker=None, max_posted=5
    )
    (tmp_path / "work").mkdir(exist_ok=True)
    return replace(
        job_deps(github, tmp_path / "work", []),
        source=LocalSource(github.repo),
        advisory=lambda _w: advisory,
        memory=ReviewMemory(tmp_path / "steps"),
        advisory_budget=budget,
    )


async def test_the_first_round_posts_within_the_budget(tmp_path: Path) -> None:
    github = FakeGitHub(_repo(tmp_path))
    result = await review_and_post(
        _deps(github, tmp_path, [1, 2, 3, 4], budget=3), PullRequestUpdated(1, "o", "r", 7, github.repo.head)
    )
    assert len(github.review_comments) == 3  # 5 a round, but 3 over the PR's life
    assert "1 advisory finding(s) held back by the PR's advisory budget" in result.summary
    assert len(github.reviews) == 1 and github.reviews[0]["comments"] == []  # nor posted with the verdict
    remembered = ReviewMemory(tmp_path / "steps").last(conversation_id(REPO, 7))
    assert remembered is not None and len(remembered.findings) == 3  # nor remembered as posted


async def test_a_budget_of_zero_posts_no_advice_end_to_end(tmp_path: Path) -> None:
    github = FakeGitHub(_repo(tmp_path))
    await review_and_post(
        _deps(github, tmp_path, [1, 2], budget=0), PullRequestUpdated(1, "o", "r", 7, github.repo.head)
    )
    assert github.review_comments == [] and github.reviews[0]["comments"] == []


async def test_a_later_push_posts_advice_only_on_lines_it_changed(tmp_path: Path) -> None:
    """PR #65's pattern: every push brought a fresh round of advice on code that was there all along."""
    repo = _repo(tmp_path)
    github = FakeGitHub(repo)
    await review_and_post(_deps(github, tmp_path, [1, 2], budget=10), PullRequestUpdated(1, "o", "r", 7, repo.head))
    assert len(github.review_comments) == 2

    # The push changes lines 2 and 8; the finder now also reports old lines 5 and 6, and changed line 8.
    head = add_commit(repo, {"a.py": "".join(f"v{i} = {i * (10 if i in (2, 8) else 1)}\n" for i in range(1, 9))})
    github.repo = GitRepo(repo.path, repo.base, head)
    deps = _deps(github, tmp_path, [1, 2, 5, 6, 8], budget=10)
    await review_and_post(deps, PullRequestUpdated(1, "o", "r", 7, head))
    new = [c["comment"].line for c in github.review_comments if c["commit_sha"] == head]
    assert new == [8]  # 1 and 2 are already on the PR; 5 and 6 are old code, after the first round


async def test_a_later_round_that_cant_continue_posts_only_urgent_advice(tmp_path: Path) -> None:
    """No continued review (here: no memory; in production, a force-push or a new prompt): what changed since the
    last review can't be told, so after the first round only P0/P1 advice is posted."""
    repo = _repo(tmp_path)
    github = FakeGitHub(repo)
    await review_and_post(_deps(github, tmp_path, [1], budget=10), PullRequestUpdated(1, "o", "r", 7, repo.head))
    head = add_commit(repo, {"a.py": "".join(f"v{i} = {i * (10 if i == 8 else 1)}\n" for i in range(1, 9))})
    github.repo = GitRepo(repo.path, repo.base, head)
    deps = replace(_deps(github, tmp_path, [8], budget=10), memory=None)
    await review_and_post(deps, PullRequestUpdated(1, "o", "r", 7, head))
    assert [c for c in github.review_comments if c["commit_sha"] == head] == []
    assert github.reviews[-1]["comments"] == []


async def test_the_budget_never_holds_back_blocking_findings(repo: GitRepo, tmp_path: Path) -> None:
    github = FakeGitHub(repo)
    found = {"path": "stats.py", "line": 5, "priority": 3, "confidence": 9, "title": "Mean is off", "explanation": ""}
    deps = replace(job_deps(github, tmp_path, [found]), advisory_budget=0)
    await review_and_post(deps, PullRequestUpdated(1, "o", "r", 7, repo.head))
    assert any("Mean is off" in c["comment"].body for c in github.review_comments)


async def test_a_later_round_still_posts_an_unused_import_no_push_touched(repo: GitRepo, tmp_path: Path) -> None:
    """Deleting an import's last use leaves its line untouched: ruff's finding still passes the later-round rule."""
    base = add_commit(repo, {"util.py": "import os\n\nSEP = os.sep\n"})
    first = add_commit(repo, {"other.py": "A = 1\n"})
    github = FakeGitHub(replace(repo, base=base, head=first))
    await review_and_post(job_deps(github, tmp_path, []), PullRequestUpdated(1, "o", "r", 7, first))
    assert github.review_comments == []
    second = add_commit(repo, {"util.py": "import os\n\nSEP = '/'\n"})
    github.repo = replace(repo, base=base, head=second)
    deps = replace(job_deps(github, tmp_path, []), source=LocalSource(github.repo))
    await review_and_post(deps, PullRequestUpdated(1, "o", "r", 7, second))
    [comment] = [c["comment"] for c in github.review_comments if c["commit_sha"] == second]
    assert (comment.path, comment.line) == ("util.py", 1) and "(lint" in comment.body
