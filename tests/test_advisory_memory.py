"""The advisory lenses' continuation: a continued review tells them what earlier reviews posted (and how those threads
stand on GitHub now), rejected, or couldn't verify, so each push doesn't bring a fresh crop of advice."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import PostedComment, PullRequestState, Repo, ReviewThread
from autoreviewer.review.agents import blocking_agent
from autoreviewer.review.diff import ChangedPath
from autoreviewer.review.job import (
    MAX_REMEMBERED_REJECTED,
    RECALLED_KINDS,
    AdvisoryReview,
    BlockingReview,
    Lens,
    Reviewed,
    _prior_review,  # pyright: ignore[reportPrivateUsage]
    review_change,
)
from autoreviewer.review.memory import PriorReview, ReviewMemory, conversation_id
from autoreviewer.review.pipeline import (
    MAX_RECALLED,
    OUT_OF_SCOPE,
    OUTSIDE_DELTA,
    Continuation,
    EarlierThread,
    Outcome,
    PullRequestText,
    continuation_prompt,
    recall_prompt,
    review_lens,
)
from autoreviewer.review.posting import earlier_threads, inline_comment, read_earlier_threads
from autoreviewer.review.progress import Progress
from autoreviewer.review.render import comment_body, posted_title
from autoreviewer.review.schemas import (
    AdvisoryFinding,
    AdvisoryReport,
    BlockingReport,
    Finding,
    SimplifyVerdict,
    Suggestion,
    Verification,
)
from autoreviewer.review.simplify import CHECKER_REJECTED, suggest
from autoreviewer.review.workspace import Workspace
from tests.review_fakes import BOT, FakeGitHub, GitRepo, add_commit, git, lens_agents, simplifier
from tests.review_fakes import LocalSource as Source
from tests.review_fakes import agents as correctness

pytestmark = pytest.mark.anyio

REPO = Repo(1, "o", "r")
HEAD = "h" * 40


def _finding(
    kind: str, path: str = "a.py", line: int = 1, title: str = "Repeated parsing", priority: int = 2
) -> Finding:
    return Finding.model_construct(
        kind=kind, path=path, line=line, title=title, priority=priority, confidence=9, explanation="e"
    )


def _comment(cid: int, finding: Finding, *, line: int | None, reply_to: int | None = None) -> PostedComment:
    body = inline_comment(finding, head_sha=HEAD, block_at=1).body if reply_to is None else "a reply"
    return PostedComment(finding.path, line, body, cid, reply_to)


def _thread(root: int, *, resolved: bool = False, settled: bool = False) -> ReviewThread:
    return ReviewThread(f"T{root}", root, resolved, f"N{root}", settled, settled)


def test_each_thread_is_fixed_declined_or_open_by_its_resolution_and_whether_its_code_changed() -> None:
    comments = [
        _comment(1, _finding("dry", title="Fixed one"), line=None),  # resolved after its code changed
        _comment(2, _finding("docs", title="Resolved as is"), line=4),  # resolved, code unchanged
        _comment(3, _finding("tests", title="Answered"), line=5),  # the author replied, code unchanged
        _comment(4, _finding("dry", title="Still open"), line=6),
        _comment(5, _finding("dry", title="Moved on"), line=None),  # code changed, nobody resolved it
        _comment(6, _finding("simplify", title="Inline the loop"), line=None),  # settled by the bot
        _comment(7, _finding("correctness", title="Blocking", priority=1), line=8),  # not advisory
        _comment(8, _finding("tests", title="Answered"), line=None, reply_to=3),
    ]
    threads = [_thread(1, resolved=True), _thread(2, resolved=True), _thread(6, settled=True)]
    found = earlier_threads(comments, threads, replied={3, 5}, kinds=RECALLED_KINDS)
    assert [(t.kind, t.title, t.line, t.state) for t in found] == [
        ("dry", "Fixed one", None, "fixed"),
        ("docs", "Resolved as is", 4, "declined"),
        ("tests", "Answered", 5, "declined"),
        ("dry", "Still open", 6, "open"),
        ("dry", "Moved on", None, "open"),
        ("simplify", "Inline the loop", None, "fixed"),
    ]


def test_a_simplifications_title_is_read_only_when_unranked_titles_are_asked_for() -> None:
    body = comment_body(_finding("simplify", title="Inline the loop"), blocking=False)
    assert posted_title(body) is None  # withdrawals() reads ranked findings only
    assert posted_title(body, ranked=False) == "Inline the loop"
    ranked = comment_body(_finding("dry", title="Repeated"), blocking=False)
    assert posted_title(ranked) == posted_title(ranked, ranked=False) == "Repeated"


def test_a_finding_the_bot_withdrew_in_its_thread_is_declined() -> None:
    root = _comment(1, _finding("docs", title="Missing docstring"), line=3)
    body = "Fair: it is documented.\n\n<!-- autoreviewer:answers 2 -->\n<!-- autoreviewer:withdrawn -->"
    answer = PostedComment("a.py", 3, body, 3, 1)
    [thread] = earlier_threads([root, answer], [], replied=set(), kinds=RECALLED_KINDS)
    assert thread.state == "declined"


async def test_the_threads_are_read_from_github_with_replies_by_anyone_else() -> None:
    github = FakeGitHub(GitRepo(Path("."), "b" * 40, HEAD))
    for finding in (_finding("docs", title="Docs"), _finding("dry", line=2, title="Dry")):
        github.review_comments.append(
            {"commit_sha": HEAD, "comment": inline_comment(finding, head_sha=HEAD, block_at=1), "author": BOT}
        )
    github.say("author", 1, "Won't do: this is temporary.")
    github.say(BOT, 2, "noted")
    found = await read_earlier_threads(github, REPO, 7, author=BOT, kinds=RECALLED_KINDS)
    assert [(t.title, t.state) for t in found] == [("Docs", "declined"), ("Dry", "open")]


def _prior(**rows: list[dict[str, object]]) -> PriorReview:
    return PriorReview(run_id="r", head_sha="a" * 40, base_sha="b" * 40, version="v", **rows)  # type: ignore[arg-type]


def test_the_recall_names_each_state_for_the_lens_kinds_and_files_only() -> None:
    prior = _prior(
        findings=[{"kind": "dry", "path": "a.py", "line": 3, "title": "[P2] Posted"}],
        dropped=[
            {"kind": "dry", "path": "a.py", "line": 9, "title": "Not really duplicated", "reason": "they differ"},
            {"kind": "docs", "path": "a.py", "line": 9, "title": "Another lens's", "reason": "no"},
            {"kind": "dry", "path": "z.py", "line": 9, "title": "Out of scope", "reason": "no"},
            {"path": "a.py", "line": 9, "title": "Blocking, from before kinds", "reason": "no"},
        ],
        unverified=[{"kind": "dry", "path": "a.py", "line": 4, "title": "Never judged"}],
    )
    threads = [
        EarlierThread("dry", "a.py", None, "Was fixed", "fixed"),
        EarlierThread("dry", "a.py", 7, "Was declined", "declined"),
        EarlierThread("dry", "a.py", 8, "Is open", "open"),
        EarlierThread("docs", "a.py", 8, "Docs thread", "open"),
    ]
    text = recall_prompt(prior, threads, kinds=("dry",), paths={"a.py"})
    assert "- [dry] a.py (outdated) Was fixed" in text
    assert "- [dry] a.py:7 Was declined" in text
    assert "- [dry] a.py:8 Is open" in text
    assert "- [dry] a.py:9 Not really duplicated: they differ" in text
    assert "- [dry] a.py:4 Never judged" in text
    assert "Don't report again" in text
    assert "- ... and" not in text  # under the cap: nothing left out
    for absent in ("Docs thread", "Another lens's", "Out of scope", "Blocking, from before kinds", "Posted"):
        assert absent not in text  # GitHub's threads stand in for what was posted
    assert text.index("Fixed") < text.index("Declined") < text.index("Still open") < text.index("Rejected")

    unreadable = recall_prompt(prior, None, kinds=("dry",), paths={"a.py"})
    assert "- [dry] a.py:3 [P2] Posted" in unreadable and "Was fixed" not in unreadable
    assert recall_prompt(prior, threads, kinds=("tests",), paths={"a.py"}) == ""


def test_each_recalled_section_is_capped_with_a_count_of_the_rest() -> None:
    many = [EarlierThread("dry", "a.py", i, f"Advice {i}", "declined") for i in range(MAX_RECALLED + 5)]
    few = [EarlierThread("dry", "a.py", i, f"Open {i}", "open") for i in range(MAX_RECALLED)]
    text = recall_prompt(_prior(), [*many, *few], kinds=("dry",), paths={"a.py"})
    declined, _, still_open = text.partition("## Still open")
    assert sum(line.startswith("- [dry] ") for line in declined.splitlines()) == MAX_RECALLED
    assert declined.rstrip().endswith("- ... and 5 more")
    assert sum(line.startswith("- [dry] ") for line in still_open.splitlines()) == MAX_RECALLED
    assert "more" not in still_open  # at the cap, nothing left out


def test_the_blocking_continuation_lists_only_its_own_findings() -> None:
    prior = _prior(
        findings=[
            {"kind": "correctness", "path": "a.py", "line": 1, "title": "[P1] Off by one"},
            {"kind": "dry", "path": "a.py", "line": 2, "title": "[P2] Repeated"},
            {"path": "a.py", "line": 3, "title": "[P0] From before kinds"},
        ],
        dropped=[{"kind": "docs", "path": "a.py", "line": 2, "title": "Docstring", "reason": "fine"}],
        unverified=[
            {"kind": "correctness", "path": "a.py", "line": 4, "title": "Blocking one"},
            {"kind": "dry", "path": "a.py", "line": 5, "title": "Advisory one"},
        ],
    )
    pr = PullRequestText("t", "", [], [], {})
    text = continuation_prompt(pr, Continuation(prior, [], HEAD, []))
    assert "Off by one" in text and "From before kinds" in text and "Blocking one" in text
    assert "Advisory one" not in text
    assert "Repeated" not in text and "Docstring" not in text and "rejected last time" not in text


def test_rejected_advice_is_remembered_and_carried_until_reported_again() -> None:
    outcome = Outcome(
        inline=[_finding("docs", title="Posted docs")],
        rejected=[
            (_finding("dry", title="New rejection"), "same code, different meaning"),
            (_finding("tests", path="z.py", title="Out of scope"), OUT_OF_SCOPE),
            (_finding("correctness", title="Not a bug"), "fine"),
            (_finding("lint", title="Lint"), "fine"),
        ],
        unverified=[(_finding("tests", title="Verifier died"), "verification failed: RuntimeError")],
        low_confidence=[_finding("dry", line=5, title="Judged again")],
    )
    carried: list[dict[str, object]] = [
        {"kind": "dry", "path": "a.py", "line": 9, "title": "Older rejection", "reason": "r"},
        {"kind": "dry", "path": "a.py", "line": 2, "title": "Judged  again", "reason": "r"},  # reported again
        {"kind": "correctness", "path": "a.py", "line": 9, "title": "Blocking ones aren't carried", "reason": "r"},
    ]
    kinds = frozenset({"correctness", "security"} | RECALLED_KINDS)
    remembered = _prior_review("r", HEAD, "b" * 40, "v", outcome, kinds=kinds, carried=carried)
    assert remembered.findings == [{"kind": "docs", "path": "a.py", "line": 1, "title": "[P2] Posted docs"}]
    assert [(r["kind"], r["title"]) for r in remembered.dropped] == [
        ("correctness", "Not a bug"),
        ("dry", "New rejection"),
        ("dry", "Older rejection"),
    ]
    assert remembered.unverified == [{"kind": "tests", "path": "a.py", "line": 1, "title": "Verifier died"}]

    # Named again this time, but out of this review's scope: no verdict, so the earlier one is kept.
    # So is one on lines that didn't change since the last review (#84): neither is remembered as a rejection.
    older = [{"kind": "dry", "path": "b.py", "line": 9, "title": "Older rejection", "reason": "r"}]
    for unjudged in (OUT_OF_SCOPE, OUTSIDE_DELTA):
        rescoped = Outcome(rejected=[(_finding("dry", path="b.py", title="Older rejection"), unjudged)])
        kept = _prior_review("r", HEAD, "b" * 40, "v", rescoped, kinds=kinds, carried=older)
        assert kept.dropped == older

    many = [{"kind": "dry", "path": "a.py", "line": i, "title": f"Old {i}", "reason": "r"} for i in range(100)]
    capped = _prior_review("r", HEAD, "b" * 40, "v", outcome, kinds=kinds, carried=many)
    advisory = [r for r in capped.dropped if r["kind"] == "dry"]
    assert len(advisory) == MAX_REMEMBERED_REJECTED and advisory[0]["title"] == "New rejection"


def _repo(root: Path) -> GitRepo:
    path = root / "repo"
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "uploadpack.allowAnySHA1InWant", "true")
    (path / "a.py").write_text("a = 1\n")
    (path / "b.py").write_text("b = 1\n")
    git(path, "add", "-A")
    git(path, "commit", "-qm", "base")
    base = git(path, "rev-parse", "HEAD")
    (path / "a.py").write_text("a = 2\nparse = int\nparse2 = int\n")
    (path / "b.py").write_text("b = int(2)\n")
    git(path, "add", "-A")
    git(path, "commit", "-qm", "head")
    return GitRepo(path, base, git(path, "rev-parse", "HEAD"))


def _prompts(messages: list[ModelMessage]) -> str:
    return "\n".join(
        str(p.content)
        for m in messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, UserPromptPart)
    )


def _scripted(output: BaseModel, seen: list[str]) -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(_prompts(messages))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, output.model_dump())])

    return FunctionModel(respond)


def _verdict(confirmed: bool, reason: str) -> Agent[None, Verification]:
    return Agent(_scripted(Verification(confirmed=confirmed, reason=reason), []), output_type=Verification)


async def test_a_continued_review_tells_the_advisory_agent_what_earlier_reviews_said(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    github = FakeGitHub(repo)
    memory = ReviewMemory(tmp_path / "memory")
    blocking_prompts: list[str] = []
    advisory_prompts: list[str] = []
    reports = [
        AdvisoryReport(
            findings=[
                AdvisoryFinding(
                    kind="dry",
                    path="a.py",
                    line=2,
                    priority=2,
                    confidence=9,
                    title="Two parsers",
                    explanation="parse and parse2 are the same",
                ),
                AdvisoryFinding(
                    kind="docs",
                    path="a.py",
                    line=1,
                    priority=2,
                    confidence=9,
                    title="Document a",
                    explanation="a has no docs",
                ),
            ],
            suggestions=[
                Suggestion(
                    path="b.py", start_line=1, end_line=1, replacement="b = 2", title="Tighter b", explanation="shorter"
                )
            ],
            reviewed=["a.py", "b.py"],
        ),
        AdvisoryReport(findings=[], suggestions=[], reviewed=["a.py"]),
    ]

    def blocking(workspace: Workspace) -> BlockingReview:
        report = BlockingReport(findings=[], overall_correct=True, reviewed=[])
        return BlockingReview(
            finder=blocking_agent(_scripted(report, blocking_prompts), workspace),
            verifiers={"correctness": _verdict(True, "ok"), "security": _verdict(True, "ok")},
        )

    def advisory(_workspace: Workspace) -> AdvisoryReview:
        report = reports[len(advisory_prompts)]
        return AdvisoryReview(
            finder=Agent(_scripted(report, advisory_prompts), output_type=AdvisoryReport),
            kinds=("dry", "docs"),
            verifiers={"dry": _verdict(False, "the two differ in intent"), "docs": _verdict(True, "missing")},
            simplify_checker=Agent(
                _scripted(SimplifyVerdict(confirmed=False, reason="spacing only"), []), output_type=SimplifyVerdict
            ),
        )

    async def review_at(head: str) -> Reviewed:
        state = PullRequestState(head, repo.base, "open", False, "Parsers", "")
        result = await review_change(
            reader=github, source=Source(repo), agents=Mock(), blocking=blocking, advisory=advisory,
            work_dir=tmp_path, repo=REPO, number=9, state=state, head_sha=head, memory=memory,
            lens_version="v",
            earlier=lambda: read_earlier_threads(github, REPO, 9, author=BOT, kinds=RECALLED_KINDS),
        )  # fmt: skip
        assert isinstance(result, Reviewed) and result.remember is not None
        memory.remember(conversation_id(REPO, 9), result.remember)
        return result

    first = await review_at(repo.head)
    assert [f.title for f in first.outcome.posted] == ["Document a"]
    assert "What earlier reviews" not in advisory_prompts[0]
    remembered = first.remember
    assert remembered is not None
    assert {(r["kind"], r["title"]) for r in remembered.dropped} == {
        ("dry", "Two parsers"),
        ("simplify", "Tighter b"),
    }
    assert any(r["reason"] == CHECKER_REJECTED for r in remembered.dropped)

    # Its docs finding was posted, and the author resolved the thread without touching the code.
    posted = inline_comment(first.outcome.posted[0], head_sha=repo.head, block_at=1)
    github.review_comments.append({"commit_sha": repo.head, "comment": posted, "author": BOT})
    github.resolved_threads.add("T1")

    head = add_commit(repo, {"a.py": "a = 3\nparse = int\nparse2 = int\n"})
    second = await review_at(head)
    recall = advisory_prompts[1]
    assert "Declined" in recall and "- [docs] a.py:1 Document a" in recall
    assert "- [dry] a.py:2 Two parsers: the two differ in intent" in recall
    assert "Tighter b" not in recall  # b.py didn't change: out of this review's scope
    assert "Two parsers" not in blocking_prompts[-1] and "Document a" not in blocking_prompts[-1]
    assert second.remember is not None
    # Not reported again, so the rejections stay remembered for the next push.
    assert {(r["kind"], r["title"]) for r in second.remember.dropped} == {
        ("dry", "Two parsers"),
        ("simplify", "Tighter b"),
    }


@pytest.mark.parametrize("how", ["continued", "carried"])
async def test_a_continued_review_recalls_the_last_posts_when_github_cant_be_read(tmp_path: Path, how: str) -> None:
    """Carried too: a new prompt or model starts a new blocking conversation, but the advice is still recalled."""
    repo = _repo(tmp_path)
    github = FakeGitHub(repo)
    memory = ReviewMemory(tmp_path / "memory")
    prompts: list[str] = []
    blocking_prompts: list[str] = []
    report = AdvisoryReport(
        findings=[
            AdvisoryFinding(
                kind="docs", path="a.py", line=1, priority=2, confidence=9, title="Document a", explanation="e"
            )
        ],
        suggestions=[],
        reviewed=["a.py"],
    )

    def blocking(workspace: Workspace) -> BlockingReview:
        empty = BlockingReport(findings=[], overall_correct=True, reviewed=[])
        return BlockingReview(
            finder=blocking_agent(_scripted(empty, blocking_prompts), workspace),
            verifiers={"correctness": _verdict(True, "ok"), "security": _verdict(True, "ok")},
        )

    def advisory(_workspace: Workspace) -> AdvisoryReview:
        return AdvisoryReview(
            finder=Agent(_scripted(report, prompts), output_type=AdvisoryReport),
            kinds=("docs",),
            verifiers={"docs": _verdict(True, "missing")},
        )

    async def unreadable() -> list[EarlierThread]:
        raise RuntimeError("GraphQL: rate limited")

    async def review_at(head: str, version: str = "v") -> Reviewed:
        state = PullRequestState(head, repo.base, "open", False, "Parsers", "")
        result = await review_change(
            reader=github, source=Source(repo), agents=Mock(), blocking=blocking, advisory=advisory,
            work_dir=tmp_path, repo=REPO, number=9, state=state, head_sha=head, memory=memory,
            lens_version=version, earlier=unreadable,
        )  # fmt: skip
        assert isinstance(result, Reviewed) and result.remember is not None
        memory.remember(conversation_id(REPO, 9), result.remember)
        return result

    await review_at(repo.head)
    await review_at(
        add_commit(repo, {"a.py": "a = 3\nparse = int\nparse2 = int\n"}), "v" if how == "continued" else "v2"
    )
    assert "## Posted by the last review" in prompts[1] and "- [docs] a.py:1 [P2] Document a" in prompts[1]
    if how == "carried":
        assert "# An earlier review of this pull request" in blocking_prompts[-1]
        assert "Document a" not in blocking_prompts[-1]  # advice is the advisory lens's to recall, not the finder's


async def test_the_separate_simplifiers_rejections_are_remembered_and_recalled(tmp_path: Path) -> None:
    repo = _repo(tmp_path)
    memory = ReviewMemory(tmp_path / "memory")
    proposals: list[str] = []
    cut = {"path": "a.py", "start_line": 2, "end_line": 3, "replacement": "parse = parse2 = int",
           "title": "One assignment", "explanation": "Same two names."}  # fmt: skip

    async def review_at(head: str) -> Reviewed:
        state = PullRequestState(head, repo.base, "open", False, "Parsers", "")
        result = await review_change(
            reader=FakeGitHub(repo), source=Source(repo), agents=correctness([]),
            simplifier=simplifier([cut], lambda prompt: False, prompts=proposals), work_dir=tmp_path, repo=REPO,
            number=9, state=state, head_sha=head, memory=memory, lens_version="v",
        )  # fmt: skip
        assert isinstance(result, Reviewed) and result.remember is not None
        memory.remember(conversation_id(REPO, 9), result.remember)
        return result

    first = await review_at(repo.head)
    assert first.remember is not None
    assert {"kind": "simplify", "path": "a.py", "line": 3, "title": "One assignment", "reason": CHECKER_REJECTED} in (
        first.remember.dropped
    )
    await review_at(add_commit(repo, {"a.py": "a = 3\nparse = int\nparse2 = int\n"}))
    assert "What earlier reviews" not in proposals[0]
    assert f"- [simplify] a.py:3 One assignment: {CHECKER_REJECTED}" in proposals[1]


async def test_the_separate_lenses_and_the_simplifier_take_the_recall_too(tmp_path: Path) -> None:
    """With focused agents off, each advisory lens (and the simplifier) runs on its own: same recall."""
    (tmp_path / "parity.py").write_text("def f(n: int) -> bool:\n    return bool(n % 2 == 0)\n")
    change = ChangedPath("parity.py", "A", 2, 0)
    patch = "@@ -0,0 +1,2 @@\n+def f(n: int) -> bool:\n+    return bool(n % 2 == 0)\n"
    pr = PullRequestText("t", "", [change], [], {"parity.py": patch})
    workspace = Workspace(tmp_path, "b", "h")
    recall = "# What earlier reviews of this pull request already said\n\n## Declined\n- [dry] parity.py:2 Old advice"

    lens_prompts: list[str] = []
    lens, verifier = lens_agents([], kind="dry", prompts=lens_prompts)(workspace)
    await review_lens(pr, lens, verifier, kind="dry", instructions=None, progress=Progress(), recall=recall)
    assert recall in lens_prompts[0]

    proposals: list[str] = []
    cut = {"path": "parity.py", "start_line": 2, "end_line": 2, "replacement": "    return n % 2 == 0",
           "title": "Drop bool()", "explanation": "Already a bool."}  # fmt: skip
    rejected: list[tuple[Finding, str]] = []
    factory = simplifier([cut], lambda prompt: False, prompts=proposals)
    found = await suggest(pr, factory(workspace), tmp_path, Progress(), recall=recall, rejected=rejected)
    assert found == [] and recall in proposals[0]
    assert [(f.kind, f.title, why) for f, why in rejected] == [("simplify", "Drop bool()", CHECKER_REJECTED)]


async def test_a_continued_review_tells_each_separate_advisory_lens_what_earlier_reviews_said(tmp_path: Path) -> None:
    """Focused agents off: the DRY lens runs on its own (`lenses=`), and gets the same recall."""
    repo = _repo(tmp_path)
    memory = ReviewMemory(tmp_path / "memory")
    prompts: list[str] = []
    dry = {"path": "a.py", "line": 2, "priority": 2, "confidence": 9, "title": "Two parsers", "explanation": "Same."}
    lens = Lens("dry", lens_agents([dry], lambda f: False, kind="dry", prompts=prompts), whole_pr=False)

    async def review_at(head: str) -> None:
        state = PullRequestState(head, repo.base, "open", False, "Parsers", "")
        result = await review_change(
            reader=FakeGitHub(repo), source=Source(repo), agents=correctness([]), lenses=(lens,), work_dir=tmp_path,
            repo=REPO, number=9, state=state, head_sha=head, memory=memory, lens_version="v",
        )  # fmt: skip
        assert isinstance(result, Reviewed) and result.remember is not None
        memory.remember(conversation_id(REPO, 9), result.remember)

    await review_at(repo.head)
    await review_at(add_commit(repo, {"a.py": "a = 3\nparse = int\nparse2 = int\n"}))
    assert "What earlier reviews" not in prompts[0]
    assert "What earlier reviews" in prompts[1] and "- [dry] a.py:2 Two parsers: " in prompts[1]


async def test_the_earlier_threads_are_read_once_per_review(tmp_path: Path) -> None:
    """However many advisory passes run (the focused agent, a separate lens, the simplifier): one read of GitHub."""
    repo = _repo(tmp_path)
    github = FakeGitHub(repo)
    memory = ReviewMemory(tmp_path / "memory")
    reads: list[int] = []
    prompts: list[str] = []

    async def earlier() -> list[EarlierThread]:
        reads.append(1)
        return [EarlierThread("dry", "a.py", 1, "Old advice", "declined")]

    def advisory(_workspace: Workspace) -> AdvisoryReview:
        empty = AdvisoryReport(findings=[], suggestions=[], reviewed=[])
        return AdvisoryReview(
            finder=Agent(_scripted(empty, prompts), output_type=AdvisoryReport),
            kinds=("dry",),
            verifiers={"dry": _verdict(True, "ok")},
        )

    async def review_at(head: str) -> None:
        state = PullRequestState(head, repo.base, "open", False, "Parsers", "")
        result = await review_change(
            reader=github, source=Source(repo), agents=correctness([]), advisory=advisory,
            lenses=(Lens("docs", lens_agents([], kind="docs", prompts=prompts), whole_pr=False),),
            simplifier=simplifier([], prompts=prompts), work_dir=tmp_path, repo=REPO, number=9, state=state,
            head_sha=head, memory=memory, lens_version="v", earlier=earlier,
        )  # fmt: skip
        assert isinstance(result, Reviewed) and result.remember is not None
        memory.remember(conversation_id(REPO, 9), result.remember)

    await review_at(repo.head)
    assert reads == []  # a fresh review has nothing to recall
    await review_at(add_commit(repo, {"a.py": "a = 3\nparse = int\nparse2 = int\n"}))
    assert reads == [1]
    assert sum("Old advice" in prompt for prompt in prompts) == 1  # the dry agent's; docs and simplify filter it out
