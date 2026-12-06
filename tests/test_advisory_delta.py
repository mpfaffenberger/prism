"""A continued review's advice covers only the lines changed since the last review; the blocking reviewer still
re-reads the changed files in full."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import PullRequestState, Repo
from autoreviewer.review.agents import advisory_agent, blocking_agent
from autoreviewer.review.job import AdvisoryReview, BlockingReview, Lens, Reviewed, _summary, review_change
from autoreviewer.review.memory import ReviewMemory, conversation_id
from autoreviewer.review.pipeline import OUTSIDE_DELTA, _ranges, finder_prompt, in_delta, lens_prompt
from autoreviewer.review.progress import Progress
from autoreviewer.review.schemas import AdvisoryFinding, AdvisoryReport, BlockingReport, Verification
from autoreviewer.review.simplify import simplify
from autoreviewer.review.workspace import Workspace, fetch, read_lines_since_previous
from tests.review_fakes import (
    FakeGitHub,
    GitRepo,
    LocalSource,
    add_commit,
    agents,
    finding,
    lens_agents,
    simplifier,
)
from tests.test_review import pr_text
from tests.test_simplify import added_file, cut

pytestmark = pytest.mark.anyio

TARGET = Repo(1, "mpfaffenberger", "demo")
NUMBER = 7
# On top of the PR head (which changed line 5): a push that changes line 2 only.
RETOUCHED = "def average(xs):\n    total = 0.0\n    for x in xs:\n        total += x\n    return total / len(xs) - 1\n"
SCOPE = "# Scope: only what changed since the last review"


def _prompts(messages: list[ModelMessage]) -> list[str]:
    return [
        str(part.content)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def _answer(result: Any, prompts: list[str]) -> FunctionModel:  # noqa: ANN401
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompts.extend(_prompts(messages)[-1:])
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, result.model_dump())])

    return FunctionModel(respond)


def _verifier(seen: list[int]) -> Agent[None, Verification]:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(int(next(p for p in _prompts(messages)).split('"line": ')[1].split(",")[0]))
        verdict = Verification(confirmed=True, reason="real")
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, verdict.model_dump())])

    return Agent(FunctionModel(respond), output_type=Verification)


async def _review(repo: GitRepo, memory: ReviewMemory, work: Path, head: str, **kwargs: Any) -> Reviewed:  # noqa: ANN401
    state = PullRequestState(head_sha=head, base_sha=repo.base, state="open", draft=False, title="t", body="")
    result = await review_change(
        reader=FakeGitHub(repo), source=LocalSource(repo), work_dir=work, repo=TARGET, number=NUMBER, state=state,
        head_sha=head, memory=memory, lens_version="v1", **kwargs,
    )  # fmt: skip
    assert isinstance(result, Reviewed) and result.remember is not None
    memory.remember(conversation_id(TARGET, NUMBER), result.remember)
    return result


def test_line_ranges_are_compact() -> None:
    assert _ranges({7, 1, 2, 3, 9, 10}) == "1-3, 7, 9-10"
    assert _ranges(()) == ""


async def test_in_delta_needs_one_changed_line_and_is_open_without_a_delta(workspace: Workspace) -> None:
    pr = await pr_text(workspace)
    assert in_delta(pr, "stats.py", 1, 1)  # no delta: the whole PR is in scope
    scoped = replace(pr, since_last_review={"stats.py": frozenset({5})})
    assert in_delta(scoped, "stats.py", 5, 5) and in_delta(scoped, "stats.py", 3, 6)
    assert not in_delta(scoped, "stats.py", 2, 4)
    assert not in_delta(scoped, "notes.py", 1, 1)  # a file with nothing changed since


async def test_the_advisory_prompt_names_the_lines_changed_since(workspace: Workspace) -> None:
    pr = await pr_text(workspace)
    assert SCOPE not in lens_prompt(pr) and "Start with diff(path)" in lens_prompt(pr)
    scoped = replace(pr, since_last_review={"stats.py": frozenset({2, 3, 5})})
    prompt = lens_prompt(scoped)
    assert SCOPE in prompt and "diff_since_last_review(path)" in prompt and "Start with diff(path)" not in prompt
    assert "- stats.py: 2-3, 5" in prompt and "- notes.py: only removals: nothing to comment on" in prompt
    resumed = finder_prompt(prompt, [ModelRequest.user_text_prompt("earlier")], delta=True)
    assert "not just a delta" not in resumed and "lines changed since the last review" in resumed


async def test_the_lines_changed_since_are_what_diff_since_last_review_adds(repo: GitRepo, tmp_path: Path) -> None:
    head = add_commit(repo, {"stats.py": RETOUCHED, "extra.py": "A = 1\nB = 2\n"})
    workspace = await fetch(tmp_path / "w", url=repo.url, head=head, base=repo.base, previous=repo.head)
    assert await read_lines_since_previous(workspace) == {"stats.py": frozenset({2}), "extra.py": frozenset({1, 2})}
    fresh = await fetch(tmp_path / "f", url=repo.url, head=head, base=repo.base)
    assert await read_lines_since_previous(fresh) == {}


async def test_a_simplification_must_lie_in_the_lines_changed_since(tmp_path: Path) -> None:
    prompts: list[str] = []
    pr = replace(added_file(tmp_path), since_last_review={"parity.py": frozenset({5, 6, 7})})
    factory = simplifier([cut(), cut(start=5, end=7, replacement="        return result")], prompts=prompts)
    result = await simplify(pr, factory(Workspace(tmp_path, "b", "h")), tmp_path, Progress())
    assert [reason for _, reason in result.dropped_by_code] == [
        "touches lines that didn't change since the last review"
    ]
    assert [(f.start_line, f.line) for f in result.posted] == [(5, 7)]
    assert SCOPE in prompts[0] and "- parity.py: 5-7" in prompts[0]


async def test_continued_focused_advice_is_limited_to_the_lines_changed_since(repo: GitRepo, tmp_path: Path) -> None:
    """The PR adds line 5; a push then changes line 2. Advice on line 5 was the first review's to give."""
    memory = ReviewMemory(tmp_path / "steps")
    blocking_prompts: list[str] = []
    advisory_prompts: list[str] = []
    verified: list[int] = []
    report = AdvisoryReport(
        findings=[
            AdvisoryFinding(
                kind="dry",
                path="stats.py",
                line=line,
                priority=2,
                confidence=8,
                title=f"dry {line}",
                explanation="Use sum().",
            )
            for line in (2, 5)
        ],
        suggestions=[],
        reviewed=["stats.py"],
    )
    empty = BlockingReport(findings=[], overall_correct=True, reviewed=["stats.py"])
    focused: dict[str, Any] = {
        "agents": agents([]),
        "blocking": lambda w: BlockingReview(
            finder=blocking_agent(_answer(empty, blocking_prompts), w),
            verifiers={"correctness": _verifier([]), "security": _verifier([])},
        ),
        "advisory": lambda w: AdvisoryReview(
            finder=advisory_agent(_answer(report, advisory_prompts), w, kinds=("dry",), include_simplify=False),
            kinds=("dry",),
            verifiers={"dry": _verifier(verified)},
            simplify_checker=None,
            max_posted=5,
        ),
    }
    first = await _review(repo, memory, tmp_path, repo.head, **focused)
    assert sorted(f.line for f in first.outcome.posted if f.kind == "dry") == [2, 5]  # fresh: the whole PR
    assert SCOPE not in advisory_prompts[-1]

    verified.clear()
    second = await _review(repo, memory, tmp_path, add_commit(repo, {"stats.py": RETOUCHED}), **focused)
    assert [(f.line, f.title) for f in second.outcome.posted if f.kind == "dry"] == [(2, "dry 2")]
    assert verified == [2]  # line 5 is dropped before a verifier call
    assert [(f.line, why) for f, why in second.outcome.rejected] == [(5, OUTSIDE_DELTA)]
    assert SCOPE in advisory_prompts[-1] and "- stats.py: 2\n" in advisory_prompts[-1] + "\n"
    assert "New commits" in blocking_prompts[-1] and SCOPE not in blocking_prompts[-1]  # the full re-read
    assert ("dry", "stats.py") in second.outcome.covered


async def test_continued_lens_advice_is_limited_but_blocking_findings_are_not(repo: GitRepo, tmp_path: Path) -> None:
    """The per-lens mode: DRY gets the delta; a finding anywhere in the PR diff still reaches correctness."""
    memory = ReviewMemory(tmp_path / "steps")
    dry_prompts: list[str] = []
    lenses = (Lens("dry", lens_agents([finding(2), finding(5)], kind="dry", prompts=dry_prompts), whole_pr=False),)
    await _review(repo, memory, tmp_path, repo.head, agents=agents([]), lenses=lenses)
    second = await _review(
        repo, memory, tmp_path, add_commit(repo, {"stats.py": RETOUCHED}), agents=agents([finding(5)]), lenses=lenses
    )
    assert sorted((f.kind, f.line) for f in second.outcome.posted) == [("correctness", 5), ("dry", 2)]
    assert [(f.kind, f.line, why) for f, why in second.outcome.rejected] == [("dry", 5, OUTSIDE_DELTA)]
    assert SCOPE in dry_prompts[-1] and SCOPE not in dry_prompts[0]
    assert "were dropped by verification or as out of scope" in _summary(second.outcome).summary


async def test_a_lens_that_can_block_keeps_its_full_scope_when_continuing(repo: GitRepo, tmp_path: Path) -> None:
    """Even a blocking lens limited to the files changed since (whole_pr=False) re-reads them in full: no line scope."""
    memory = ReviewMemory(tmp_path / "steps")
    prompts: list[str] = []
    security = lens_agents([finding(5)], kind="security", prompts=prompts)
    lenses = (Lens("security", security, whole_pr=False),)
    await _review(repo, memory, tmp_path, repo.head, agents=agents([]), lenses=lenses)
    second = await _review(
        repo, memory, tmp_path, add_commit(repo, {"stats.py": RETOUCHED}), agents=agents([]), lenses=lenses
    )
    assert [(f.kind, f.line) for f in second.outcome.posted] == [("security", 5)]  # not on a line changed since
    assert SCOPE not in prompts[-1] and "lines changed since the last review" not in prompts[-1]


async def test_continued_simplifications_are_limited_to_the_lines_changed_since(repo: GitRepo, tmp_path: Path) -> None:
    memory = ReviewMemory(tmp_path / "steps")
    prompts: list[str] = []
    retouched = cut(start=2, end=2, replacement="    total = 0.", path="stats.py")
    unchanged = cut(start=5, end=5, replacement="    return total / len(xs)", path="stats.py")
    factory = simplifier([retouched, unchanged], prompts=prompts)
    await _review(repo, memory, tmp_path, repo.head, agents=agents([]), simplifier=factory)
    second = await _review(
        repo, memory, tmp_path, add_commit(repo, {"stats.py": RETOUCHED}), agents=agents([]), simplifier=factory
    )
    assert [(f.kind, f.start_line, f.line) for f in second.outcome.posted] == [("simplify", 2, 2)]
    assert SCOPE not in prompts[0] and SCOPE in prompts[-1] and "- stats.py: 2\n" in prompts[-1] + "\n"
