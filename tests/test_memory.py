"""Review memory: a new commit continues the last review; a moved base, a rewritten history or a new prompt or
model starts a new conversation that carries the last review's findings; a first review starts from nothing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import Comparison, PullRequestState, Repo
from autoreviewer.review.agents import correctness_agent, verifier_agent
from autoreviewer.review.job import CheckResult, ReviewDeps, Reviewed, review_and_post, review_change
from autoreviewer.review.memory import STARTS_LOG, PriorReview, ReviewMemory, conversation_id
from autoreviewer.review.pipeline import Outcome
from autoreviewer.review.schemas import LensReport, Verification
from autoreviewer.review.workspace import GitError, Workspace
from autoreviewer.web.routing import PullRequestUpdated
from tests.review_fakes import (
    BOT,
    HEAD_SOURCE,
    FakeGitHub,
    GitRepo,
    LocalSource,
    add_commit,
    finding,
    git,
    verifier_model,
)

pytestmark = pytest.mark.anyio

REPO = Repo(1, "mpfaffenberger", "demo")
NUMBER = 7
CONVERSATION = conversation_id(REPO, NUMBER)
FIXED = "def average(xs):\n    total = 0\n    for x in xs:\n        total += x\n    return total / len(xs)\n"


@dataclass
class LensSpy:
    """A scripted lens that records what each run was given."""

    findings: list[dict[str, Any]]
    runs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])

    def model(self) -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            prompts = [
                p.content
                for m in messages
                if isinstance(m, ModelRequest)
                for p in m.parts
                if isinstance(p, UserPromptPart)
            ]
            self.runs.append({
                "prompts": prompts,
                "tools": {t.name for t in info.function_tools},
            })  # fmt: skip
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={"findings": self.findings, "overall_correct": True, "reviewed": []},
                    )
                ]
            )

        return FunctionModel(respond)

    def agents(self, workspace: Workspace) -> tuple[Agent[None, LensReport], Agent[None, Verification]]:
        return correctness_agent(self.model(), workspace), verifier_agent(verifier_model(lambda f: True), workspace)


async def review_at(
    github: FakeGitHub, head: str, spy: LensSpy, memory: ReviewMemory, work: Path, version: str = "v1"
) -> Outcome:
    state = PullRequestState(
        head_sha=head, base_sha=github.repo.base, state="open", draft=False, title="Add average()", body=""
    )
    result = await review_change(
        reader=github, source=LocalSource(github.repo), agents=spy.agents, work_dir=work,
        repo=REPO, number=NUMBER, state=state, head_sha=head, memory=memory, lens_version=version,
    )  # fmt: skip
    assert isinstance(result, Reviewed)
    if result.remember is not None:
        memory.remember(CONVERSATION, result.remember)  # what the bot's job does once the PR is still open
    return result.outcome


@pytest.fixture
def memory(tmp_path: Path) -> ReviewMemory:
    return ReviewMemory(tmp_path / "steps")


async def test_a_new_commit_continues_the_last_review(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    first = spy.runs[-1]
    assert "diff_since_last_review" not in first["tools"]
    assert memory.last(CONVERSATION).findings == [  # type: ignore[union-attr]
        {"kind": "correctness", "path": "stats.py", "line": 5, "title": "[P1] Mean is off by one"}
    ]

    new_head = add_commit(repo, {"stats.py": FIXED})
    spy.findings = []
    await review_at(github, new_head, spy, memory, tmp_path)
    second = spy.runs[-1]

    assert first["prompts"][0] in second["prompts"]  # the previous conversation came along
    latest = second["prompts"][-1]
    assert f"moved from `{repo.head[:7]}`" in latest and f"to `{new_head[:7]}`" in latest
    assert "- stats.py:5 [P1] Mean is off by one" in latest  # what it posted last time
    assert "- M stats.py (+1 -1)" in latest  # what changed since
    assert "diff_since_last_review" in second["tools"]
    assert memory.last(CONVERSATION).head_sha == new_head  # type: ignore[union-attr]


async def test_the_tool_shows_only_what_changed_since_the_last_review(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    from autoreviewer.review.gittools import git_tools
    from autoreviewer.review.workspace import fetch

    new_head = add_commit(repo, {"stats.py": FIXED})
    workspace = await fetch(tmp_path / "w", url=repo.url, head=new_head, base=repo.base, previous=repo.head)
    tool = git_tools(workspace).tools["diff_since_last_review"]
    text = await tool.function(path="stats.py")  # type: ignore[misc]
    assert "-    return total / len(xs) - 1" in text and "+    return total / len(xs)" in text
    assert "notes.py" not in await tool.function()  # type: ignore[misc]  # unchanged since: not shown


def starts(memory: ReviewMemory, tmp_path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (tmp_path / "steps" / STARTS_LOG).read_text().splitlines()]


def pr_files(tmp_path: Path) -> list[Path]:
    """What's stored about PRs: everything but the start log, which outlives them."""
    steps = tmp_path / "steps"
    return [path for path in steps.iterdir() if path.name != STARTS_LOG] if steps.exists() else []


async def test_a_new_commit_is_logged_as_continued(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    new_head = add_commit(repo, {"stats.py": FIXED})
    await review_at(github, new_head, spy, memory, tmp_path)
    first, second = starts(memory, tmp_path)
    assert (first["mode"], first["reasons"], first["prior_head"]) == ("fresh", ["no prior review"], None)
    assert (second["mode"], second["reasons"], second["prior_head"]) == ("continued", [], repo.head)
    assert second["head"] == new_head and second["carried"] is None


async def test_the_same_head_again_starts_from_nothing(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    """Asking again without a push is a fresh attempt."""
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    await review_at(github, repo.head, spy, memory, tmp_path)
    assert len(spy.runs[-1]["prompts"]) == 1 and "earlier review" not in spy.runs[-1]["prompts"][0]
    assert starts(memory, tmp_path)[-1]["mode"] == "fresh" and starts(memory, tmp_path)[-1]["reasons"] == ["same head"]


@pytest.mark.parametrize("why", ["force-push", "another version"])
async def test_a_rewritten_history_or_new_version_carries_the_findings(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path, why: str
) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    if why == "force-push":
        rewritten = "# rewritten\n\n" + HEAD_SOURCE  # the same bug, two lines down, on a history without the old head
        head = add_commit(repo, {"stats.py": rewritten}, branch_from=repo.base)
        await review_at(github, head, spy, memory, tmp_path)
        reasons, line = ["force-push"], "- stats.py:7 [P1] Mean is off by one (was stats.py:5)"
    else:
        await review_at(github, add_commit(repo, {"notes.py": "X = 1\n"}), spy, memory, tmp_path, version="v2")
        reasons, line = ["version changed"], "- stats.py:5 [P1] Mean is off by one\n"

    prompts = spy.runs[-1]["prompts"]
    assert len(prompts) == 1 and "New commits" not in prompts[0]  # a new conversation...
    assert "# An earlier review of this pull request" in prompts[0]  # ...that starts from what the last one knew
    assert f"An earlier review saw `{repo.head[:7]}`" in prompts[0] and line in prompts[0]
    assert "diff_since_last_review" not in spy.runs[-1]["tools"]  # no "last review" in this conversation
    entry = starts(memory, tmp_path)[-1]
    assert (entry["mode"], entry["reasons"], entry["prior_head"]) == ("carried", reasons, repo.head)
    assert entry["carried"] == {"findings": 1, "unverified": 0, "dropped": 0, "anchored": True}


async def test_a_moved_merge_base_carries_the_findings_reanchored(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5), finding(3, title="Loop is wrong")])
    spy_verifier = flaky_verifier(github)  # line 5 can't be verified, line 3 is rejected
    await review_at(github, repo.head, spy_verifier, memory, tmp_path)
    prior = memory.last(CONVERSATION)
    assert prior is not None
    memory.remember(CONVERSATION, PriorReview(**{**prior.__dict__, "base_sha": "f" * 40}))  # e.g. main merged in
    shifted = "import math\n" + HEAD_SOURCE  # one line added on top: everything moves down by one
    await review_at(github, add_commit(repo, {"stats.py": shifted}), spy, memory, tmp_path)

    prompts = spy.runs[-1]["prompts"]
    assert len(prompts) == 1 and "New commits" not in prompts[0]  # the conversation resume is skipped
    prompt = prompts[0]
    assert "the base moved" in prompt and "Line numbers have been moved to the current head." in prompt
    check_again, rejected = prompt.split("# Candidates its verifier rejected", 1)
    assert "# Candidates it could not verify (check them again)" in check_again
    assert "- stats.py:6 Mean is off by one (was stats.py:5)" in check_again
    assert "- stats.py:4 Loop is wrong: not a real bug (was stats.py:3)" in rejected
    entry = starts(memory, tmp_path)[-1]
    assert (entry["mode"], entry["reasons"]) == ("carried", ["base moved"])
    assert entry["carried"] == {"findings": 0, "unverified": 1, "dropped": 1, "anchored": True}


async def test_a_vanished_previous_head_carries_the_old_lines(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    """GitHub answers 404 for a head garbage-collected after a force-push: carry the findings, don't fail."""
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    prior = memory.last(CONVERSATION)
    assert prior is not None
    memory.remember(CONVERSATION, PriorReview(**{**prior.__dict__, "head_sha": "e" * 40}))
    await review_at(github, add_commit(repo, {"stats.py": FIXED}), spy, memory, tmp_path)
    prompt = spy.runs[-1]["prompts"][0]
    assert len(spy.runs[-1]["prompts"]) == 1 and "New commits" not in prompt
    assert "Line numbers refer to `eeeeeee`, which can't be read any more" in prompt
    assert "- stats.py:5 [P1] Mean is off by one\n" in prompt
    entry = starts(memory, tmp_path)[-1]
    assert entry["reasons"] == ["force-push"] and entry["carried"]["anchored"] is False


class FlakyAncestry(FakeGitHub):
    """GitHub's compare fails (a 502, say) when asked how the last reviewed head relates to the new one."""

    async def compare(self, repo: Repo, base_sha: str, head_sha: str) -> Comparison:
        if base_sha == self.repo.head:
            raise RuntimeError("502 Bad Gateway")
        return await super().compare(repo, base_sha, head_sha)


async def test_unknown_ancestry_never_resumes_but_carries_the_findings(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    spy = LensSpy([finding(5)])
    await review_at(FakeGitHub(repo), repo.head, spy, memory, tmp_path)
    await review_at(FlakyAncestry(repo), add_commit(repo, {"notes.py": "X = 1\n"}), spy, memory, tmp_path)

    prompts = spy.runs[-1]["prompts"]
    assert len(prompts) == 1 and "New commits" not in prompts[0]  # an unproven history is never replayed
    assert "# An earlier review of this pull request" in prompts[0]
    assert "GitHub couldn't say how the branch moved" in prompts[0]
    assert "- stats.py:5 [P1] Mean is off by one\n" in prompts[0]
    entry = starts(memory, tmp_path)[-1]
    assert (entry["mode"], entry["reasons"]) == ("carried", ["ancestry unknown"])


async def test_every_reason_that_applies_is_named(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    prior = memory.last(CONVERSATION)
    assert prior is not None
    memory.remember(CONVERSATION, PriorReview(**{**prior.__dict__, "base_sha": "f" * 40}))
    head = add_commit(repo, {"stats.py": "# rewritten\n" + HEAD_SOURCE}, branch_from=repo.base)
    await review_at(github, head, spy, memory, tmp_path, version="v2")
    assert starts(memory, tmp_path)[-1]["reasons"] == ["version changed", "base moved", "force-push"]
    prompt = spy.runs[-1]["prompts"][0]
    assert "prompt, model or tools changed; the base moved" in prompt and "history was rewritten" in prompt


async def test_an_unreadable_conversation_carries_the_findings(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    prior = memory.last(CONVERSATION)
    assert prior is not None
    memory.remember(CONVERSATION, PriorReview(**{**prior.__dict__, "run_id": "never-written"}))
    await review_at(github, add_commit(repo, {"notes.py": "X = 1\n"}), spy, memory, tmp_path)
    prompts = spy.runs[-1]["prompts"]
    assert len(prompts) == 1 and "the earlier conversation couldn't be read" in prompts[0]
    assert "- stats.py:5 [P1] Mean is off by one\n" in prompts[0]
    entry = starts(memory, tmp_path)[-1]
    assert (entry["mode"], entry["reasons"]) == ("carried", ["no history"])


class UnfetchablePrevious(LocalSource):
    """The last reviewed head can't be fetched (GitHub still says the new head adds to it)."""

    async def checkout(self, repo: Repo, *, head: str, base: str, dest: Path, previous: str | None = None) -> Workspace:
        return await super().checkout(repo, head=head, base=base, dest=dest, previous="0" * 40 if previous else None)


async def test_an_unfetchable_old_head_is_named_as_such(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    head = add_commit(repo, {"notes.py": "X = 1\n"})
    state = PullRequestState(head_sha=head, base_sha=repo.base, state="open", draft=False, title="t", body="")
    result = await review_change(
        reader=github, source=UnfetchablePrevious(repo), agents=spy.agents, work_dir=tmp_path,
        repo=REPO, number=NUMBER, state=state, head_sha=head, memory=memory, lens_version="v1",
    )  # fmt: skip
    assert isinstance(result, Reviewed)
    prompt = spy.runs[-1]["prompts"][0]
    assert len(spy.runs[-1]["prompts"]) == 1 and "the last reviewed head couldn't be fetched" in prompt
    assert f"Line numbers refer to `{repo.head[:7]}`" in prompt
    entry = starts(memory, tmp_path)[-1]
    assert (entry["mode"], entry["reasons"], entry["carried"]["anchored"]) == ("carried", ["old head gone"], False)


async def test_a_renamed_file_carries_its_findings_along(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    git(repo.path, "checkout", "-q", "-B", "renamed", repo.head)
    git(repo.path, "mv", "stats.py", "mathlib.py")
    git(repo.path, "commit", "-qm", "rename")
    head = git(repo.path, "rev-parse", "HEAD")
    git(repo.path, "checkout", "-q", "main")
    await review_at(github, head, spy, memory, tmp_path, version="v2")  # carried, so the rename is re-anchored
    assert "- mathlib.py:5 [P1] Mean is off by one (was stats.py:5)" in spy.runs[-1]["prompts"][0]
    assert starts(memory, tmp_path)[-1]["carried"]["anchored"] is True


async def test_carried_findings_say_when_their_code_changed_or_their_file_is_gone(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    github, spy = FakeGitHub(repo), LensSpy([finding(5), finding(1, path="notes.py", title="Greeting is rude")])
    await review_at(github, repo.head, spy, memory, tmp_path)
    git(repo.path, "checkout", "-q", "-B", "changed", repo.head)
    (repo.path / "stats.py").write_text(FIXED + "# fixed\n")  # line 5 rewritten (FIXED alone is the base)
    git(repo.path, "rm", "-q", "notes.py")
    git(repo.path, "commit", "-qam", "fix and delete")
    head = git(repo.path, "rev-parse", "HEAD")
    git(repo.path, "checkout", "-q", "main")
    await review_at(github, head, spy, memory, tmp_path, version="v2")
    prompt = spy.runs[-1]["prompts"][0]
    assert "- stats.py:5 [P1] Mean is off by one (the code there has changed since)" in prompt
    assert "- notes.py:1 [P1] Greeting is rude (the file has been deleted since)" in prompt


@pytest.mark.parametrize(
    "error",
    [GitError("git diff failed: out of memory"), ValueError("embedded null byte")],  # e.g. a NUL in a model's path
    ids=["git", "other"],
)
async def test_a_failing_reanchor_diff_carries_the_old_lines(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from autoreviewer.review import job

    async def broken(workspace: Workspace, paths: object) -> str:
        raise error

    github, spy = FakeGitHub(repo), LensSpy([finding(5)])
    await review_at(github, repo.head, spy, memory, tmp_path)
    monkeypatch.setattr(job, "diff_since_previous", broken)
    await review_at(github, add_commit(repo, {"notes.py": "X = 1\n"}), spy, memory, tmp_path, version="v2")
    prompt = spy.runs[-1]["prompts"][0]
    assert f"Line numbers refer to `{repo.head[:7]}`" in prompt and "- stats.py:5 [P1] Mean is off by one\n" in prompt
    entry = starts(memory, tmp_path)[-1]
    assert (entry["mode"], entry["carried"]["anchored"]) == ("carried", False)


@pytest.mark.parametrize("why", ["nothing to review", "too large"])
async def test_reviews_that_never_reach_the_models_leave_no_start_line(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    from autoreviewer.review import job

    if why == "nothing to review":
        head = add_commit(repo, {"uv.lock": "version = 3\n"}, branch_from=repo.base)  # only a lockfile changes
    else:
        monkeypatch.setattr(job, "MAX_CHANGED_LINES", 1)
        head = repo.head
    state = PullRequestState(head_sha=head, base_sha=repo.base, state="open", draft=False, title="t", body="")
    result = await review_change(
        reader=FakeGitHub(repo), source=LocalSource(repo), agents=LensSpy([]).agents, work_dir=tmp_path,
        repo=REPO, number=NUMBER, state=state, head_sha=head, memory=memory, lens_version="v1",
    )  # fmt: skip
    assert isinstance(result, CheckResult) and result.title.lower().startswith(why)
    assert not (tmp_path / "steps" / STARTS_LOG).exists()


def test_the_start_log_rolls_over(memory: ReviewMemory, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from autoreviewer.review import memory as memory_module

    monkeypatch.setattr(memory_module, "MAX_STARTS_LOG_BYTES", 50)
    for n in range(3):
        memory.log_start({"n": n, "pad": "x" * 40})
    log = tmp_path / "steps" / STARTS_LOG
    assert [json.loads(line)["n"] for line in log.read_text().splitlines()] == [2]
    assert [json.loads(line)["n"] for line in log.with_name(STARTS_LOG + ".1").read_text().splitlines()] == [1]


def test_a_failing_start_log_never_fails_the_review(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    ReviewMemory(tmp_path / "file" / "steps").log_start({"mode": "fresh"})  # can't create the directory: logged


def test_a_corrupt_index_means_no_prior_review(memory: ReviewMemory, tmp_path: Path) -> None:
    memory.remember(CONVERSATION, PriorReview("r", "h", "b", "v"))
    index = next((tmp_path / "steps").glob("*/index.json"))
    index.write_text("{not json")
    assert memory.last(CONVERSATION) is None


async def test_closing_the_pr_forgets_everything(repo: GitRepo, memory: ReviewMemory, tmp_path: Path) -> None:
    await review_at(FakeGitHub(repo), repo.head, LensSpy([]), memory, tmp_path)
    assert pr_files(tmp_path)
    memory.forget(CONVERSATION)
    assert memory.last(CONVERSATION) is None and not pr_files(tmp_path)
    assert len(starts(memory, tmp_path)) == 1  # the start log outlives the PR: it holds only ids and SHAs


def test_conversation_ids_are_per_pr_and_case_insensitive() -> None:
    assert (
        conversation_id(Repo(1, "Owner", "Repo"), 3)
        == conversation_id(Repo(9, "owner", "repo"), 3)
        == "review:owner/repo#3"
    )
    assert conversation_id(REPO, 1) != conversation_id(REPO, 2)


# --- closing a PR while it is being reviewed: forgetting wins (found by the bot reviewing PR #9) ------


def closing_lens(github: FakeGitHub, *, then: str = "answer") -> LensSpy:
    """A lens that closes the PR mid-run, like a merge landing while the review is still thinking."""
    spy = LensSpy([finding(5)])

    def model() -> FunctionModel:
        def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            github.pr_state = "closed"
            if then == "crash":
                raise RuntimeError("model server went away")
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        tool_name=info.output_tools[0].name,
                        args={"findings": [finding(5)], "overall_correct": True, "reviewed": []},
                    )
                ]
            )

        return FunctionModel(respond)

    spy.model = model  # type: ignore[method-assign]
    return spy


def pull_event(repo: GitRepo, head: str) -> PullRequestUpdated:
    return PullRequestUpdated(installation_id=1, owner=REPO.owner, repo=REPO.name, number=NUMBER, head_sha=head)


def deps_with(github: FakeGitHub, spy: LensSpy, memory: ReviewMemory, work: Path) -> ReviewDeps:
    return ReviewDeps(
        github=github, source=LocalSource(github.repo), agents=spy.agents, work_dir=work, bot_login=BOT,
        models_note="test", memory=memory, lens_version="v1",
    )  # fmt: skip


@pytest.mark.parametrize("then", ["answer", "crash"])
async def test_a_pr_closed_mid_review_keeps_no_memory(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path, then: str
) -> None:
    github = FakeGitHub(repo)
    result = await review_and_post(
        deps_with(github, closing_lens(github, then=then), memory, tmp_path), pull_event(repo, repo.head)
    )

    assert github.reviews == []
    assert result.conclusion == "neutral"  # Superseded or Review failed, never a verdict
    assert memory.last(CONVERSATION) is None
    assert not pr_files(tmp_path)


async def test_a_newer_head_keeps_the_memory_but_posts_nothing(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    newer = add_commit(repo, {"stats.py": FIXED})
    github = FakeGitHub(repo, head_shas=[repo.head, newer])  # moves on after the review starts
    result = await review_and_post(
        deps_with(github, LensSpy([finding(5)]), memory, tmp_path), pull_event(repo, repo.head)
    )

    assert github.reviews == [] and result.title == "Superseded"
    assert memory.last(CONVERSATION).head_sha == repo.head  # type: ignore[union-attr]  # the next review continues from it


# --- a verifier failure is no verdict (found by the bot reviewing PR #9) ------------------------------


def flaky_verifier(github: FakeGitHub) -> LensSpy:
    """A verifier that crashes on the finding at line 5, like a model-server timeout."""
    spy = LensSpy([finding(5), finding(3, title="Loop is wrong")])

    def confirm(reported: dict[str, Any]) -> bool:
        if reported["line"] == 5:
            raise RuntimeError("model server timed out")
        return False

    spy.agents = lambda ws: (correctness_agent(spy.model(), ws), verifier_agent(verifier_model(confirm), ws))  # type: ignore[method-assign]
    return spy


async def test_low_confidence_candidates_are_never_remembered_as_rejected(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    """Nobody judged them, so the next review mustn't be told they were checked and found wrong."""
    github = FakeGitHub(repo)
    outcome = await review_at(github, repo.head, LensSpy([finding(5, confidence=2)]), memory, tmp_path)
    assert [f.line for f in outcome.low_confidence] == [5]
    prior = memory.last(CONVERSATION)
    assert prior is not None and prior.dropped == [] and prior.findings == []


async def test_unverified_candidates_are_checked_again_never_treated_as_rejected(
    repo: GitRepo, memory: ReviewMemory, tmp_path: Path
) -> None:
    github = FakeGitHub(repo)
    outcome = await review_at(github, repo.head, flaky_verifier(github), memory, tmp_path)
    assert [(f.line, reason) for f, reason in outcome.unverified] == [(5, "verification failed: RuntimeError")]
    assert [f.line for f, _ in outcome.rejected] == [3]

    prior = memory.last(CONVERSATION)
    assert prior is not None
    assert [f["line"] for f in prior.unverified] == [5] and [f["line"] for f in prior.dropped] == [3]

    spy = LensSpy([])
    await review_at(github, add_commit(repo, {"stats.py": FIXED}), spy, memory, tmp_path)
    prompt = spy.runs[-1]["prompts"][-1]
    check_again, rejected = prompt.split("# Candidates the verifier rejected", 1)
    assert "could not be verified last time (check them again)" in check_again and "stats.py:5" in check_again
    assert "stats.py:5" not in rejected and "stats.py:3 Loop is wrong" in rejected


def test_the_check_summary_reports_unverified_candidates() -> None:
    from autoreviewer.review.job import _summary
    from autoreviewer.review.schemas import Finding

    outcome = Outcome(unverified=[(Finding.model_validate(finding(5)), "verification failed: RuntimeError")])
    assert "1 candidate finding(s) could not be verified and will be checked again." in _summary(outcome).summary


def test_an_index_from_before_unverified_existed_still_loads(memory: ReviewMemory, tmp_path: Path) -> None:
    memory.remember(CONVERSATION, PriorReview("r", "h", "b", "v"))
    index = next((tmp_path / "steps").glob("*/index.json"))
    data = json.loads(index.read_text())
    del data["unverified"]
    index.write_text(json.dumps(data))
    assert memory.last(CONVERSATION) == PriorReview("r", "h", "b", "v")
