"""Settled mode: a small push to a PR with every bot thread resolved and green checks gets only the blocking review."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import CHECK_NAME, CheckRun, Repo, ReviewComment
from autoreviewer.review.agents import advisory_agent, blocking_agent
from autoreviewer.review.diff import ChangedPath
from autoreviewer.review.job import (
    AdvisoryReview,
    BlockingReview,
    CheckResult,
    Lens,
    ReviewDeps,
    finish_check,
    review_and_post,
    start_check,
)
from autoreviewer.review.memory import ReviewMemory
from autoreviewer.review.schemas import AdvisoryFinding, AdvisoryReport, BlockingReport, Verification
from autoreviewer.review.settled import SettledMode, settled_check, why_unsettled
from autoreviewer.review.workspace import Workspace
from autoreviewer.web.config import Settings
from autoreviewer.web.routing import PullRequestUpdated
from tests.review_fakes import BOT, FakeGitHub, GitRepo, add_commit, finding, git, job_deps, lens_agents, simplifier

pytestmark = pytest.mark.anyio

REPO = Repo(1, "o", "r")
NUMBER = 9
GREEN_CI = [CheckRun("ci", "completed", "success"), CheckRun("lint", "completed", "skipped")]


def _changed(path: str, added: int, removed: int = 0) -> ChangedPath:
    return ChangedPath(path, "M", added, removed)


# --- how large a push may be ---


def test_a_push_within_both_limits_is_small() -> None:
    mode = SettledMode(max_lines=10, max_files=2)
    assert mode.too_large([_changed("a.py", 6, 4), _changed("b.py", 0, 0)]) is None


def test_a_push_over_the_line_limit_is_large() -> None:
    reason = SettledMode(max_lines=10, max_files=5).too_large([_changed("a.py", 8, 3)])
    assert reason is not None and "11 changed lines" in reason


def test_a_push_over_the_file_limit_is_large() -> None:
    reason = SettledMode(max_lines=100, max_files=2).too_large([_changed(f"{n}.py", 1) for n in "abc"])
    assert reason is not None and "3 changed files" in reason


def test_only_reviewable_files_count_toward_the_limits() -> None:
    # A lockfile bump and a deleted file are never reviewed, so they don't make a push large.
    push = [_changed("uv.lock", 500, 400), ChangedPath("old.py", "D", 0, 300), _changed("a.py", 2)]
    assert SettledMode(max_lines=10, max_files=1).too_large(push) is None


# --- whether the PR is settled ---


def _github(tmp_path: Path, head: str = "x: int = 2\n") -> tuple[FakeGitHub, GitRepo]:
    path = tmp_path / "repo"
    path.mkdir()
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "uploadpack.allowAnySHA1InWant", "true")
    (path / "a.py").write_text("x: int = 1\n")
    git(path, "add", "-A")
    git(path, "commit", "-qm", "base")
    base = git(path, "rev-parse", "HEAD")
    (path / "a.py").write_text(head)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "head")
    repo = GitRepo(path, base, git(path, "rev-parse", "HEAD"))
    return FakeGitHub(repo), repo


def _comment(github: FakeGitHub, author: str) -> str:
    """A new thread by `author`; returns its id."""
    github.review_comments.append(
        {"commit_sha": github.repo.head, "comment": ReviewComment("a.py", 1, "note"), "author": author}
    )
    return f"T{len(github.review_comments)}"


async def test_settled_when_bot_threads_are_resolved_and_checks_green(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.resolved_threads.add(_comment(github, BOT))  # a person resolved it
    github.settled_threads.add(_comment(github, BOT))  # the bot minimized it as fixed
    _comment(github, "someone")  # a person's own open thread isn't the bot's to wait for
    github.ci_runs[repo.head] = GREEN_CI
    assert await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT) is None


async def test_a_bot_thread_a_moderator_hid_is_still_open(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.hidden_threads.add(_comment(github, BOT))  # minimized as spam or off-topic, not as resolved
    github.ci_runs[repo.head] = GREEN_CI
    reason = await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT)
    assert reason == "1 review thread(s) still open"


async def test_an_open_bot_thread_means_not_settled(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.resolved_threads.add(_comment(github, BOT))
    _comment(github, BOT)
    github.ci_runs[repo.head] = GREEN_CI
    reason = await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT)
    assert reason == "1 review thread(s) still open"


@pytest.mark.parametrize(
    "run",
    [
        CheckRun("ci", "completed", "failure"),
        CheckRun("ci", "in_progress", None),
        CheckRun("ci", "completed", "cancelled"),
        CheckRun("ci", "completed", "timed_out"),
    ],
)
async def test_a_check_that_is_not_green_means_not_settled(tmp_path: Path, run: CheckRun) -> None:
    github, repo = _github(tmp_path)
    github.ci_runs[repo.head] = [CheckRun("lint", "completed", "success"), run]
    reason = await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT)
    assert reason is not None and reason.endswith(": ci")


@pytest.mark.parametrize("conclusion", ["neutral", "failure"])
async def test_our_own_check_counts_only_when_it_approved(tmp_path: Path, conclusion: str) -> None:
    github, repo = _github(tmp_path)
    github.ci_runs[repo.head] = [CheckRun(CHECK_NAME, "completed", conclusion)]  # a partial review, or changes asked
    reason = await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT)
    assert reason is not None and reason.endswith(f": {CHECK_NAME}")


async def test_a_repository_without_ci_settles_on_our_own_approval(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.ci_runs[repo.head] = [CheckRun(CHECK_NAME, "completed", "success")]
    assert await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT) is None


async def test_no_check_runs_at_all_means_not_settled(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    reason = await why_unsettled(github, REPO, NUMBER, previous_head=repo.head, bot_login=BOT)
    assert reason is not None and "no check runs" in reason


async def test_checks_are_read_on_the_last_reviewed_commit(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.ci_runs[repo.head] = [CheckRun("ci", "completed", "failure")]
    github.ci_runs[repo.base] = GREEN_CI
    assert await why_unsettled(github, REPO, NUMBER, previous_head=repo.base, bot_login=BOT) is None


async def test_a_large_push_runs_the_advisory_lenses_without_reading_github(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.fail_check_runs = github.fail_get_pull = True
    github.fail_posted_comments = 1  # would raise if read
    check = settled_check(SettledMode(max_lines=1), github, REPO, NUMBER, bot_login=BOT)
    assert await check(repo.head, [_changed("a.py", 2)]) is None
    assert github.fail_posted_comments == 1


async def test_a_failed_github_read_runs_the_advisory_lenses(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.ci_runs[repo.head] = GREEN_CI
    github.fail_check_runs = True
    check = settled_check(SettledMode(), github, REPO, NUMBER, bot_login=BOT)
    assert await check(repo.head, [_changed("a.py", 1)]) is None


async def test_a_small_push_to_a_settled_pr_skips_the_advisory_lenses(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    github.ci_runs[repo.head] = GREEN_CI
    check = settled_check(SettledMode(), github, REPO, NUMBER, bot_login=BOT)
    reason = await check(repo.head, [_changed("a.py", 1)])
    assert reason is not None and reason.startswith("settled")


# --- the review job, push by push ---


def _output(result: BaseModel) -> FunctionModel:
    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, result.model_dump())])

    return FunctionModel(respond)


class Finders:
    """Scripted blocking and advisory finders that count their runs; advice only on the first advisory run."""

    def __init__(self) -> None:
        self.blocking_runs = 0
        self.advisory_runs = 0
        self.simplifier_prompts: list[str] = []

    def blocking(self, workspace: Workspace) -> BlockingReview:
        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.blocking_runs += 1
            report = BlockingReport(findings=[], overall_correct=True, reviewed=[])
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report.model_dump())])

        verdict = Verification(confirmed=True, reason="checked")
        return BlockingReview(
            finder=blocking_agent(FunctionModel(respond), workspace),
            verifiers={kind: Agent(_output(verdict), output_type=Verification) for kind in ("correctness", "security")},
        )

    def advisory(self, workspace: Workspace) -> AdvisoryReview:
        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            self.advisory_runs += 1
            advice = [
                AdvisoryFinding(
                    kind="dry", path="a.py", line=1, priority=2, confidence=9, title="Reuse x", explanation="dup"
                )
            ]
            report = AdvisoryReport(findings=advice if self.advisory_runs == 1 else [], suggestions=[], reviewed=[])
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, report.model_dump())])

        verdict = Verification(confirmed=True, reason="checked")
        return AdvisoryReview(
            finder=advisory_agent(FunctionModel(respond), workspace, kinds=("dry",), include_simplify=False),
            kinds=("dry",),
            verifiers={"dry": Agent(_output(verdict), output_type=Verification)},
        )


async def _push(deps: ReviewDeps, github: FakeGitHub, head: str) -> CheckResult:
    """What the bot does for one push: start the check, review and post, finish the check."""
    github.head_shas = [head]
    pull = PullRequestUpdated(REPO.installation_id, REPO.owner, REPO.name, NUMBER, head)
    check_id = await start_check(deps, pull)
    result = await review_and_post(deps, pull, check_id)
    await finish_check(deps, pull, check_id, result)
    return result


def _deps(github: FakeGitHub, tmp_path: Path, finders: Finders, mode: SettledMode | None) -> ReviewDeps:
    return replace(
        job_deps(github, tmp_path),
        blocking=finders.blocking,
        advisory=finders.advisory,
        simplifier=simplifier([], prompts=finders.simplifier_prompts),
        memory=ReviewMemory(tmp_path / "steps"),
        settled=mode,
    )


async def test_pushes_to_a_settled_pr_get_only_the_blocking_review(tmp_path: Path) -> None:
    # The PR itself is over the limits: only what changed since the last review is measured.
    github, repo = _github(tmp_path, "".join(f"x{n}: int = {n}\n" for n in range(30)))
    finders = Finders()
    deps = _deps(github, tmp_path, finders, SettledMode(max_lines=5, max_files=3))

    first = await _push(deps, github, repo.head)  # first review: everything runs, and leaves an advisory thread
    assert (finders.blocking_runs, finders.advisory_runs, len(finders.simplifier_prompts)) == (1, 1, 1)
    assert first.conclusion == "success" and len(github.inline_comments) == 1
    github.ci_runs[repo.head] = GREEN_CI

    second = add_commit(repo, {"b.py": "y: int = 1\n"})  # its thread is still open: not settled
    await _push(deps, github, second)
    assert (finders.blocking_runs, finders.advisory_runs, len(finders.simplifier_prompts)) == (2, 2, 2)

    github.resolved_threads.update(t.id for t in await github.review_threads(REPO, NUMBER))
    github.ci_runs[second] = GREEN_CI
    third = add_commit(repo, {"b.py": "y: int = 2\n"})  # settled, and a small push
    settled = await _push(deps, github, third)
    assert (finders.blocking_runs, finders.advisory_runs, len(finders.simplifier_prompts)) == (3, 2, 2)
    assert settled.conclusion == "success"
    assert "Advisory lenses skipped" in settled.summary
    assert "Advisory lenses skipped" in settled.details

    github.ci_runs[third] = GREEN_CI
    large = add_commit(repo, {"c.py": "".join(f"z{n}: int = {n}\n" for n in range(10))})  # settled, but large
    result = await _push(deps, github, large)
    assert (finders.blocking_runs, finders.advisory_runs, len(finders.simplifier_prompts)) == (4, 3, 3)
    assert "Advisory lenses skipped" not in result.summary


@pytest.mark.parametrize("only", ["advisory", "simplifier"])
async def test_each_advisory_pass_alone_is_skipped_on_a_settled_pr(tmp_path: Path, only: str) -> None:
    """The focused default has the advisory finder and no simplifier; per-lens mode may have only the simplifier."""
    github, repo = _github(tmp_path)
    finders = Finders()
    deps = _deps(github, tmp_path, finders, SettledMode())
    deps = replace(deps, simplifier=None) if only == "advisory" else replace(deps, advisory=None)
    await _push(deps, github, repo.head)
    github.resolved_threads.update(t.id for t in await github.review_threads(REPO, NUMBER))
    github.ci_runs[repo.head] = GREEN_CI
    result = await _push(deps, github, add_commit(repo, {"b.py": "y: int = 1\n"}))
    assert (finders.advisory_runs, len(finders.simplifier_prompts)) == ((1, 0) if only == "advisory" else (0, 1))
    assert "Advisory lenses skipped" in result.summary


async def test_with_settled_mode_off_every_push_gets_the_advisory_lenses(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    finders = Finders()
    deps = _deps(github, tmp_path, finders, None)
    await _push(deps, github, repo.head)
    github.resolved_threads.update(t.id for t in await github.review_threads(REPO, NUMBER))
    github.ci_runs[repo.head] = GREEN_CI
    await _push(deps, github, add_commit(repo, {"b.py": "y: int = 1\n"}))
    assert (finders.blocking_runs, finders.advisory_runs, len(finders.simplifier_prompts)) == (2, 2, 2)


async def test_per_lens_mode_skips_the_advisory_lenses_and_keeps_security(tmp_path: Path) -> None:
    """PRISM_FOCUSED_AGENTS=false: DRY is its own lens, and security, which blocks, is one too."""
    github, repo = _github(tmp_path)
    security: list[str] = []
    dry: list[str] = []
    advice = finding(1, path="a.py", title="Reuse x", priority=2)
    deps = replace(
        job_deps(github, tmp_path),
        memory=ReviewMemory(tmp_path / "steps"),
        settled=SettledMode(),
        lenses=(
            Lens("security", lens_agents([], kind="security", prompts=security)),
            Lens("dry", lens_agents([advice], kind="dry", prompts=dry), whole_pr=False),
        ),
    )
    await _push(deps, github, repo.head)
    assert (len(security), len(dry), len(github.inline_comments)) == (1, 1, 1)

    github.resolved_threads.update(t.id for t in await github.review_threads(REPO, NUMBER))
    github.ci_runs[repo.head] = GREEN_CI
    result = await _push(deps, github, add_commit(repo, {"a.py": "x: int = 3\n"}))
    assert (len(security), len(dry)) == (2, 1)
    assert "Advisory lenses skipped" in result.summary


async def test_with_nothing_advisory_configured_github_is_not_asked_and_no_skip_is_claimed(tmp_path: Path) -> None:
    github, repo = _github(tmp_path)
    finders = Finders()
    deps = replace(_deps(github, tmp_path, finders, SettledMode()), advisory=None, simplifier=None)
    github.ci_runs[repo.head] = GREEN_CI
    await _push(deps, github, repo.head)
    calls: list[str] = []
    real = github.check_runs

    async def counted(repo_: Repo, sha: str) -> list[CheckRun]:
        calls.append(sha)
        return await real(repo_, sha)

    github.check_runs = counted  # type: ignore[method-assign]
    result = await _push(deps, github, add_commit(repo, {"b.py": "y: int = 1\n"}))
    assert finders.blocking_runs == 2 and calls == []
    assert "Advisory lenses skipped" not in result.summary + result.details


# --- configuration ---

APP_ENV = {"GITHUB_APP_ID": "1", "GITHUB_APP_SLUG": "prism-bot", "GITHUB_WEBHOOK_SECRET": "s", "BOODLETON_API_KEY": "k"}


def _settings(tmp_path: Path, **env: str) -> Settings:
    key = tmp_path / "key.pem"
    key.write_text("fake-key")
    return Settings.from_env({**APP_ENV, "PRISM_PRIVATE_KEY_PATH": str(key), **env})


def test_settled_mode_is_on_by_default(tmp_path: Path) -> None:
    assert _settings(tmp_path).settled_mode == SettledMode(max_lines=200, max_files=10)


def test_settled_mode_limits_are_configurable(tmp_path: Path) -> None:
    settings = _settings(tmp_path, PRISM_SETTLED_MAX_LINES="50", PRISM_SETTLED_MAX_FILES="0")
    assert settings.settled_mode == SettledMode(max_lines=50, max_files=0)


def test_settled_mode_can_be_turned_off(tmp_path: Path) -> None:
    assert _settings(tmp_path, PRISM_SETTLED="false").settled_mode is None


@pytest.mark.parametrize("value", ["-1", "ten", "2.5"])
def test_a_malformed_limit_stops_startup(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError, match="PRISM_SETTLED_MAX_LINES"):
        _settings(tmp_path, PRISM_SETTLED_MAX_LINES=value)
