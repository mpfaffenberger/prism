"""Tests for the 2 focused finder agents (blocking: correctness+security; advisory: DRY+docs+tests+simplify)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import PullRequestState, Repo
from autoreviewer.review.agents import (
    advisory_instructions,
    blocking_instructions,
    blocking_version,
    lens_version,
)
from autoreviewer.review.job import AdvisoryReview, BlockingReview, Reviewed, review_change
from autoreviewer.review.memory import ReviewMemory
from autoreviewer.review.schemas import (
    AdvisoryFinding,
    AdvisoryReport,
    BlockingFinding,
    BlockingReport,
    Suggestion,
    Verification,
)
from autoreviewer.review.simplify import SimplifyVerdict
from autoreviewer.web.app import ModelPlan, build_review_agents, enabled_advisory_kinds
from autoreviewer.web.config import Settings
from tests.review_fakes import FakeGitHub, GitRepo, LocalSource, git

APP_ENV = {
    "GITHUB_APP_ID": "1",
    "GITHUB_APP_SLUG": "prism-bot",
    "GITHUB_WEBHOOK_SECRET": "secret",
    "BOODLETON_API_KEY": "fake",
}

pytestmark = pytest.mark.anyio


def _repo(root: Path, base: dict[str, str], head: dict[str, str]) -> GitRepo:
    path = root / "repo"
    path.mkdir(parents=True)
    git(path, "init", "-q", "-b", "main")
    git(path, "config", "uploadpack.allowAnySHA1InWant", "true")
    for name, content in base.items():
        (path / name).write_text(content)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "base")
    base_sha = git(path, "rev-parse", "HEAD")
    for name, content in head.items():
        (path / name).write_text(content)
    git(path, "add", "-A")
    git(path, "commit", "-qm", "head")
    return GitRepo(path, base_sha, git(path, "rev-parse", "HEAD"))


def _output(result: object) -> FunctionModel:
    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        tool = info.output_tools[0]
        return ModelResponse(parts=[ToolCallPart(tool.name, result.model_dump())])  # type: ignore[attr-defined]

    return FunctionModel(respond)


def _failing() -> FunctionModel:
    def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        raise RuntimeError("model exploded")

    return FunctionModel(respond)


def _verdict(confirmed: bool, reason: str = "checked", *, priority: int | None = None) -> Agent[None, Verification]:
    return Agent(_output(Verification(confirmed=confirmed, reason=reason, priority=priority)), output_type=Verification)


def _simplify_verdict(confirmed: bool) -> Agent[None, SimplifyVerdict]:
    return Agent(_output(SimplifyVerdict(confirmed=confirmed, reason="checked")), output_type=SimplifyVerdict)


def test_blocking_and_advisory_schemas_expose_kind() -> None:
    blocking_schema = BlockingFinding.model_json_schema()
    assert "kind" in blocking_schema["properties"]
    assert set(blocking_schema["properties"]["kind"]["enum"]) == {"correctness", "security"}

    advisory_schema = AdvisoryFinding.model_json_schema()
    assert "kind" in advisory_schema["properties"]
    assert set(advisory_schema["properties"]["kind"]["enum"]) == {"dry", "docs", "tests"}


def test_blocking_and_advisory_prompts_and_version() -> None:
    instr = blocking_instructions()
    assert "correctness" in instr and "security" in instr
    assert blocking_version("qwen") != lens_version("qwen")

    adv = advisory_instructions(("dry", "docs"), include_simplify=True)
    assert 'kind="dry"' in adv and 'kind="docs"' in adv and "suggestions" in adv
    assert 'kind="tests"' not in adv

    adv_no_simplify = advisory_instructions(("tests",), include_simplify=False)
    assert 'kind="tests"' in adv_no_simplify
    assert "Return an empty `suggestions` list." in adv_no_simplify


def test_build_review_agents_defaults_to_two_focused_finders_with_independent_verifiers(tmp_path: Path) -> None:
    key = tmp_path / "key.pem"
    key.write_text("fake-key")
    env = {
        **APP_ENV,
        "PRISM_PRIVATE_KEY_PATH": str(key),
        "PRISM_DOCS": "true",
        "PRISM_TESTS": "true",
    }
    settings = Settings.from_env(env)
    assert settings.focused_agents is True
    assert enabled_advisory_kinds(settings) == ("dry", "docs", "tests")

    plan = ModelPlan.from_settings(settings)
    _corr, blocking, advisory, lenses, simplifier, version = build_review_agents(settings, plan)
    assert blocking is not None
    assert advisory is not None
    assert lenses == ()
    assert simplifier is None
    assert version == blocking_version(settings.models["correctness"], settings.reasoning.get("correctness"))

    # Even though deployment_profile pins docs.verifier and tests.verifier to the primary model,
    # every verifier in both focused agents must still be a different model from its finder.
    from autoreviewer.review.workspace import Workspace

    workspace = Workspace(tmp_path, "base", "head")
    b = blocking(workspace)
    assert isinstance(b.finder.model, Model)
    for kind, checker in b.verifiers.items():
        assert isinstance(checker, Agent) and isinstance(checker.model, Model)
        assert checker.model.model_name != b.finder.model.model_name, kind

    a = advisory(workspace)
    assert isinstance(a.finder.model, Model)
    assert a.kinds == ("dry", "docs", "tests")
    assert a.simplify_checker is not None
    for kind, checker in a.verifiers.items():
        assert isinstance(checker, Agent) and isinstance(checker.model, Model)
        assert checker.model.model_name != a.finder.model.model_name, kind
    assert isinstance(a.simplify_checker, Agent) and isinstance(a.simplify_checker.model, Model)
    assert a.simplify_checker.model.model_name != a.finder.model.model_name


def test_build_review_agents_falls_back_to_separate_lenses_when_disabled(tmp_path: Path) -> None:
    key = tmp_path / "key.pem"
    key.write_text("fake-key")
    settings = Settings.from_env({**APP_ENV, "PRISM_PRIVATE_KEY_PATH": str(key), "PRISM_FOCUSED_AGENTS": "false"})
    assert settings.focused_agents is False
    plan = ModelPlan.from_settings(settings)
    _corr, blocking, advisory, lenses, simplifier, version = build_review_agents(settings, plan)
    assert blocking is None
    assert advisory is None
    assert [spec.kind for spec in lenses] == ["security", "dry"]
    assert simplifier is not None
    assert version == lens_version(settings.models["correctness"], settings.reasoning.get("correctness"))


async def test_focused_blocking_and_advisory_route_each_kind_to_its_own_verifier(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {"app.py": "def ok(x: int) -> int:\n    return x\n"},
        {
            "app.py": (
                "def ok(x: int) -> int:\n"
                "    flag = x > 0\n"
                "    if flag:\n"
                "        return True\n"
                "    else:\n"
                "        return False\n"
            )
        },
    )
    state = PullRequestState(repo.head, repo.base, "open", False, "Refactor ok", "")
    called: list[str] = []

    def tracking_verifier(name: str, confirmed: bool) -> Agent[None, Verification]:
        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            called.append(name)
            tool = info.output_tools[0]
            return ModelResponse(
                parts=[ToolCallPart(tool.name, Verification(confirmed=confirmed, reason=name).model_dump())]
            )

        return Agent(FunctionModel(respond), output_type=Verification)

    blocking_report = BlockingReport(
        findings=[
            BlockingFinding(
                kind="correctness",
                path="app.py",
                line=4,
                priority=1,
                confidence=9,
                title="Returns bool instead of int",
                explanation="When x > 0, ok returns True instead of x.",
            ),
            BlockingFinding(
                kind="security",
                path="app.py",
                line=6,
                priority=1,
                confidence=9,
                title="False security alarm",
                explanation="Unreachable security claim.",
            ),
        ],
        overall_correct=False,
        reviewed=["app.py"],
    )
    advisory_report = AdvisoryReport(
        findings=[
            AdvisoryFinding(
                kind="dry",
                path="app.py",
                line=2,
                priority=2,
                confidence=8,
                title="Reinvents bool conversion",
                explanation="Duplicate check.",
            ),
            AdvisoryFinding(
                kind="docs",
                path="app.py",
                line=3,
                priority=3,
                confidence=8,
                title="Doc note",
                explanation="Stale comment.",
            ),
            AdvisoryFinding(
                kind="tests",
                path="app.py",
                line=5,
                priority=2,
                confidence=8,
                title="Ignored disabled kind",
                explanation="Tests was not enabled.",
            ),
        ],
        suggestions=[
            Suggestion(
                path="app.py",
                start_line=2,
                end_line=6,
                replacement="    return x > 0",
                title="Return the comparison directly",
                explanation="Removes redundant flag and if/else.",
            )
        ],
        reviewed=["app.py"],
    )

    reviewed = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(_output(blocking_report), output_type=BlockingReport),
            verifiers={
                "correctness": tracking_verifier("correctness", True),
                "security": tracking_verifier("security", False),
            },
        ),
        advisory=lambda _w: AdvisoryReview(
            finder=Agent(_output(advisory_report), output_type=AdvisoryReport),
            kinds=("dry", "docs"),
            verifiers={
                "dry": tracking_verifier("dry", True),
                "docs": tracking_verifier("docs", True),
            },
            simplify_checker=_simplify_verdict(True),
            max_posted=5,
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=1,
        state=state,
        head_sha=repo.head,
        memory=ReviewMemory(tmp_path / "steps"),
        lens_version="v-blocking",
    )

    assert isinstance(reviewed, Reviewed)
    posted = reviewed.outcome.posted
    assert {(f.kind, f.title) for f in posted} == {
        ("correctness", "Returns bool instead of int"),
        ("dry", "Reinvents bool conversion"),
        ("docs", "Doc note"),
        ("simplify", "Return the comparison directly"),
    }
    assert set(called) == {"correctness", "security", "dry", "docs"}
    assert reviewed.outcome.blocking is True
    assert reviewed.outcome.cut_short is False
    assert ("correctness", "app.py") in reviewed.outcome.covered
    assert ("security", "app.py") in reviewed.outcome.covered
    assert ("dry", "app.py") in reviewed.outcome.covered
    assert ("docs", "app.py") in reviewed.outcome.covered
    assert reviewed.remember is not None and len(reviewed.remember.findings) == 1


async def test_blocking_failure_fails_closed_while_advisory_failure_still_approves(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {"a.py": "def f(x: int) -> int:\n    return x\n"},
        {"a.py": "def f(x: int) -> int:\n    return x + 1\n"},
    )
    state = PullRequestState(repo.head, repo.base, "open", False, "Bump", "")

    # Blocking failure -> cut_short=True (never approves), both correctness and security marked failed.
    failed_blocking = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(_failing(), output_type=BlockingReport),
            verifiers={"correctness": _verdict(True), "security": _verdict(True)},
        ),
        advisory=lambda _w: AdvisoryReview(
            finder=Agent(
                _output(AdvisoryReport(findings=[], suggestions=[], reviewed=["a.py"])), output_type=AdvisoryReport
            ),
            kinds=("dry",),
            verifiers={"dry": _verdict(True)},
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=1,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(failed_blocking, Reviewed)
    assert failed_blocking.outcome.cut_short is True
    assert failed_blocking.outcome.failed >= {"correctness", "security"}

    # Advisory failure alone -> blocking succeeds, cut_short=False, approves cleanly.
    failed_advisory = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(
                _output(BlockingReport(findings=[], overall_correct=True, reviewed=["a.py"])),
                output_type=BlockingReport,
            ),
            verifiers={"correctness": _verdict(True), "security": _verdict(True)},
        ),
        advisory=lambda _w: AdvisoryReview(
            finder=Agent(_failing(), output_type=AdvisoryReport),
            kinds=("dry", "docs"),
            verifiers={"dry": _verdict(True), "docs": _verdict(True)},
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=2,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(failed_advisory, Reviewed)
    assert failed_advisory.outcome.cut_short is False
    assert failed_advisory.outcome.blocking is False
    assert failed_advisory.outcome.failed == {"dry", "docs"}


async def test_advisory_per_kind_cap_limits_each_category_independently(tmp_path: Path) -> None:
    body = "\n".join(f"x{i}: int = {i}" for i in range(1, 12)) + "\n"
    repo = _repo(tmp_path, {"a.py": "x0: int = 0\n"}, {"a.py": body})
    state = PullRequestState(repo.head, repo.base, "open", False, "Add vars", "")
    findings = [
        AdvisoryFinding(kind="dry", path="a.py", line=i, priority=2, confidence=9, title=f"dry {i}", explanation="d")
        for i in range(1, 5)
    ] + [
        AdvisoryFinding(kind="docs", path="a.py", line=i, priority=2, confidence=9, title=f"doc {i}", explanation="d")
        for i in range(5, 9)
    ]
    reviewed = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(
                _output(BlockingReport(findings=[], overall_correct=True, reviewed=["a.py"])),
                output_type=BlockingReport,
            ),
            verifiers={"correctness": _verdict(True), "security": _verdict(True)},
        ),
        advisory=lambda _w: AdvisoryReview(
            finder=Agent(
                _output(AdvisoryReport(findings=findings, suggestions=[], reviewed=["a.py"])),
                output_type=AdvisoryReport,
            ),
            kinds=("dry", "docs"),
            verifiers={"dry": _verdict(True), "docs": _verdict(True)},
            max_posted=2,
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=3,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(reviewed, Reviewed)
    assert sum(f.kind == "dry" for f in reviewed.outcome.posted) == 2
    assert sum(f.kind == "docs" for f in reviewed.outcome.posted) == 2
    # Both hit their cap, so neither is marked fully covered for settle_fixed.
    assert ("dry", "a.py") not in reviewed.outcome.covered
    assert ("docs", "a.py") not in reviewed.outcome.covered
