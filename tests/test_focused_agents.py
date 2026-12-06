"""Tests for the 2 focused finder agents (blocking: correctness+security; advisory: DRY+docs+tests+simplify)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.function import AgentInfo, FunctionModel

from autoreviewer.github import PullRequestState, Repo
from autoreviewer.model_config import PrismConfig
from autoreviewer.model_pool import ModelPool
from autoreviewer.review.agents import (
    REPORT_TOOL,
    advisory_instructions,
    blocking_agent,
    blocking_instructions,
    blocking_version,
    lens_version,
    with_lanes,
)
from autoreviewer.review.deadline import Deadline
from autoreviewer.review.job import AdvisoryReview, BlockingReview, Reviewed, review_and_post, review_change
from autoreviewer.review.memory import ReviewMemory, conversation_id
from autoreviewer.review.pipeline import MAX_FINDINGS, select_checker
from autoreviewer.review.schemas import (
    AdvisoryFinding,
    AdvisoryReport,
    BlockingFinding,
    BlockingReport,
    Suggestion,
    Verification,
)
from autoreviewer.review.simplify import SimplifyVerdict
from autoreviewer.review.workspace import Workspace
from autoreviewer.web.app import ModelPlan, build_review_agents, enabled_advisory_kinds, models_note, select_blocking
from autoreviewer.web.config import Settings, models_from
from autoreviewer.web.routing import PullRequestUpdated
from tests.reference_profile import DEEPSEEK, QWEN
from tests.review_fakes import FakeGitHub, GitRepo, LocalSource, add_commit, git, job_deps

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
    assert reviewed.remember is not None
    # The advisory findings are remembered too, each with its kind, so a continued review can recall them.
    assert {(f["kind"], f["title"]) for f in reviewed.remember.findings} == {
        ("correctness", "[P1] Returns bool instead of int"),
        ("dry", "[P2] Reinvents bool conversion"),
        ("docs", "[P3] Doc note"),
        ("simplify", "[P3] Return the comparison directly"),
    }
    assert [d["title"] for d in reviewed.remember.dropped] == ["False security alarm"]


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


def test_advisory_kinds_filtering_respects_switches(tmp_path: Path) -> None:
    key = tmp_path / "key.pem"
    key.write_text("fake-key")
    # Default env: dry on, docs and tests off.
    default_settings = Settings.from_env({**APP_ENV, "PRISM_PRIVATE_KEY_PATH": str(key)})
    assert enabled_advisory_kinds(default_settings) == ("dry",)
    _corr, _blocking, advisory, _lenses, _simplifier, _version = build_review_agents(
        default_settings, ModelPlan.from_settings(default_settings)
    )
    assert advisory is not None
    spec = advisory(Workspace(tmp_path, "base", "head"))
    assert spec.kinds == ("dry",)
    assert set(spec.verifiers) == {"dry"}

    # All advisory switches and simplify off -> no advisory agent built at all.
    off_settings = Settings.from_env(
        {
            **APP_ENV,
            "PRISM_PRIVATE_KEY_PATH": str(key),
            "PRISM_DRY": "false",
            "PRISM_DOCS": "false",
            "PRISM_TESTS": "false",
            "PRISM_SIMPLIFY": "false",
        }
    )
    assert enabled_advisory_kinds(off_settings) == ()
    _, _, advisory_off, _, _, _ = build_review_agents(off_settings, ModelPlan.from_settings(off_settings))
    assert advisory_off is None


async def test_disabled_advisory_kind_in_report_is_neither_verified_nor_posted(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"a.py": "x = 1\n"}, {"a.py": "x = 2\n"})
    state = PullRequestState(repo.head, repo.base, "open", False, "Update x", "")
    called: list[str] = []

    def tracking_verifier(name: str) -> Agent[None, Verification]:
        def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
            called.append(name)
            tool = info.output_tools[0]
            return ModelResponse(
                parts=[ToolCallPart(tool.name, Verification(confirmed=True, reason=name).model_dump())]
            )

        return Agent(FunctionModel(respond), output_type=Verification)

    report = AdvisoryReport(
        findings=[
            AdvisoryFinding(
                kind="docs", path="a.py", line=1, priority=3, confidence=9, title="Disabled docs", explanation="Off."
            )
        ],
        suggestions=[],
        reviewed=["a.py"],
    )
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
            finder=Agent(_output(report), output_type=AdvisoryReport),
            kinds=("dry",),
            verifiers={"dry": tracking_verifier("dry")},
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=4,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(reviewed, Reviewed)
    assert called == []
    assert reviewed.outcome.posted == []


def test_select_blocking_pins_pool_choice_and_routes_checkers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    capacities = {"blocking:a": 5, "blocking:b": 1, "blocking:c": 1}

    async def respond(_messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart("ok")])

    def resolve(self: PrismConfig, spec: str) -> tuple[Model, int]:
        name = spec.split(":")[1]
        model = FunctionModel(respond, model_name=name)
        return with_lanes(model, spec, self.lane_count(spec)), self.compact_at[spec]

    monkeypatch.setattr(PrismConfig, "resolve", resolve)
    cfg = PrismConfig.model_validate({"pool": capacities, "compact_at": {s: 100 + i for i, s in enumerate(capacities)}})
    pool = ModelPool(cfg)

    chosen: list[Model] = []
    real_choose = pool.choose

    def spy_choose(*, excluding: str | None = None) -> tuple[Model, int]:
        result = real_choose(excluding=excluding)
        chosen.append(result[0])
        return result

    monkeypatch.setattr(pool, "choose", spy_choose)
    factory, version = select_blocking(pool)
    assert len(chosen) == 1
    choice_model = chosen[0]
    assert version == blocking_version("pool:" + pool.key(choice_model))

    spec = factory(Workspace(tmp_path, "base", "head"))
    # Building the review must use the pinned choice without calling pool.choose() again.
    assert len(chosen) == 1
    assert isinstance(spec.finder.model, Model) and spec.finder.model.model_name == choice_model.model_name
    for kind in ("correctness", "security"):
        checker = spec.verifiers[kind]
        assert callable(checker)
        checker_model = select_checker(checker).model
        assert isinstance(checker_model, Model)
        assert checker_model.model_name != choice_model.model_name


async def test_cross_kind_same_line_merge_keeps_more_urgent_finding(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"a.py": "x = 1\n"}, {"a.py": "x = eval(input())\n"})
    state = PullRequestState(repo.head, repo.base, "open", False, "Use eval", "")
    report = BlockingReport(
        findings=[
            BlockingFinding(
                kind="correctness",
                path="a.py",
                line=1,
                priority=1,
                confidence=9,
                title="Bad input handling",
                explanation="Crashes on non-expressions.",
            ),
            BlockingFinding(
                kind="security",
                path="a.py",
                line=1,
                priority=0,
                confidence=10,
                title="Arbitrary code execution via eval",
                explanation="Evaluates untrusted input.",
            ),
        ],
        overall_correct=False,
        reviewed=["a.py"],
    )
    reviewed = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(_output(report), output_type=BlockingReport),
            verifiers={"correctness": _verdict(True), "security": _verdict(True)},
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=5,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(reviewed, Reviewed)
    assert [(f.kind, f.priority, f.title) for f in reviewed.outcome.posted] == [
        ("security", 0, "Arbitrary code execution via eval")
    ]
    assert [(f.kind, f.priority, f.title) for f in reviewed.outcome.merged] == [
        ("correctness", 1, "Bad input handling")
    ]


async def test_remember_unverified_includes_security_when_verifier_fails(tmp_path: Path) -> None:
    repo = _repo(tmp_path, {"a.py": "x = 1\n"}, {"a.py": "x = eval(input())\n"})
    state = PullRequestState(repo.head, repo.base, "open", False, "Use eval", "")
    report = BlockingReport(
        findings=[
            BlockingFinding(
                kind="security",
                path="a.py",
                line=1,
                priority=0,
                confidence=10,
                title="Code injection",
                explanation="Evaluates untrusted input.",
            )
        ],
        overall_correct=False,
        reviewed=["a.py"],
    )
    reviewed = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(_output(report), output_type=BlockingReport),
            verifiers={
                "correctness": _verdict(True),
                "security": Agent(_failing(), output_type=Verification),
            },
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=6,
        state=state,
        head_sha=repo.head,
        memory=ReviewMemory(tmp_path / "steps"),
        lens_version="v-blocking",
    )
    assert isinstance(reviewed, Reviewed)
    assert reviewed.remember is not None
    assert [u["title"] for u in reviewed.remember.unverified] == ["Code injection"]


@pytest.mark.parametrize("report_first", [True, False])
async def test_timed_out_focused_blocking_finder_is_cut_short_and_uncovers_both_kinds(
    tmp_path: Path, report_first: bool
) -> None:
    repo = _repo(tmp_path, {"a.py": "x = 1\n"}, {"a.py": "x = 2\n"})
    state = PullRequestState(repo.head, repo.base, "open", False, "Bump x", "")

    async def stuck_blocking(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
        if report_first and len(messages) == 1:
            return ModelResponse(
                parts=[
                    ToolCallPart(
                        REPORT_TOOL,
                        {
                            "finding": {
                                "kind": "correctness",
                                "path": "a.py",
                                "line": 1,
                                "priority": 1,
                                "confidence": 9,
                                "title": "Wrong value",
                                "explanation": "x should stay 1.",
                            }
                        },
                    )
                ]
            )
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    def blocking_factory(_w: Workspace) -> BlockingReview:
        return BlockingReview(
            finder=Agent(FunctionModel(stuck_blocking), output_type=BlockingReport),
            verifiers={"correctness": _verdict(True), "security": _verdict(True)},
        )

    # First check review_change directly: cut_short=True and neither blocking kind is covered.
    async with asyncio.timeout(5):
        reviewed = await review_change(
            reader=FakeGitHub(repo),
            source=LocalSource(repo),
            agents=Mock(),
            blocking=blocking_factory,
            work_dir=tmp_path,
            repo=Repo(1, "o", "r"),
            number=7,
            state=state,
            head_sha=repo.head,
            deadline=Deadline(soft_s=3600, checking_s=0.2),
        )
    assert isinstance(reviewed, Reviewed)
    assert reviewed.outcome.cut_short is True
    assert ("correctness", "a.py") not in reviewed.outcome.covered
    assert ("security", "a.py") not in reviewed.outcome.covered

    # Also verify through review_and_post that the posted review event is never APPROVE.
    github = FakeGitHub(repo)
    deps = replace(job_deps(github, tmp_path), blocking=blocking_factory, hard_deadline_s=1.0)
    async with asyncio.timeout(5):
        await review_and_post(deps, PullRequestUpdated(1, "o", "r", 7, repo.head))
    assert github.reviews and github.reviews[0]["event"] != "APPROVE"


async def test_blocking_per_kind_finding_budget_and_over_cap_handling(tmp_path: Path) -> None:
    lines = "\n".join(f"v{i} = {i}" for i in range(1, MAX_FINDINGS + 5)) + "\n"
    repo = _repo(tmp_path, {"a.py": "v0 = 0\n"}, {"a.py": lines})
    state = PullRequestState(repo.head, repo.base, "open", False, "Many lines", "")

    # 25 correctness findings + 1 security finding: security must still get its own budget and be verified.
    corr_25 = [
        BlockingFinding(
            kind="correctness", path="a.py", line=i, priority=2, confidence=9, title=f"c{i}", explanation="c"
        )
        for i in range(1, MAX_FINDINGS + 1)
    ]
    sec_1 = BlockingFinding(
        kind="security", path="a.py", line=1, priority=0, confidence=10, title="sec bug", explanation="s"
    )
    reviewed = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(
                _output(BlockingReport(findings=[*corr_25, sec_1], overall_correct=False, reviewed=["a.py"])),
                output_type=BlockingReport,
            ),
            verifiers={"correctness": _verdict(False), "security": _verdict(True)},
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=8,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(reviewed, Reviewed)
    assert [(f.kind, f.title) for f in reviewed.outcome.posted] == [("security", "sec bug")]
    assert reviewed.outcome.cut_short is False

    # 26 security findings (all rejected by verifier): 26th hits cap -> cut_short=True, security uncovered.
    sec_26 = [
        BlockingFinding(kind="security", path="a.py", line=i, priority=1, confidence=9, title=f"s{i}", explanation="s")
        for i in range(1, MAX_FINDINGS + 2)
    ]
    capped = await review_change(
        reader=FakeGitHub(repo),
        source=LocalSource(repo),
        agents=Mock(),
        blocking=lambda _w: BlockingReview(
            finder=Agent(
                _output(BlockingReport(findings=sec_26, overall_correct=False, reviewed=["a.py"])),
                output_type=BlockingReport,
            ),
            verifiers={"correctness": _verdict(True), "security": _verdict(False)},
        ),
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=9,
        state=state,
        head_sha=repo.head,
    )
    assert isinstance(capped, Reviewed)
    assert capped.outcome.cut_short is True
    assert "security" in capped.outcome.cut
    assert len(capped.outcome.over_cap) == 1
    assert ("security", "a.py") not in capped.outcome.covered


async def test_blocking_continuation_only_covers_changed_since_files(tmp_path: Path) -> None:
    repo = _repo(
        tmp_path,
        {"a.py": "a = 1\n", "b.py": "b = 1\n"},
        {"a.py": "a = 2\n", "b.py": "b = 2\n"},
    )
    memory = ReviewMemory(tmp_path / "steps")
    empty_report = BlockingReport(findings=[], overall_correct=True, reviewed=["a.py", "b.py"])

    def blocking_factory(w: Workspace) -> BlockingReview:
        return BlockingReview(
            finder=blocking_agent(_output(empty_report), w),
            verifiers={"correctness": _verdict(True), "security": _verdict(True)},
        )

    github = FakeGitHub(repo)
    first = await review_change(
        reader=github,
        source=LocalSource(repo),
        agents=Mock(),
        blocking=blocking_factory,
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=10,
        state=PullRequestState(repo.head, repo.base, "open", False, "Two files", ""),
        head_sha=repo.head,
        memory=memory,
        lens_version="v-blocking",
    )
    assert isinstance(first, Reviewed) and first.remember is not None
    memory.remember(conversation_id(Repo(1, "o", "r"), 10), first.remember)
    assert {("correctness", "a.py"), ("security", "a.py"), ("correctness", "b.py"), ("security", "b.py")} <= (
        first.outcome.covered
    )

    # Follow-up push changes only b.py; a.py was not re-read and must not be marked covered.
    next_head = add_commit(repo, {"b.py": "b = 3\n"})
    second = await review_change(
        reader=github,
        source=LocalSource(repo),
        agents=Mock(),
        blocking=blocking_factory,
        work_dir=tmp_path,
        repo=Repo(1, "o", "r"),
        number=10,
        state=PullRequestState(next_head, repo.base, "open", False, "Two files", ""),
        head_sha=next_head,
        memory=memory,
        lens_version="v-blocking",
    )
    assert isinstance(second, Reviewed)
    assert ("correctness", "b.py") in second.outcome.covered
    assert ("security", "b.py") in second.outcome.covered
    assert ("correctness", "a.py") not in second.outcome.covered
    assert ("security", "a.py") not in second.outcome.covered


def test_models_note_focused_mode_matches_actual_finders_and_independent_verifiers() -> None:
    base = Settings(app_id=1, app_slug="s", webhook_secret="w", private_key="k", boodleton_api_key="b")
    # With DRY + docs + tests on, focused advisory runs on DRY's finder (QWEN) and falls back docs/tests
    # checkers from QWEN to dry.verifier (DEEPSEEK).
    all_adv = replace(base, dry=True, docs=True, tests=True, focused_agents=True)
    assert models_note(all_adv) == f"correctness, security, DRY, docs and tests by `{QWEN}`, verified by `{DEEPSEEK}`"
    # Pinned security=DEEPSEEK, security.verifier=QWEN still runs security in the blocking finder on QWEN,
    # with security's checker falling back to correctness.verifier (DEEPSEEK).
    pinned = replace(
        base,
        models=models_from({"PRISM_MODELS": f"security={DEEPSEEK},security.verifier={QWEN}"}),
        dry=True,
        focused_agents=True,
    )
    assert models_note(pinned) == f"correctness, security and DRY by `{QWEN}`, verified by `{DEEPSEEK}`"
