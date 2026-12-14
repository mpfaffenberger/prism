"""The per-repository object cache review checkouts are fetched from, and run_git's progress-based timeout."""

import asyncio
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from autoreviewer.github import Repo
from autoreviewer.review import gitcache, workspace
from autoreviewer.review.gitcache import GitCache
from autoreviewer.review.workspace import BASE, HEAD, PREVIOUS, GitError, RepoSource, fetch, run_git
from autoreviewer.web.config import Settings
from tests.review_fakes import GitRepo, add_commit, git, make_repo

TOKEN = "ghs_not_a_real_token_0123456789"


@pytest.fixture
def origin(tmp_path: Path) -> GitRepo:
    repo = make_repo(tmp_path / "origin")
    git(repo.path, "config", "uploadpack.allowFilter", "true")  # GitHub serves partial clones; mimic it
    return repo


@pytest.fixture
def cache(tmp_path: Path) -> GitCache:
    return GitCache(tmp_path / "cache")


def in_pack(directory: Path) -> int:
    counts = dict(line.split(": ") for line in git(directory, "count-objects", "-v").splitlines())
    return int(counts["in-pack"]) + int(counts["count"])


def has_object(directory: Path, oid: str) -> bool:
    env = {**os.environ, "GIT_NO_LAZY_FETCH": "1"}  # never from the origin: only what the cache holds
    return subprocess.run(["git", "cat-file", "-e", oid], cwd=directory, env=env, check=False).returncode == 0


async def rev(root: Path, ref: str) -> str:
    return (await run_git(root, "rev-parse", ref)).strip()


@pytest.mark.anyio
async def test_checkout_through_the_cache(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    ws = await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, token=TOKEN, cache=cache)

    assert await rev(ws.root, BASE) == origin.base
    assert await rev(ws.root, HEAD) == origin.head
    assert (ws.root / "notes.py").read_text() == "GREETING = 'hi'\n"
    assert "version = 1" in await run_git(ws.root, "show", f"{BASE}:uv.lock")
    # The checkout owns its objects: it doesn't borrow the cache's (which gc may drop at any time).
    assert not (ws.root / ".git/objects/info/alternates").exists()
    directory = cache.directory(origin.url)
    assert git(directory, "config", "remote.origin.url") == origin.url
    assert git(directory, "config", "remote.origin.partialclonefilter") == "blob:none"
    for root in (directory, ws.root / ".git"):
        for path in root.rglob("*"):
            if path.is_file():
                assert b"ghs_not_a_real_token" not in path.read_bytes(), path


@pytest.mark.anyio
async def test_cached_commits_need_no_network(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)
    shutil.move(origin.path, tmp_path / "gone")

    ws = await fetch(tmp_path / "b", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    assert await rev(ws.root, HEAD) == origin.head


@pytest.mark.anyio
async def test_a_new_commit_fetches_only_what_changed(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)
    directory = cache.directory(origin.url)
    before = in_pack(directory)
    newer = add_commit(origin, {"notes.py": "GREETING = 'hello'\n"})

    ws = await fetch(tmp_path / "b", url=origin.url, head=newer, base=origin.base, previous=origin.head, cache=cache)

    assert in_pack(directory) - before == 3  # the commit, its tree, the one changed blob
    assert ws.previous == origin.head
    assert await rev(ws.root, PREVIOUS) == origin.head
    assert (ws.root / "notes.py").read_text() == "GREETING = 'hello'\n"


@pytest.mark.anyio
async def test_a_vanished_previous_head_is_left_out(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    ws = await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, previous="f" * 40, cache=cache)

    assert ws.previous is None
    assert await rev(ws.root, HEAD) == origin.head


@pytest.mark.anyio
async def test_a_missing_required_commit_fails(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    with pytest.raises(GitError):
        await fetch(tmp_path / "a", url=origin.url, head="e" * 40, base=origin.base, cache=cache)


@pytest.mark.anyio
async def test_concurrent_reviews_share_the_cache(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    newer = add_commit(origin, {"stats.py": "X = 1\n"})
    spaces = await asyncio.gather(
        *(
            fetch(tmp_path / f"ws{i}", url=origin.url, head=head, base=origin.base, cache=cache)
            for i, head in enumerate([origin.head, newer, origin.head, newer])
        )
    )

    assert [await rev(ws.root, HEAD) for ws in spaces] == [origin.head, newer, origin.head, newer]


@pytest.mark.anyio
async def test_maintenance_expires_old_commits(origin: GitRepo, tmp_path: Path) -> None:
    cache = GitCache(tmp_path / "cache", retention_days=7)
    await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)
    directory = cache.directory(origin.url)
    before = in_pack(directory)
    stale = add_commit(origin, {"old.py": "OLD = 1\n" * 1000})
    await fetch(tmp_path / "b", url=origin.url, head=stale, base=origin.base, cache=cache)
    old_refs = git(directory, "for-each-ref", "--format=%(refname)", f"refs/prism/*/{stale}").split()
    for ref in old_refs:  # as if only a review eight days ago used it
        git(directory, "update-ref", "-d", ref)
        git(directory, "update-ref", f"refs/prism/2000-01-01/{stale}", stale)
    git(directory, "update-ref", "refs/prism/junk", origin.head)
    long_ago = time.time() - 2 * 24 * 3600
    os.utime(directory / "prism-maintained", (long_ago, long_ago))

    await fetch(tmp_path / "c", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    refs = git(directory, "for-each-ref", "--format=%(refname)", "refs/prism/").split()
    assert refs and all(not ref.startswith("refs/prism/2000-") and ref != "refs/prism/junk" for ref in refs)
    assert git(directory, "cat-file", "-t", origin.head) == "commit"
    assert not has_object(directory, stale)  # dropped with everything only it needed
    assert in_pack(directory) == before
    assert time.time() - (directory / "prism-maintained").stat().st_mtime < 60


@pytest.mark.anyio
async def test_a_cache_over_its_cap_is_dropped_and_refilled(origin: GitRepo, tmp_path: Path) -> None:
    cache = GitCache(tmp_path / "cache", max_bytes=1)
    await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)
    directory = cache.directory(origin.url)
    marker = directory / "marker"
    marker.touch()
    os.utime(directory / "prism-maintained", (0, 0))

    ws = await fetch(tmp_path / "b", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    assert not marker.exists()  # dropped, then filled again
    assert await rev(ws.root, HEAD) == origin.head


@pytest.mark.anyio
async def test_an_unusable_cache_is_replaced(origin: GitRepo, cache: GitCache, tmp_path: Path) -> None:
    directory = cache.directory(origin.url)
    directory.mkdir(parents=True)
    (directory / "garbage").write_text("not a repository")

    ws = await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    assert await rev(ws.root, HEAD) == origin.head


def test_cache_directory_per_repository(tmp_path: Path) -> None:
    cache = GitCache(tmp_path)
    assert cache.directory("https://github.com/Owner/Repo.git") == tmp_path / "owner" / "repo.git"
    assert cache.directory("https://github.com/owner/repo") == tmp_path / "owner" / "repo.git"
    for odd in ("https://github.com/owner/..", "https://github.com/owner/a/b", "file:///tmp/x"):
        assert cache.directory(odd).parent == tmp_path / "_other"


def test_git_settings_from_env() -> None:
    env = {"GITHUB_APP_ID": "1", "GITHUB_APP_SLUG": "s", "GITHUB_WEBHOOK_SECRET": "w", "BOODLETON_API_KEY": "k"}
    env["PRISM_PRIVATE_KEY_PATH"] = "/dev/null"
    settings = Settings.from_env(
        {
            **env,
            "PRISM_GIT_CACHE_DIR": "/data/c",
            "PRISM_GIT_STALL_TIMEOUT_S": "30",
            "PRISM_GIT_FETCH_TIMEOUT_S": "45",
            "PRISM_GIT_CACHE_MAX_MB": "10",
        }
    )
    cache = settings.git_cache()
    assert (cache.root, cache.stall_s, cache.fetch_timeout_s, cache.max_bytes) == (Path("/data/c"), 30, 45, 10 << 20)
    assert Settings.from_env(env).git_cache_dir == Path("/var/lib/prism/git-cache")
    for name in ("PRISM_GIT_STALL_TIMEOUT_S", "PRISM_GIT_FETCH_TIMEOUT_S", "PRISM_GIT_CACHE_MAX_MB"):
        with pytest.raises(ValueError, match=name):
            Settings.from_env({**env, name: "0"})


def fake_git(tmp_path: Path, script: str) -> dict[str, str]:
    (tmp_path / "git").write_text(f"#!/bin/sh\n{script}\n")
    (tmp_path / "git").chmod(0o700)
    return {"PATH": f"{tmp_path}:{os.defpath}"}


@pytest.mark.anyio
async def test_a_slow_fetch_that_keeps_reporting_progress_finishes(tmp_path: Path) -> None:
    env = fake_git(tmp_path, 'for i in 1 2 3 4 5 6; do echo "Receiving objects: $i" >&2; sleep 0.2; done; echo ok')
    assert await run_git(tmp_path, "fetch", env=env, stall=0.6, timeout=10) == "ok\n"


@pytest.mark.anyio
async def test_a_fetch_without_progress_is_stopped(tmp_path: Path) -> None:
    env = fake_git(tmp_path, 'echo "Receiving objects: 1" >&2; sleep 30')
    started = time.monotonic()
    with pytest.raises(GitError, match=r"made no progress for 0\.5s"):
        await run_git(tmp_path, "fetch", env=env, stall=0.5, timeout=10)
    assert time.monotonic() - started < 5


@pytest.mark.anyio
async def test_a_fetch_that_keeps_reporting_still_has_a_limit(tmp_path: Path) -> None:
    env = fake_git(tmp_path, 'while true; do echo "Receiving objects" >&2; sleep 0.1; done')
    with pytest.raises(GitError, match="timed out after 1s"):
        await run_git(tmp_path, "fetch", env=env, stall=0.5, timeout=1)


@pytest.mark.anyio
async def test_input_and_error_text(tmp_path: Path) -> None:
    progress = r"Receiving objects: 50%%\rReceiving objects: 100%%\n"
    env = fake_git(tmp_path, f'cat; printf "{progress}fatal: nope\\n" >&2; exit 1')
    with pytest.raises(GitError, match=r"^git fetch failed: fatal: nope$"):
        await run_git(tmp_path, "fetch", env=env, input="abc\n")
    env = fake_git(tmp_path, "cat")
    assert await run_git(tmp_path, "cat-file", env=env, input="abc\n") == "abc\n"


def test_defaults_are_generous() -> None:
    assert workspace.GIT_FETCH_TIMEOUT_S >= 3600 and workspace.GIT_STALL_S >= 60


@pytest.mark.anyio
async def test_blobs_come_in_batches(
    origin: GitRepo, cache: GitCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gitcache, "BLOB_BATCH", 1)
    ws = await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    packs = list((cache.directory(origin.url) / "objects/pack").glob("*.pack"))
    assert len(packs) == 1 + 6  # commits and trees, then a pack per blob: 2 stats.py, 2 uv.lock, notes.py, secrets
    assert await rev(ws.root, HEAD) == origin.head


@pytest.mark.anyio
async def test_a_fill_outlives_a_cancelled_review(
    origin: GitRepo, cache: GitCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetch_blobs = GitCache._fetch_blobs
    started = asyncio.Event()

    async def slow(*args: object, **kwargs: object) -> None:
        started.set()
        await asyncio.sleep(0.3)
        await fetch_blobs(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(GitCache, "_fetch_blobs", slow)
    review = asyncio.create_task(fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache))
    await started.wait()
    review.cancel()
    with pytest.raises(asyncio.CancelledError):
        await review
    await asyncio.gather(*gitcache._DETACHED)
    monkeypatch.setattr(GitCache, "_fetch_blobs", fetch_blobs)
    shutil.move(origin.path, tmp_path / "gone")

    ws = await fetch(tmp_path / "b", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    assert (ws.root / "notes.py").read_text() == "GREETING = 'hi'\n"


@pytest.mark.anyio
async def test_stdout_keeps_its_head_and_stderr_its_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(workspace, "MAX_GIT_OUTPUT", 8)
    monkeypatch.setattr(workspace, "_STDERR_TAIL", 64)
    meter = "Receiving objects\\r" * 20  # far more than the stderr tail kept
    env = fake_git(tmp_path, f'printf "0123456789abcdef"; printf "{meter}\\nfatal: late\\n" >&2; exit "${{FAIL:-0}}"')
    assert await run_git(tmp_path, "rev-list", env=env) == "01234567"
    assert await run_git(tmp_path, "rev-list", env=env, whole=True) == "0123456789abcdef"
    with pytest.raises(GitError, match=r"^git fetch failed: fatal: late$"):
        await run_git(tmp_path, "fetch", env={**env, "FAIL": "1"})


@pytest.mark.anyio
async def test_a_blob_list_beyond_the_output_cap_is_fetched_whole(
    origin: GitRepo, cache: GitCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Room for the other calls' few lines, not for the ~10 lines of both commits' objects.
    monkeypatch.setattr(workspace, "MAX_GIT_OUTPUT", 200)
    await fetch(tmp_path / "a", url=origin.url, head=origin.head, base=origin.base, cache=cache)
    shutil.move(origin.path, tmp_path / "gone")

    ws = await fetch(tmp_path / "b", url=origin.url, head=origin.head, base=origin.base, cache=cache)

    assert "version = 1" in await run_git(ws.root, "show", f"{BASE}:uv.lock")


class Tokens:
    async def read_token(self, repo: object) -> str:
        return TOKEN


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = Settings(
        app_id=1,
        app_slug="s",
        webhook_secret="w",
        private_key="k",
        boodleton_api_key="b",
        work_dir=tmp_path,
        git_cache_dir=tmp_path / "cache",
    )
    monkeypatch.setattr(Settings, "from_env", classmethod(lambda cls, env=None: settings))
    return settings


@pytest.fixture
def fetched_with(monkeypatch: pytest.MonkeyPatch) -> list[GitCache | None]:
    caches: list[GitCache | None] = []

    async def record(*_: object, cache: GitCache | None = None, **__: object) -> None:
        caches.append(cache)

    monkeypatch.setattr(workspace, "fetch", record)
    return caches


@pytest.mark.anyio
async def test_the_bot_checks_out_through_the_cache(settings: Settings, fetched_with: list[GitCache | None]) -> None:
    from autoreviewer.web.app import conversation_deps

    bot = conversation_deps(settings, Tokens())  # type: ignore[arg-type]
    await bot.source.checkout(Repo(1, "o", "r"), head="h", base="b", dest=settings.work_dir)

    assert [c.root if c else None for c in fetched_with] == [settings.git_cache_dir]


def test_the_cli_checks_out_through_the_cache(
    settings: Settings, fetched_with: list[GitCache | None], monkeypatch: pytest.MonkeyPatch
) -> None:
    from autoreviewer import ondemand

    sources: list[RepoSource] = []

    async def fake_review(*_: object, source: RepoSource, **__: object) -> object:
        sources.append(source)
        await source.checkout(Repo(1, "o", "r"), head="h", base="b", dest=settings.work_dir)
        raise RuntimeError("checked out; no review needed")

    monkeypatch.setattr(ondemand, "review_pr", fake_review)
    assert ondemand.run(["o/r#1"]) == ondemand.EXIT_ERROR

    assert len(sources) == 1
    assert [c.root if c else None for c in fetched_with] == [settings.git_cache_dir]
