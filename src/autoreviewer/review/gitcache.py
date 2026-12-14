"""A persistent object cache per repository, that review checkouts are fetched from.

Every review used to fetch its commits from GitHub straight into a fresh directory: tens of megabytes per review
for a large repository, which can't finish when GitHub is slow. The cache keeps one bare, shallow, blobless
(`--filter=blob:none`) repository per GitHub repository under Prism's data dir. A review fetches into it only the
commits it lacks (trees only, which are small), then, in one batch, only the blobs of those commits' trees that it
lacks: after the first review of a repository, about the files the PR changed. The checkout is then fetched from the
cache on local disk, so it shares nothing with the cache afterwards: the cache may be gc'd, or dropped, whenever its
lock is held.

Growth is bounded: each commit a review uses gets a ref named for the day (`refs/prism/<date>/<sha>`). At most once a
day, refs older than the retention are deleted and the cache is gc'd; a cache still over its size cap is dropped and
filled again by the next review.

The token never touches disk: it reaches git through GIT_CONFIG_* environment variables, only for GitHub fetches.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import logging
import os
import re
import shutil
import time
from collections.abc import AsyncIterator, Coroutine, Mapping, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from autoreviewer.review.workspace import FETCH_ARGS, GIT_FETCH_TIMEOUT_S, GIT_STALL_S, GitError, run_git

logger = logging.getLogger("autoreviewer.gitcache")

_GITHUB = re.compile(r"https://github\.com/([A-Za-z0-9-]+)/([A-Za-z0-9._-]+?)(?:\.git)?")
BLOB_BATCH = 2000
_REF_PREFIX = "refs/prism/"
_STAMP = "prism-maintained"
_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


@dataclass(frozen=True)
class GitCache:
    root: Path
    stall_s: float = GIT_STALL_S
    """A fetch from GitHub that reports no progress for this long is stopped."""
    fetch_timeout_s: float = GIT_FETCH_TIMEOUT_S
    """A fetch from GitHub (or a gc) is stopped after this long even while it makes progress."""
    retention_days: int = 7
    """Commits no review used for this long become unreachable, and gc drops what only they needed."""
    max_bytes: int = 4 * 1024**3
    """A repository's cache still bigger than this after gc is dropped and filled again."""
    maintain_every_s: float = 24 * 3600

    def directory(self, url: str) -> Path:
        """`<root>/<owner>/<name>.git` for a GitHub URL (names are case-insensitive there), else by the URL's hash."""
        match = _GITHUB.fullmatch(url)
        if match and match[2].strip("."):
            return self.root / match[1].lower() / f"{match[2].lower()}.git"
        return self.root / "_other" / f"{hashlib.sha256(url.encode()).hexdigest()[:32]}.git"

    @asynccontextmanager
    async def filled(
        self, url: str, auth: Mapping[str, str], *, required: Sequence[str], optional: Sequence[str] = ()
    ) -> AsyncIterator[str]:
        """Hold the repository's cache with `required` and `optional` commits in it (their trees complete), and yield
        its URL to fetch them from. Raises GitError if a required commit can't be fetched; an optional one that
        can't (e.g. a head force-pushed away) is just left out."""
        directory = self.directory(url)
        # The fill goes on if the review is cancelled (e.g. at its deadline): a large repository's first fill can
        # take longer than a review may, and the next review then finds the cache warm.
        await asyncio.shield(_detached(self._fill(directory, url, auth, required, optional)))
        async with _locked(directory):
            # Quick: all there, unless another review's maintenance dropped the cache in between. An optional commit
            # that wasn't fetchable just now isn't tried again.
            available = await self._present(directory, optional) if directory.exists() else []
            await self._fill_locked(directory, url, auth, required, available)
            yield directory.as_uri()

    async def _fill(
        self, directory: Path, url: str, auth: Mapping[str, str], required: Sequence[str], optional: Sequence[str]
    ) -> None:
        async with _locked(directory):
            await self._fill_locked(directory, url, auth, required, optional)

    async def _fill_locked(
        self, directory: Path, url: str, auth: Mapping[str, str], required: Sequence[str], optional: Sequence[str]
    ) -> None:
        await self._maintain(directory)
        await self._init(directory, url)
        await self._fetch_commits(directory, auth, required)
        for commit in optional:
            try:
                await self._fetch_commits(directory, auth, [commit])
            except GitError as error:
                logger.info("optional commit %s not fetched: %s", commit, error)
        present = await self._present(directory, [*required, *optional])
        await self._fetch_blobs(directory, auth, present)
        await self._keep(directory, present)

    async def _init(self, directory: Path, url: str) -> None:
        if directory.exists():
            try:
                await run_git(directory, "rev-parse", "--git-dir")
            except GitError as error:
                logger.warning("dropping unusable git cache %s: %s", directory, error)
                await asyncio.to_thread(shutil.rmtree, directory)
        if not directory.exists():
            scratch = await self._create(directory.with_name(f"{directory.name}.new"), url)
            scratch.rename(directory)  # a crash mid-init leaves only the scratch directory
        await run_git(directory, "config", "remote.origin.url", url)  # no credentials: those come through env

    async def _create(self, directory: Path, url: str) -> Path:
        directory.parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(shutil.rmtree, directory, True)
        await run_git(directory.parent, "init", "-q", "--bare", directory.name)
        for key, value in (
            ("remote.origin.url", url),
            ("remote.origin.promisor", "true"),
            ("remote.origin.partialclonefilter", "blob:none"),
            ("gc.auto", "0"),  # gc runs only in _maintain, under the lock
            ("maintenance.auto", "false"),
            # Serve the review checkouts and _compact (which fetch blobs by ID, with a filter) from here.
            ("uploadpack.allowFilter", "true"),
            ("uploadpack.allowAnySHA1InWant", "true"),
        ):
            await run_git(directory, "config", key, value)
        (directory / _STAMP).touch()
        return directory

    async def _present(self, directory: Path, commits: Sequence[str]) -> list[str]:
        unique = list(dict.fromkeys(commits))
        if not unique:
            return []
        listing = await run_git(directory, "cat-file", "--batch-check", input="".join(f"{c}\n" for c in unique))
        found = {line.split()[0] for line in listing.splitlines() if line.split()[1:2] == ["commit"]}
        return [c for c in unique if c in found]

    async def _fetch_commits(self, directory: Path, auth: Mapping[str, str], commits: Sequence[str]) -> None:
        present = set(await self._present(directory, commits))
        missing = [c for c in dict.fromkeys(commits) if c not in present]
        if missing:
            await run_git(
                directory,
                *FETCH_ARGS,
                "--no-write-fetch-head",
                "--depth=1",
                "--filter=blob:none",
                "origin",
                *missing,
                env=auth,
                stall=self.stall_s,
                timeout=self.fetch_timeout_s,
            )

    async def _fetch_blobs(self, directory: Path, auth: Mapping[str, str], commits: Sequence[str]) -> None:
        """Every blob of `commits`' trees the cache lacks, in one request (what a partial clone's checkout does)."""
        if not commits:
            return
        listing = await run_git(
            directory,
            "rev-list",
            "--objects",
            "--no-object-names",
            "--no-walk",
            "--missing=print",
            *commits,
            whole=True,  # a cut list would leave the cache short of blobs, and every later fill just as short
        )
        missing = [line[1:] for line in listing.splitlines() if line.startswith("?")]
        # In batches, each its own pack: a fill that's stopped part way keeps what it got.
        for start in range(0, len(missing), BLOB_BATCH):
            await run_git(
                directory,
                *FETCH_ARGS,
                "--no-write-fetch-head",
                "--recurse-submodules=no",
                "--filter=blob:none",
                "--stdin",
                "origin",
                input="".join(f"{oid}\n" for oid in missing[start : start + BLOB_BATCH]),
                env=auth,
                stall=self.stall_s,
                timeout=self.fetch_timeout_s,
            )

    async def _keep(self, directory: Path, commits: Sequence[str]) -> None:
        """Today's refs for `commits`: they keep them through gc, and let the checkout fetch them by SHA."""
        day = datetime.now(UTC).date().isoformat()
        if commits:
            updates = "".join(f"update {_REF_PREFIX}{day}/{c} {c}\n" for c in commits)
            await run_git(directory, "update-ref", "--stdin", input=updates)

    async def _maintain(self, directory: Path) -> None:
        """At most every `maintain_every_s`: expire old refs and drop what only they kept, then drop the whole cache
        if it's still over its cap. Failures are logged, never raised: the review goes on with the cache as is."""
        stamp = directory / _STAMP
        with suppress(FileNotFoundError):
            if time.time() - stamp.stat().st_mtime < self.maintain_every_s:
                return
        if not directory.exists():
            return
        try:
            refs = await self._refs(directory)
            cutoff = (datetime.now(UTC) - timedelta(days=self.retention_days)).date().isoformat()
            kept = {ref: sha for ref, sha in refs.items() if _day(ref) >= cutoff}
            if kept != refs:
                await self._compact(directory, kept)
            else:
                await run_git(directory, "gc", "--quiet", timeout=self.fetch_timeout_s)
        except GitError as error:
            logger.warning("git cache maintenance of %s failed: %s", directory, error)
        size = await asyncio.to_thread(_size, directory)
        if size > self.max_bytes:
            logger.warning("dropping git cache %s: %d bytes, over its cap of %d", directory, size, self.max_bytes)
            await asyncio.to_thread(shutil.rmtree, directory, True)
            return
        stamp.touch()

    async def _refs(self, directory: Path) -> dict[str, str]:
        listing = await run_git(directory, "for-each-ref", "--format=%(objectname) %(refname)", _REF_PREFIX)
        return {ref: sha for sha, ref in (line.split(" ", 1) for line in listing.splitlines())}

    async def _compact(self, directory: Path, kept: Mapping[str, str]) -> None:
        """Replace the cache with one holding only the `kept` refs' commits and their trees' blobs, copied from it.

        Not `git gc`: gc never drops objects a promisor remote sent (all of the cache's), reachable or not."""
        url = (await run_git(directory, "config", "remote.origin.url")).strip()
        fresh = await self._create(directory.with_name(f"{directory.name}.new"), directory.as_uri())
        commits = list(dict.fromkeys(kept.values()))
        await self._fetch_commits(fresh, {}, commits)
        await self._fetch_blobs(fresh, {}, commits)
        if kept:
            updates = "".join(f"update {ref} {sha}\n" for ref, sha in kept.items())
            await run_git(fresh, "update-ref", "--stdin", input=updates)
        await run_git(fresh, "config", "remote.origin.url", url)
        stale = directory.with_name(f"{directory.name}.old")
        await asyncio.to_thread(shutil.rmtree, stale, True)
        directory.rename(stale)
        fresh.rename(directory)
        await asyncio.to_thread(shutil.rmtree, stale, True)


def _day(ref: str) -> str:
    """The day a ref of ours was last used ("" for any other ref: it expires at once)."""
    parts = ref.removeprefix(_REF_PREFIX).split("/")
    ours = len(parts) == 2 and _DAY.fullmatch(parts[0]) and _SHA.fullmatch(parts[1])
    return parts[0] if ours else ""


def _size(directory: Path) -> int:
    total = 0
    for parent, _, files in os.walk(directory):
        for name in files:
            with suppress(OSError):
                total += os.lstat(os.path.join(parent, name)).st_size
    return total


_DETACHED: set[asyncio.Task[None]] = set()


def _detached(coroutine: Coroutine[None, None, None]) -> asyncio.Task[None]:
    """A task that runs to its end whoever stops waiting for it (kept referenced until then)."""
    task = asyncio.get_running_loop().create_task(coroutine)
    _DETACHED.add(task)
    task.add_done_callback(_finished)
    return task


def _finished(task: asyncio.Task[None]) -> None:
    _DETACHED.discard(task)
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.info("git cache fill ended: %s", error)


@asynccontextmanager
async def _locked(directory: Path) -> AsyncIterator[None]:
    """An exclusive lock per repository, across processes and within one. Polled rather than blocking in a thread,
    so a cancelled review stops waiting at once instead of taking the lock later and never releasing it."""
    directory.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory.with_name(f"{directory.name}.lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(0.2)
        yield
    finally:
        os.close(fd)  # releases the lock
