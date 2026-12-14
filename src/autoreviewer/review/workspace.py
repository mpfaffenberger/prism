"""A git checkout of the PR head, with the merge-base present, for the reviewers to explore.

Verified against GitHub before use: two commits fetched by SHA at depth 1 diff fine; a token passed
through GIT_CONFIG_* environment variables is never written to .git; core.symlinks=false checks a
symlink out as a plain file holding its target, so a PR can't point the read tools outside the repo.

Every git call goes through `run_git`, which ignores system/user config and hooks.
"""

from __future__ import annotations

import asyncio
import base64
import os
import re
import signal
from collections.abc import Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from autoreviewer.github import Repo
from autoreviewer.review.diff import ChangedPath, added_lines, parse_changes, split_git_diff

if TYPE_CHECKING:
    from autoreviewer.review.gitcache import GitCache

BASE, HEAD, PREVIOUS = "base", "head", "previous"
"""Branch names the reviewers use: `git diff base head` is exactly the PR's change, and
`git diff previous head` is what changed since the last review (when resuming one)."""

GIT_TIMEOUT_S = 300.0
"""Wall-clock limit for local git calls."""
GIT_STALL_S = 120.0
"""A fetch is stopped after this long without progress: GitHub can be slow (hundreds of KB/s) but not stuck."""
GIT_FETCH_TIMEOUT_S = 3600.0
"""A fetch is stopped after this long even while it makes progress (a large repository's first fill)."""
MAX_GIT_OUTPUT = 8 * 1024 * 1024

# Config that must hold for every git call on attacker-controlled content.
_SAFE_CONFIG = (
    "core.hooksPath=/dev/null",
    "core.symlinks=false",
    "core.fsmonitor=false",
    "diff.external=",
    "advice.detachedHead=false",
    "core.quotePath=false",
    "safe.directory=*",
)


class GitError(RuntimeError):
    pass


@dataclass(frozen=True)
class Workspace:
    root: Path
    base: str
    head: str
    previous: str | None = None
    """The head the last review saw, when there was one and it could still be fetched."""


class RepoSource(Protocol):
    async def checkout(
        self, repo: Repo, *, head: str, base: str, dest: Path, previous: str | None = None
    ) -> Workspace: ...


def _env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/nonexistent",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_LAZY_FETCH": "1",  # a blobless cache never reaches out on its own, only through explicit fetches
        "LC_ALL": "C",
    }
    return {**env, **(extra or {})}


async def run_git(
    root: Path,
    *args: str,
    env: Mapping[str, str] | None = None,
    input: str | None = None,
    stall: float | None = None,
    timeout: float | None = None,
    whole: bool = False,
) -> str:
    """Run git on `root` and return its stdout: its first MAX_GIT_OUTPUT bytes, or with `whole` all of it (for a
    list that must be complete). It's stopped after `timeout` seconds (GIT_TIMEOUT_S by default) and, with
    `stall`, after that long without any output: a fetch run with `--progress` keeps reporting while it moves,
    however slowly."""
    command = ["git", *(part for setting in _SAFE_CONFIG for part in ("-c", setting)), *args]
    limit = GIT_TIMEOUT_S if timeout is None else timeout
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            cwd=root,
            env=_env(env),
            stdin=asyncio.subprocess.DEVNULL if input is None else asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    )
    exchange: asyncio.Task[tuple[bytes, bytes]] | None = None
    try:
        # Cancellation during spawn must not lose the handle to the group we just created.
        process = await asyncio.shield(spawn)
        progress = _Progress()
        exchange = asyncio.create_task(_exchange(process, input, progress, None if whole else MAX_GIT_OUTPUT))
        expired = await _watch(exchange, progress, limit=limit, stall=stall)
    except asyncio.CancelledError:
        await _stop(await spawn, exchange)
        raise
    if expired:
        await _stop(process, exchange)
        raise GitError(f"git {args[0]} {expired}")
    stdout, stderr = exchange.result()
    if process.returncode != 0:
        raise GitError(f"git {args[0]} failed: {_error_text(stderr)}")
    return stdout.decode(errors="replace")


class _Progress:
    def __init__(self) -> None:
        self.last = asyncio.get_running_loop().time()


async def _exchange(
    process: asyncio.subprocess.Process, input: str | None, progress: _Progress, cap: int | None
) -> tuple[bytes, bytes]:
    """Feed stdin, drain stdout (its first `cap` bytes, or all) and stderr (its tail, where git's error is),
    noting when output last arrived."""

    async def feed() -> None:
        assert process.stdin is not None
        with suppress(BrokenPipeError, ConnectionResetError):
            process.stdin.write((input or "").encode())
            await process.stdin.drain()
            process.stdin.close()

    async def drain(stream: asyncio.StreamReader | None, *, head: int | None = None, tail: int | None = None) -> bytes:
        kept = bytearray()
        while stream is not None and (chunk := await stream.read(65536)):
            progress.last = asyncio.get_running_loop().time()
            kept += chunk
            if tail is not None:
                del kept[:-tail]
            if head is not None:
                del kept[head:]
        return bytes(kept)

    feeding = asyncio.create_task(feed()) if input is not None else None
    stdout, stderr = await asyncio.gather(drain(process.stdout, head=cap), drain(process.stderr, tail=_STDERR_TAIL))
    if feeding is not None:
        await feeding
    await process.wait()
    return stdout, stderr


async def _watch(
    task: asyncio.Task[tuple[bytes, bytes]], progress: _Progress, *, limit: float, stall: float | None
) -> str:
    """Wait for `task`; "" when it finished, else why it was given up on."""
    loop = asyncio.get_running_loop()
    end = loop.time() + limit
    while True:
        now = loop.time()
        if now >= end:
            return f"timed out after {limit:g}s"
        if stall is not None and now - progress.last >= stall:
            return f"made no progress for {stall:g}s"
        left = end - now if stall is None else min(end, progress.last + stall) - now
        done, _ = await asyncio.wait({task}, timeout=left)
        if done:
            return ""


async def _stop(process: asyncio.subprocess.Process, exchange: asyncio.Task[tuple[bytes, bytes]] | None) -> None:
    # Git may have exited while a helper still holds the output pipes open.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    if exchange is None:
        await process.communicate()  # drain any buffered output and wait for Git
    else:
        with suppress(Exception):
            await exchange


_STDERR_TAIL = 64 * 1024


def _error_text(stderr: bytes) -> str:
    """Git's own error lines, without the progress meter that `--progress` interleaves with them."""
    lines = [line.strip() for line in re.split(r"[\r\n]+", stderr.decode(errors="replace")) if line.strip()]
    errors = [line for line in lines if line.startswith(("fatal:", "error:"))]
    return "\n".join(errors or lines[-5:])[:500]


def _auth(token: str | None) -> dict[str, str]:
    """The token as an extraheader through the environment: never written to any repository's config."""
    if not token:
        return {}
    header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
        "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {header}",
    }


async def fetch(
    dest: Path,
    *,
    url: str,
    head: str,
    base: str,
    token: str | None = None,
    previous: str | None = None,
    cache: GitCache | None = None,
) -> Workspace:
    """Init `dest`, fetch the commits, check out the head, and name them `base`/`head` (and `previous`).

    With a `cache`, the commits are fetched into it first (gitcache.py) and `dest` is fetched from it."""
    if cache is None:
        return await _fetch(dest, url=url, auth=_auth(token), head=head, base=base, previous=previous)
    optional = [previous] if previous else []
    async with cache.filled(url, _auth(token), required=[head, base], optional=optional) as local:
        return await _fetch(dest, url=local, auth={}, head=head, base=base, previous=previous)


async def _fetch(
    dest: Path, *, url: str, auth: Mapping[str, str], head: str, base: str, previous: str | None
) -> Workspace:
    dest.mkdir(parents=True, exist_ok=True)
    await run_git(dest, "init", "-q", ".")
    network = {"env": auth, "stall": GIT_STALL_S, "timeout": GIT_FETCH_TIMEOUT_S}
    commits = list(dict.fromkeys(c for c in (head, base) if c))  # unique, order kept
    await run_git(dest, *FETCH_ARGS, "--depth=1", url, *commits, **network)
    await run_git(dest, "checkout", "-q", "--detach", head)
    await run_git(dest, "branch", "-q", "-f", BASE, base)
    await run_git(dest, "branch", "-q", "-f", HEAD, head)
    if previous and previous not in commits:
        # Best effort: after a force-push the last reviewed head may be gone, so this fetch can fail. Losing it
        # costs only the re-anchoring: carried findings keep the old head's line numbers (job._carry).
        try:
            await run_git(dest, *FETCH_ARGS, "--depth=1", url, previous, **network)
        except GitError:
            previous = None
    if previous:
        await run_git(dest, "branch", "-q", "-f", PREVIOUS, previous)
    return Workspace(root=dest, base=base, head=head, previous=previous)


FETCH_ARGS = ("fetch", "--progress", "--no-tags")
"""Every fetch's: `--progress`, not `-q`, since progress is what tells a slow fetch from a stuck one (run_git's
`stall`)."""


DIFF_ARGS = ("--no-color", "--no-ext-diff", "--no-textconv", "-M")


async def read_changes(workspace: Workspace) -> tuple[list[ChangedPath], dict[str, str]]:
    """What the PR changes, and each reviewable file's hunks (for anchoring review comments)."""
    root = workspace.root
    name_status = await run_git(root, "diff", "--name-status", "-z", *DIFF_ARGS, BASE, HEAD)
    numstat = await run_git(root, "diff", "--numstat", "-z", *DIFF_ARGS, BASE, HEAD)
    patches = split_git_diff(await run_git(root, "diff", "-U3", *DIFF_ARGS, BASE, HEAD))
    return parse_changes(name_status, numstat), patches


async def read_changes_since_previous(workspace: Workspace) -> list[ChangedPath]:
    """What changed between the last reviewed head and this one (empty if not resuming)."""
    if workspace.previous is None:
        return []
    root = workspace.root
    name_status = await run_git(root, "diff", "--name-status", "-z", *DIFF_ARGS, PREVIOUS, HEAD)
    numstat = await run_git(root, "diff", "--numstat", "-z", *DIFF_ARGS, PREVIOUS, HEAD)
    return parse_changes(name_status, numstat)


async def diff_since_previous(workspace: Workspace, paths: Iterable[str]) -> str | None:
    """`git diff -U0 -M` from the last reviewed head to this one, over `paths` and wherever they were renamed to
    (for `diff.reanchor`); None without a previous head."""
    if workspace.previous is None:
        return None
    wanted = set(paths)
    if not wanted:
        return ""
    renamed = await read_changes_since_previous(workspace)
    specs = sorted(wanted | {c.path for c in renamed if c.old_path in wanted})
    # Literal pathspecs: a path is data (it came from a model's finding), never a glob or an option.
    return await run_git(
        workspace.root, "diff", "-U0", *DIFF_ARGS, PREVIOUS, HEAD, "--", *(f":(literal){p}" for p in specs)
    )


async def read_lines_since_previous(workspace: Workspace) -> dict[str, frozenset[int]]:
    """The new-file lines each file added or changed between the last reviewed head and this one: the lines
    diff_since_last_review marks with "+" (empty if not resuming)."""
    if workspace.previous is None:
        return {}
    patches = split_git_diff(await run_git(workspace.root, "diff", "-U0", *DIFF_ARGS, PREVIOUS, HEAD))
    return {path: added_lines(patch) for path, patch in patches.items()}


class GitHubSource:
    """Fetches from github.com with a single-repo, read-only installation token, through the cache if given."""

    def __init__(self, tokens: _TokenSource, cache: GitCache | None = None) -> None:
        self._tokens = tokens
        self._cache = cache

    async def checkout(self, repo: Repo, *, head: str, base: str, dest: Path, previous: str | None = None) -> Workspace:
        token = await self._tokens.read_token(repo)
        return await fetch(
            dest, url=repo.clone_url, head=head, base=base, token=token, previous=previous, cache=self._cache
        )


class PublicSource:
    """Fetches from github.com anonymously (public repos) or with a caller's token (on-demand reviews)."""

    def __init__(self, token: str | None = None, cache: GitCache | None = None) -> None:
        self._token = token
        self._cache = cache

    async def checkout(self, repo: Repo, *, head: str, base: str, dest: Path, previous: str | None = None) -> Workspace:
        return await fetch(
            dest, url=repo.clone_url, head=head, base=base, token=self._token, previous=previous, cache=self._cache
        )


class _TokenSource(Protocol):
    async def read_token(self, repo: Repo) -> str: ...
