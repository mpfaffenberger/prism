"""A cancelled checkout must not leave a transport helper running after the review."""

import asyncio
import os
from pathlib import Path

import pytest

from autoreviewer.review import workspace


@pytest.mark.anyio
@pytest.mark.parametrize("timeout", [False, True], ids=["cancel", "timeout"])
async def test_git_and_its_helper_are_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeout: bool) -> None:
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nsleep 30 &\necho "$$ $!" > ready\nwait\n')
    git.chmod(0o700)
    monkeypatch.setattr(workspace, "GIT_TIMEOUT_S", 1 if timeout else 30)
    run = asyncio.create_task(workspace.run_git(tmp_path, "fetch", env={"PATH": f"{tmp_path}:{os.defpath}"}))
    async with asyncio.timeout(4):
        while not (ready := tmp_path / "ready").exists():
            await asyncio.sleep(0.01)
        if not timeout:
            run.cancel()
        with pytest.raises(workspace.GitError if timeout else asyncio.CancelledError):
            await run
        for pid in ready.read_text().split():
            while Path(f"/proc/{pid}").exists():
                await asyncio.sleep(0.01)
