"""A PR's advisory budget: advisory findings should taper off over pushes, not come back in full with each one (#79).

Each review caps how many findings of an advisory category it posts, but a cap per round lets every push add that
many again. On top of it, over a PR's whole life:

- each advisory category posts at most `budget` findings, counted from the bot's own finding comments on the PR
  (their marker records the kind). `budget` is PRISM_ADVISORY_BUDGET (web/config.py, 10 by default). A finding off
  the diff's hunks is listed in the review body, with no comment to count later: those are capped per review only;
- after the first round (the bot has reviewed another commit of the PR), an advisory finding is posted only if it is
  P0/P1, a linter's (`lint`), or on a line changed since the last review. If that can't be told (no continued
  review), only the first two pass. On a continued review, the advisory lenses already drop findings off those lines
  before verifying them (pipeline.in_delta, #78); this gate also covers the rounds that can't continue, and the
  lifetime budget.

Blocking kinds (correctness, security, types) are never held back. Decided by code, never by a model.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from autoreviewer.github import PostedComment, PullRequests, Repo
from autoreviewer.review.pipeline import Outcome, touches
from autoreviewer.review.posting import covered, finding_comments, fingerprint
from autoreviewer.review.schemas import ADVISORY_KINDS, Finding

logger = logging.getLogger("autoreviewer.budget")

URGENT = 1
"""After the first round, an advisory finding this urgent (P0, P1) passes wherever it is."""
TOOL_PROVEN = frozenset({"lint"})
"""Advisory kinds a tool proves (ruff), which pass wherever they are too: an unused import is often on a line no
push touched (deleting its last use leaves it), and a linter's finding doesn't churn between rounds."""

_Key = tuple[str, str, int, int]


def advisory_counts(comments: Iterable[PostedComment]) -> Counter[str]:
    """How many finding comments the bot has posted on the PR in each advisory category, wherever GitHub shows them
    now (outdated, resolved and withdrawn ones too: they were posted). Replies aren't findings."""
    return Counter(match[3] for _, match in finding_comments(comments) if match[3] in ADVISORY_KINDS)


@dataclass
class AdvisoryGate:
    """Decides which advisory findings a review may post. Stateful and idempotent: each admitted finding takes one
    from its category's budget, once; asking again about the same finding gives the same answer."""

    budget: int | None
    """Per advisory category, over the PR's life; None for no lifetime cap."""
    used: Counter[str] = field(default_factory=Counter[str])
    """Advisory finding comments already on the PR, by kind; this review's admissions are added as they happen."""
    later_round: bool = False
    """The bot has already reviewed another commit of this PR."""
    fresh: Mapping[str, frozenset[int]] | None = None
    """New-file lines the latest push changed, by path; None when that can't be told."""
    head_sha: str = ""
    posted: Mapping[str, int] = field(default_factory=dict[str, int])
    """Fingerprints on `head_sha` already posted (Publisher.posted, the same live mapping): their comments exist."""
    _decided: dict[_Key, bool] = field(default_factory=dict[_Key, bool])

    def admit(self, finding: Finding) -> bool:
        """Whether `finding` may be posted; if it may, and it is advisory, it takes one from its budget."""
        if finding.kind not in ADVISORY_KINDS:
            return True
        key = (finding.kind, finding.path, finding.line, finding.priority)
        if key not in self._decided:
            if reason := self._refusal(finding):
                logger.info("held back %s %s:%d: %s", finding.kind, finding.path, finding.line, reason)
                self._decided[key] = False
            else:
                self.used[finding.kind] += 1
                self._decided[key] = True
        return self._decided[key]

    def _refusal(self, finding: Finding) -> str | None:
        anywhere = finding.priority <= URGENT or finding.kind in TOOL_PROVEN
        if self.later_round and not anywhere and not self._on_fresh_line(finding):
            return "after the first round, only P0/P1 or lines the latest push changed"
        if self.budget is not None and self.used[finding.kind] >= self.budget:
            return f"the PR's {finding.kind} budget of {self.budget} is used up"
        return None

    def _on_fresh_line(self, finding: Finding) -> bool:
        # A suggestion spans start_line..line: any changed line in it counts.
        return self.fresh is not None and touches(
            self.fresh, finding.path, finding.start_line or finding.line, finding.line
        )

    def hold_back(self, outcome: Outcome) -> None:
        """Before the review is remembered and its verdict posted: move the advisory findings this gate refuses from
        `outcome`'s inline and general lists to `held_back`. One already on the PR (`posted`) stays: its comment
        exists. The publisher spent its share of the budget in the order findings were confirmed; the rest
        (the publisher never asked about them) are admitted here, most urgent first, inline and general alike."""
        order = sorted(outcome.posted, key=lambda f: (f.priority, -f.confidence))
        keep = {id(f) for f in order if covered(self.posted, fingerprint(self.head_sha, f), f) or self.admit(f)}
        for findings in (outcome.inline, outcome.general):
            outcome.held_back += [f for f in findings if id(f) not in keep]
            findings[:] = [f for f in findings if id(f) in keep]


async def load_gate(
    github: PullRequests, repo: Repo, number: int, *, head_sha: str, author: str, budget: int | None
) -> AdvisoryGate:
    """The gate for a review of `head_sha`, from the bot's comments and reviews on the PR. If GitHub can't be read,
    it's treated as a later round with nothing counted, within the budget: advice passes only if it is P0/P1, a
    linter's, or on a line a continued review says changed since the last one (`fresh`, set later from git)."""
    try:
        comments = await github.posted_comments(repo, number, author=author)
        reviews = await github.posted_reviews(repo, number, author=author)
    except Exception:
        logger.warning("could not read %s/%s#%d's comments; advisory findings limited to P0/P1", repo.owner,
                       repo.name, number, exc_info=True)  # fmt: skip
        return AdvisoryGate(budget, later_round=True, head_sha=head_sha)
    gate = AdvisoryGate(
        budget,
        advisory_counts(comments),
        later_round=any(review.commit_sha != head_sha for review in reviews),
        head_sha=head_sha,
    )
    logger.info(
        "%s/%s#%d at %s: advisory budget %s, used %s, %s round",
        repo.owner,
        repo.name,
        number,
        head_sha[:7],
        "off" if budget is None else budget,
        dict(gate.used) or "none",
        "a later" if gate.later_round else "the first",
    )
    return gate
