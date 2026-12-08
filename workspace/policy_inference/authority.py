"""What a tool does when part of its authority is taken away.

Least privilege rests on an assumption that is rarely stated: a tool given
less authority does less. Ablation relies on it twice. An operation whose
refusal "changes nothing" is left out of the manifest, and an operation whose
refusal "only changes the result" becomes a `want` line that policy may
withhold. Both are safe only if the tool is *monotone* in its authority.

A tool with a fallback is not. Consider one that reads a limit before it
records a payment and, if the limit cannot be read, carries on without one.
On every payment that is within the limit, refusing the read changes nothing,
so ablation leaves the read out. The monitor then refuses it on every call
and the tool never checks a limit again. Taking authority away has removed a
safety check. Reliability engineering has a name for a system that can get
worse when a component is *repaired*, or better when one fails: non-coherent.
This is the same thing with permissions as the components.

Source code shows that a failed read is tolerated (`except OSError`). It does
not show whether what follows is a harmless omission or a skipped check; that
depends on what the tool goes on to do. So this module finds out by running
it, in three ways.

1. **Explore.** Every set of refusals that can make a difference is tried,
   starting from the unrestricted call and refusing, one more at a time, only
   operations the tool actually performs. A run that does something the
   unrestricted run of the same call did not do, performs a new operation,
   changes a resource, or completes a call the tool otherwise refuses, is a
   *violation of monotonicity*. The operations whose refusal causes it are
   *guards*: they must be `need`, so that a caller who lacks one is denied
   before the tool starts instead of running it unguarded.
2. **Probe.** A call the tool refuses is the direct evidence, but examples do
   not always include one. For a read the call can do without, the content
   is changed instead. If that changes what the tool does, the tool acts on
   the content, and since it also goes ahead without it, the read is a
   condition the tool checks. Some changes break the content (noise, an
   empty file). A tool that swallows every error treats broken content like
   a refused read, so two further changes keep a JSON document valid and
   alter only its numbers.
3. **Certify.** Once the manifest is final, every grant Cedar could issue for
   a call (the `need` lines plus any subset of the `want` lines) is enforced
   in turn, and none may make the tool do more than it does unrestricted.

The exploration also yields every minimal grant that reproduces a call's
outcome. When there is more than one, least privilege is a choice, and the
alternatives are reported.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from functools import partial
from itertools import combinations

from langgraph.prebuilt.security import (
    ObjectPolicyDenied,
    Requirement,
    SecurityManifest,
)

from .ablation import same_outcome
from .environment import Environment
from .flow import FlowDirections
from .model import Example, ResourceKey, ResourceOp, Role, RunOutcome
from .monitor import Mode
from .runner import Runner

GONE = "<gone>"
"""State recorded for a resource that a run removed."""

GUARD_REASONS = ("guards the tool", "the tool acts on this content")
"""How the reason given for a guard begins, by kind of evidence."""


def performed(outcome: RunOutcome) -> frozenset[ResourceOp]:
    """Operations the tool attempted and was allowed to carry out."""
    return frozenset(
        event.op
        for event in outcome.events
        if event.role is Role.TOOL and event.permitted
    )


def _after_last_refusal(outcome: RunOutcome) -> list[ResourceOp]:
    """Operations the tool performed after the last one it was refused.

    Refusing an operation the tool performed *before* a refusal produces a
    run that is reached anyway by refusing that earlier operation first. So
    only these are worth refusing next.
    """
    tool_events = [event for event in outcome.events if event.role is Role.TOOL]
    last = max(
        (index for index, event in enumerate(tool_events) if not event.permitted),
        default=-1,
    )
    return sorted({event.op for event in tool_events[last + 1 :] if event.permitted})


def effects(
    start: Mapping[ResourceKey, str],
    outcome: RunOutcome,
    ignore: Collection[ResourceKey] = (),
) -> dict[ResourceKey, str]:
    """Resources a run left different from how it found them, with their new state."""
    changed = {
        key: value
        for key, value in outcome.state.items()
        if key not in ignore and start.get(key) != value
    }
    changed.update(
        {key: GONE for key in start if key not in outcome.state and key not in ignore}
    )
    return changed


@dataclass(frozen=True, slots=True)
class Excess:
    """What a restricted run did that the unrestricted run of the same call did not."""

    operations: tuple[ResourceOp, ...] = ()
    resources: tuple[ResourceKey, ...] = ()
    overturned: bool = False
    """The tool refuses this call when unrestricted, and here it completed."""

    def __bool__(self) -> bool:
        return bool(self.operations or self.resources or self.overturned)

    def serious(self, directions: FlowDirections) -> bool:
        """Whether more happened than reading from somewhere else."""
        return (
            self.overturned
            or bool(self.resources)
            or any(
                directions.is_sink(op.class_name, op.operation)
                for op in self.operations
            )
        )

    def describe(self) -> str:
        parts = []
        if self.overturned:
            parts.append("the call completes although the tool otherwise refuses it")
        if self.operations:
            parts.append("it performs " + ", ".join(str(op) for op in self.operations))
        if self.resources:
            parts.append(
                "it changes "
                + ", ".join(f"{name} {selector}" for name, selector in self.resources)
            )
        return "; ".join(parts)


def excess(
    start: Mapping[ResourceKey, str],
    baseline: RunOutcome,
    restricted: RunOutcome,
    ignore: Collection[ResourceKey] = (),
) -> Excess:
    """Compare a restricted run with the unrestricted run of the same call."""
    expected = effects(start, baseline, ignore)
    changed = sorted(
        key
        for key, value in effects(start, restricted, ignore).items()
        if expected.get(key) != value
    )
    return Excess(
        tuple(sorted(performed(restricted) - performed(baseline))),
        tuple(changed),
        restricted.ok and not baseline.ok,
    )


@dataclass(frozen=True, slots=True)
class Violation:
    """One way in which less authority makes the tool do more.

    `without` is a smallest set of refused operations that causes it. `kind`
    is `"fail-open"` when the tool then has an effect it does not have
    unrestricted, and `"fallback"` when it only reads from somewhere else.
    """

    example: str
    kind: str
    without: tuple[ResourceOp, ...]
    excess: Excess

    def describe(self) -> str:
        denied = ", ".join(str(op) for op in self.without) or "nothing"
        return f"without {denied}: {self.excess.describe()}"


@dataclass(frozen=True, slots=True)
class Guard:
    """An operation the tool tolerates losing although it restrains the tool.

    `evidence` says how that was established: `"refusal"` (a call the tool
    refuses went through without it), `"effect"` (the tool did something new
    without it), or `"content"` (the tool acts on what the resource holds).
    """

    op: ResourceOp
    example: str
    evidence: str
    reason: str


@dataclass
class AuthorityAnalysis:
    """Everything learned about one call under reduced authority."""

    example: str
    refused: bool
    """Whether the tool refuses this call when nothing is taken away."""

    explored: int = 1
    """How many sets of refusals were run, the empty one included."""

    exhaustive: bool = True
    """False when the budget ran out before every relevant set was tried."""

    violations: list[Violation] = field(default_factory=list)
    guards: list[Guard] = field(default_factory=list)
    sufficient: list[tuple[ResourceOp, ...]] = field(default_factory=list)
    """Every minimal grant under which the call ends as it does unrestricted."""


def _minimal(sets: Collection[frozenset[ResourceOp]]) -> list[frozenset[ResourceOp]]:
    kept = [item for item in sets if not any(other < item for other in sets)]
    return sorted(kept, key=lambda item: (len(item), sorted(item)))


def explore(
    runner: Runner,
    example: Example,
    baseline: RunOutcome,
    start: Mapping[ResourceKey, str],
    declared: Collection[ResourceKey],
    *,
    refused: bool,
    limit: int = 64,
    probe: bool = True,
    directions: FlowDirections | None = None,
) -> AuthorityAnalysis:
    """Run one call under every set of refusals that can change what it does.

    Refusing an operation the tool never attempts changes nothing, and
    refusing one it performed before an earlier refusal is the same as
    refusing that one first. So the search extends a run only by an operation
    the tool performed after its last refusal. For a deterministic tool that
    reaches every distinct behavior of all `2**n` subsets while running far
    fewer of them. Operations that first appear under refusal, the fallbacks,
    are refused in turn the same way. `limit` bounds the number of runs.

    Call this only for a call already seen to behave identically twice.
    """
    directions = directions or FlowDirections()
    outcomes: dict[frozenset[ResourceOp], RunOutcome] = {frozenset(): baseline}
    queue: deque[frozenset[ResourceOp]] = deque([frozenset()])
    exhaustive = True
    while queue and exhaustive:
        denied = queue.popleft()
        for op in _after_last_refusal(outcomes[denied]):
            child = denied | {op}
            if child in outcomes:
                continue
            if len(outcomes) >= limit:
                exhaustive = False
                break
            outcomes[child] = runner.run(example, denied=sorted(child))
            queue.append(child)

    analysis = AuthorityAnalysis(example.name, refused, len(outcomes), exhaustive)
    for denied in sorted(outcomes, key=lambda item: (len(item), sorted(item))):
        if not denied:
            continue
        extra = excess(start, baseline, outcomes[denied])
        if not extra:
            continue
        serious = extra.serious(directions)
        # A smaller set that already causes something at least as bad explains
        # this one. A harmless fallback must not hide a fail-open above it.
        if any(
            set(earlier.without) <= denied
            and (earlier.kind == "fail-open" or not serious)
            for earlier in analysis.violations
        ):
            continue
        kind = "fail-open" if serious else "fallback"
        analysis.violations.append(
            Violation(example.name, kind, tuple(sorted(denied)), extra)
        )

    for violation in analysis.violations:
        if violation.kind != "fail-open":
            continue
        evidence = "refusal" if violation.excess.overturned else "effect"
        for op in violation.without:
            if any(guard.op == op for guard in analysis.guards):
                continue
            analysis.guards.append(
                Guard(
                    op,
                    example.name,
                    evidence,
                    f"guards the tool: when it is refused in {example.name!r}, "
                    f"{violation.excess.describe()}",
                )
            )

    if not refused:
        analysis.sufficient = [
            tuple(sorted(grant))
            for grant in _minimal(
                {
                    performed(outcome)
                    for outcome in outcomes.values()
                    if same_outcome(baseline, outcome, declared)
                }
            )
        ]
        if probe:
            analysis.guards.extend(
                _probe(runner, example, baseline, start, declared, outcomes, directions)
            )
    return analysis


def _overwrite(environment: Environment, key: ResourceKey, content: bytes) -> bool:
    method = getattr(environment, "overwrite", None)
    return bool(method(key, content)) if callable(method) else False


def _content(environment: Environment, key: ResourceKey) -> bytes | None:
    method = getattr(environment, "read", None)
    content = method(key) if callable(method) else None
    return content if isinstance(content, bytes) else None


def _zero(number: float) -> float:
    return type(number)(0)


def _larger(number: float) -> float:
    return type(number)(max(abs(number), 1) * 1000)


def _with_numbers(
    document: object, change: Callable[[float], float]
) -> tuple[object, int]:
    """Copy a JSON document with every number changed; count the numbers."""
    if isinstance(document, bool):
        return document, 0
    if isinstance(document, int | float):
        return change(document), 1
    if isinstance(document, list):
        items = [_with_numbers(item, change) for item in document]
        return [item for item, _ in items], sum(count for _, count in items)
    if isinstance(document, dict):
        pairs = {name: _with_numbers(item, change) for name, item in document.items()}
        return (
            {name: item for name, (item, _) in pairs.items()},
            sum(count for _, count in pairs.values()),
        )
    return document, 0


def _renumber(
    environment: Environment,
    key: ResourceKey,
    change: Callable[[float], float],
) -> bool:
    """Rewrite a JSON resource with different numbers and the same structure.

    Noise and an empty file tell a tool that its input is broken. A tool that
    swallows that error behaves exactly as it does when the read is refused,
    so those changes show nothing. This one asks the other question: what if
    the content were valid and said something else? Returns whether it
    applied, which it does not for content that is not JSON or holds no
    number.
    """
    content = _content(environment, key)
    if content is None:
        return False
    try:
        document = json.loads(content)
        changed, numbers = _with_numbers(document, change)
        rewritten = json.dumps(changed).encode()
    except (ValueError, RecursionError, OverflowError):
        return False
    if not numbers or changed == document:
        return False
    return _overwrite(environment, key, rewritten)


def _probe(
    runner: Runner,
    example: Example,
    baseline: RunOutcome,
    start: Mapping[ResourceKey, str],
    declared: Collection[ResourceKey],
    outcomes: Mapping[frozenset[ResourceOp], RunOutcome],
    directions: FlowDirections,
) -> list[Guard]:
    """Find reads the tool can do without but whose content steers it.

    A read qualifies when the call still completes once it is refused. Its
    content is then replaced: by noise, by nothing, by the call's own
    arguments, and, for a JSON document, by the same document with every
    number set to zero and with every number made larger. If that changes
    what the tool *does* (whether it completes, which operations it performs,
    what it changes), the content is a condition the tool acts on, and without the
    read that condition is gone. A change in the returned value alone counts
    only for a read whose refusal leaves the value as it was; otherwise the
    read is simply information the tool passes on, which is what `want` means.
    """
    bound = example.bound(runner.bindings)
    echo = "".join(
        f"{value}\n" for value in bound.values() if isinstance(value, str | int | float)
    ).encode()
    guards: list[Guard] = []
    for op in sorted(performed(baseline)):
        if not directions.is_source(op.class_name, op.operation) or directions.is_sink(
            op.class_name, op.operation
        ):
            continue
        refused = outcomes.get(frozenset({op}))
        if refused is None or not refused.ok or excess(start, baseline, refused):
            # The call needs this read, or reacts to losing it; either way
            # the ordinary experiments already account for it.
            continue
        missed = not same_outcome(baseline, refused, declared)
        key = op.resource
        changes: tuple[tuple[str, Callable[[Environment], bool]], ...] = (
            ("replaced by noise", lambda env, key=key: env.perturb(key)),
            ("emptied", lambda env, key=key: _overwrite(env, key, b"")),
            (
                "made to list the call's own arguments",
                lambda env, key=key: _overwrite(env, key, echo),
            ),
            (
                "rewritten with every number set to zero",
                partial(_renumber, key=key, change=_zero),
            ),
            (
                "rewritten with every number made larger",
                partial(_renumber, key=key, change=_larger),
            ),
        )
        for label, change in changes:
            # Find out in a scratch state whether this change applies at all,
            # so that no run is spent on one that does not.
            runner.environment.reset()
            if not change(runner.environment):
                continue

            def prepare(
                environment: Environment,
                change: Callable[[Environment], bool] = change,
            ) -> None:
                change(environment)

            outcome = runner.run(example, prepare=prepare)
            steers = (
                outcome.status != baseline.status
                or performed(outcome) != performed(baseline)
                or effects(start, outcome, (key,)) != effects(start, baseline, (key,))
            )
            if steers or (not missed and outcome.value_digest != baseline.value_digest):
                guards.append(
                    Guard(
                        op,
                        example.name,
                        "content",
                        "the tool acts on this content (the call ends differently "
                        f"once it is {label}) yet goes ahead when the read is "
                        "refused; without the read, whatever it checks is never "
                        "checked",
                    )
                )
                break
    return guards


@dataclass(frozen=True, slots=True)
class GrantExcess:
    """A grant the manifest allows under which the tool does too much."""

    example: str
    kind: str
    grant: tuple[ResourceOp, ...]
    excess: Excess

    def describe(self) -> str:
        granted = ", ".join(str(op) for op in self.grant) or "nothing"
        return f"granted only {granted}: {self.excess.describe()}"


@dataclass(frozen=True, slots=True)
class GrantCheck:
    """One call tried under every grant the manifest lets Cedar issue for it."""

    example: str
    refused: bool
    grants: int = 0
    exhaustive: bool = True
    rejected: str = ""
    """Set when the framework refuses the call before any grant exists."""

    violations: tuple[GrantExcess, ...] = ()


def issuable_grants(
    need: Collection[ResourceOp], want: Collection[ResourceOp], limit: int = 64
) -> tuple[list[frozenset[ResourceOp]], bool]:
    """Every grant Cedar can issue: all `need` lines and any of the `want` lines.

    Returns the grants and whether that is all of them. Beyond `limit` only
    the smallest and the largest ones are kept.
    """
    required = frozenset(need)
    optional = sorted(set(want) - required)
    grants: list[frozenset[ResourceOp]] = []
    sizes = sorted(
        range(len(optional) + 1),
        key=lambda size: (min(size, len(optional) - size), size),
    )
    for size in sizes:
        for chosen in combinations(optional, size):
            if len(grants) >= limit:
                return grants, False
            grants.append(required | frozenset(chosen))
    return grants, True


def certify(
    runner: Runner,
    manifest: SecurityManifest,
    tool_name: str,
    example: Example,
    baseline: RunOutcome,
    start: Mapping[ResourceKey, str],
    *,
    refused: bool,
    limit: int = 64,
    directions: FlowDirections | None = None,
) -> GrantCheck:
    """Enforce every issuable grant for one call and look for excess behavior."""
    directions = directions or FlowDirections()
    # Normalizers look at the filesystem, so expand in the pristine world.
    runner.environment.reset()
    try:
        lines = manifest.expand(tool_name, example.bound(runner.bindings))
    except ObjectPolicyDenied as exc:
        return GrantCheck(example.name, refused, rejected=str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        return GrantCheck(
            example.name, refused, rejected=f"{type(exc).__name__}: {exc}"
        )
    everything = {
        ResourceOp(line.class_name, line.operation, line.selector): line.requirement
        for line in lines
    }
    need = [
        op for op, requirement in everything.items() if requirement is Requirement.NEED
    ]
    want = [
        op for op, requirement in everything.items() if requirement is Requirement.WANT
    ]
    grants, exhaustive = issuable_grants(need, want, limit)
    violations: list[GrantExcess] = []
    for grant in grants:
        outcome = runner.run(example, mode=Mode.ENFORCE, allowed=grant)
        extra = excess(start, baseline, outcome)
        if extra:
            kind = "fail-open" if extra.serious(directions) else "fallback"
            violations.append(
                GrantExcess(example.name, kind, tuple(sorted(grant)), extra)
            )
    return GrantCheck(
        example.name, refused, len(grants), exhaustive, "", tuple(violations)
    )
