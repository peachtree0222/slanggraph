"""Interventional evidence: deny one capability and see what the call does.

Observing that a tool touched a resource shows that the access *happened*,
not that the tool *needs* it. Logging, caching, and telemetry are accessed on
every run and needed by none. Ablation separates the two by experiment. For
each operation a call performed, the same call is replayed from an identical
starting state with exactly that operation refused, and the outcome is
compared with the unmodified run.

- The call fails, or an effect the caller asked for no longer happens:
  the operation is **necessary** and becomes a `need` line.
- The call completes but returns something different: the operation is
  **optional** and becomes a `want` line, which is precisely the framework's
  meaning of `want` (denial omits the capability without denying the call).
- Nothing observable changes: the operation is **incidental**. It is left out
  of the manifest and reported as an undeclared side effect.

Single denials can miss interactions, such as two resources that can stand in
for each other. Two joint checks therefore run under the real enforcement
mode: the inferred grant alone must reproduce the original outcome, and the
`need` lines alone must still let the call complete.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field

from .model import (
    AblationRecord,
    Example,
    Necessity,
    ResourceKey,
    ResourceOp,
    RunOutcome,
)
from .monitor import Mode
from .runner import Runner


@dataclass
class ExampleAnalysis:
    """Everything learned from intervening on one example call."""

    example: Example
    baseline: RunOutcome
    stable: bool
    records: list[AblationRecord] = field(default_factory=list)
    minimal_reproduces: bool = True
    need_only_completes: bool = True
    notes: list[str] = field(default_factory=list)

    def ops_with(self, *kinds: Necessity) -> frozenset[ResourceOp]:
        return frozenset(
            record.op for record in self.records if record.necessity in kinds
        )

    @property
    def kept(self) -> frozenset[ResourceOp]:
        """Operations the inferred grant for this call must contain."""
        return self.ops_with(Necessity.NECESSARY, Necessity.OPTIONAL)

    @property
    def necessary(self) -> frozenset[ResourceOp]:
        return self.ops_with(Necessity.NECESSARY)


def _effects_differ(
    base: RunOutcome, other: RunOutcome, keys: Collection[ResourceKey]
) -> list[ResourceKey]:
    return [key for key in sorted(keys) if base.state.get(key) != other.state.get(key)]


def _same(
    base: RunOutcome, other: RunOutcome, keys: Collection[ResourceKey], stable: bool
) -> bool:
    if not other.ok or _effects_differ(base, other, keys):
        return False
    return not stable or other.value_digest == base.value_digest


def same_outcome(
    base: RunOutcome, other: RunOutcome, keys: Collection[ResourceKey]
) -> bool:
    """Whether a run of a deterministic call ends as the reference run does.

    It completes, returns the same value, and leaves the resources the caller
    named in the same state.
    """
    return _same(base, other, keys, True)


def classify(
    base: RunOutcome,
    ablated: RunOutcome,
    op: ResourceOp,
    keys: Collection[ResourceKey],
    stable: bool,
) -> tuple[Necessity, str]:
    """Decide what refusing `op` did to the call."""
    if op not in ablated.violations:
        return Necessity.INCONCLUSIVE, "the operation was not attempted when denied"
    if not ablated.ok:
        return Necessity.NECESSARY, f"call failed without it ({ablated.error})"
    lost = _effects_differ(base, ablated, keys)
    if lost:
        return (
            Necessity.NECESSARY,
            f"requested effect lost on {lost[0][0]} {lost[0][1]}",
        )
    if not stable:
        return Necessity.INCONCLUSIVE, "the result is not deterministic"
    if ablated.value_digest != base.value_digest:
        return Necessity.OPTIONAL, "call completed but the result changed"
    return Necessity.INCIDENTAL, "no observable difference"


def _minimize(
    restored: list[ResourceOp],
    works: Callable[[Sequence[ResourceOp]], bool],
) -> list[ResourceOp]:
    """Drop restored operations that turn out not to be needed (1-minimal)."""
    current = list(restored)
    for op in list(restored):
        trial = [item for item in current if item != op]
        if works(trial):
            current = trial
    return current


def analyze_example(
    runner: Runner,
    example: Example,
    baseline: RunOutcome,
    repeat: RunOutcome,
    declared: Collection[ResourceKey],
) -> ExampleAnalysis:
    """Ablate every operation of one successful call, then check jointly.

    `declared` names the resources whose identity comes from the caller's
    arguments. A change to one of those is an effect the caller asked for.
    """
    stable = (
        baseline.value_digest == repeat.value_digest
        and baseline.ops == repeat.ops
        and not _effects_differ(baseline, repeat, declared)
    )
    analysis = ExampleAnalysis(example, baseline, stable)
    if not stable:
        analysis.notes.append(
            "two identical runs differed; value comparisons are skipped"
        )
    volatile = baseline.ops ^ repeat.ops
    for op in sorted(baseline.ops | repeat.ops):
        if op in volatile:
            analysis.records.append(
                AblationRecord(
                    example.name,
                    op,
                    Necessity.INCONCLUSIVE,
                    "not performed on every run of the same call",
                )
            )
            continue
        ablated = runner.run(example, denied=[op])
        necessity, reason = classify(baseline, ablated, op, declared, stable)
        revealed = tuple(sorted(ablated.ops - baseline.ops))
        analysis.records.append(
            AblationRecord(example.name, op, necessity, reason, revealed)
        )
    _joint_checks(runner, analysis, declared)
    return analysis


def _promote(
    analysis: ExampleAnalysis,
    ops: Sequence[ResourceOp],
    necessity: Necessity,
    reason: str,
) -> None:
    for index, record in enumerate(analysis.records):
        if record.op in ops:
            analysis.records[index] = AblationRecord(
                record.example, record.op, necessity, reason, record.revealed, True
            )


def _joint_checks(
    runner: Runner, analysis: ExampleAnalysis, declared: Collection[ResourceKey]
) -> None:
    example, base, stable = analysis.example, analysis.baseline, analysis.stable

    def reproduces(extra: Sequence[ResourceOp]) -> bool:
        outcome = runner.run(
            example, mode=Mode.ENFORCE, allowed=analysis.kept | frozenset(extra)
        )
        return _same(base, outcome, declared, stable)

    if not reproduces(()):
        incidental = sorted(analysis.ops_with(Necessity.INCIDENTAL))
        restored: list[ResourceOp] = []
        recovered = False
        for op in incidental:
            restored.append(op)
            if reproduces(restored):
                recovered = True
                break
        if recovered:
            restored = _minimize(restored, reproduces)
            _promote(
                analysis,
                restored,
                Necessity.NECESSARY,
                "needed when the other unneeded operations are denied together "
                "(an alternative path exists)",
            )
        else:
            analysis.minimal_reproduces = False
            analysis.notes.append(
                "the inferred grant does not reproduce the original outcome"
            )

    if analysis.kept != analysis.necessary:

        def completes(extra: Sequence[ResourceOp]) -> bool:
            outcome = runner.run(
                example,
                mode=Mode.ENFORCE,
                allowed=analysis.necessary | frozenset(extra),
            )
            return outcome.ok

        if not completes(()):
            optional = sorted(analysis.ops_with(Necessity.OPTIONAL))
            restored = []
            recovered = False
            for op in optional:
                restored.append(op)
                if completes(restored):
                    recovered = True
                    break
            if recovered:
                restored = _minimize(restored, completes)
                _promote(
                    analysis,
                    restored,
                    Necessity.NECESSARY,
                    "call fails when every optional capability is denied together",
                )
            else:
                analysis.need_only_completes = False
                analysis.notes.append(
                    "the call does not complete on `need` lines alone"
                )
