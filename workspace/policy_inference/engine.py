"""The inference pipeline.

    tool implementation + descriptor + examples
                     |
     static candidates        what the source could do
     baseline runs            what each example call did
     canary runs              which argument names which resource
     ablation runs            what each call needs, wants, or merely does
                     |
     candidate manifest, every line carrying its evidence
                     |
     validation: framework parse, exactness per call, normalizer choice,
                 adversarial fidelity, joint sufficiency, reference audit
                     |
     manifest + class declarations + owner ceiling + evidence report

The pipeline is deterministic and uses no language model. Every conclusion
can be reproduced by replaying the runs it cites.
"""

from __future__ import annotations

import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgraph.prebuilt.security import ProfileSyntaxError

from . import fidelity
from .ablation import ExampleAnalysis, analyze_example
from .attribution import Attribution, AttributionMap, attribute
from .authority import (
    GUARD_REASONS,
    AuthorityAnalysis,
    GrantCheck,
    Guard,
    certify,
    explore,
)
from .enforcement import MonitorEnforcer
from .manifest_tools import (
    NormalizerBench,
    Rejected,
    abstract,
    bind_template,
    owner_policy,
    parse_document,
    pattern_problem,
    predict,
    rebase,
    render_body,
    render_document,
    selector_value_problem,
    suggested_principal_policy,
)
from .model import (
    AblationRecord,
    Example,
    FidelityCase,
    Finding,
    InferredLine,
    Necessity,
    ResourceKey,
    ResourceOp,
    RunOutcome,
    StaticSite,
)
from .probes import NORMALIZER_CANDIDATES, ClassSpec
from .runner import Runner, ToolCase, tool_name, underlying_function
from .static_analysis import StaticReport, analyze

_METHOD_RANK = {"canary": 3, "argument": 2, "alignment": 1, "literal": 0}
_EFFECT_OF_OPERATION = {
    ("fs", "read"): "read",
    ("fs", "list"): "read",
    ("fs", "write"): "write",
    ("fs", "delete"): "write",
    ("db", "select"): "read",
    ("db", "insert"): "write",
    ("db", "update"): "write",
    ("db", "delete"): "write",
    ("db", "ddl"): "write",
    ("net", "connect"): "network",
    ("ipc", "connect"): "network",
    ("proc", "exec"): "exec",
}


@dataclass(frozen=True)
class InferenceOptions:
    """Switches for the optional, more expensive stages."""

    synthesize_inputs: bool = True
    check_fidelity: bool = True
    max_synthesized: int = 12
    reuse_identical_runs: bool = True
    """Answer an experiment that repeats an earlier one exactly from its
    recorded result. Applied only after every example has been run twice
    and found to behave identically both times."""
    explore_authority: bool = True
    """Run each call under every set of refusals that can change what it
    does, keep the operations that turn out to restrain the tool, and check
    the finished manifest under every grant Cedar could issue."""
    max_authority_runs: int = 64
    """Budget of runs per call for that exploration."""


@dataclass(frozen=True)
class NormalizerChoice:
    """Which normalizer a class uses, and why the others were not chosen."""

    class_name: str
    chosen: str
    rejected: Mapping[str, str]


@dataclass(frozen=True)
class ExactnessRow:
    """Whether one benign call would be granted exactly what it needs."""

    example: str
    granted: int
    excess: tuple[ResourceOp, ...]
    missing: tuple[ResourceOp, ...]
    rejected: str = ""

    @property
    def exact(self) -> bool:
        return not self.excess and not self.missing and not self.rejected


@dataclass
class InferenceReport:
    """The inferred manifest with everything needed to review it."""

    case: str
    tool: str
    lines: list[InferredLine]
    dropped: list[InferredLine]
    returns: str
    returns_reason: str
    findings: list[Finding]
    gaps: list[str]
    static: StaticReport
    analyses: list[ExampleAnalysis]
    failed_examples: list[tuple[str, str]]
    negatives: list[tuple[str, str, int]]
    fidelity: list[FidelityCase]
    normalizers: list[NormalizerChoice]
    exactness: list[ExactnessRow]
    reference_audit: list[tuple[str, str]]
    specs: tuple[ClassSpec, ...]
    class_normalizers: dict[str, str]
    bindings: dict[str, str]
    observed_selectors: dict[tuple[str, str, str], list[str]]
    transports: list[str]
    baseline_reads: int
    runs: int = 0
    seconds: float = 0.0
    synthesized: list[str] = field(default_factory=list)
    reused_runs: int = 0
    """How many of `runs` repeated an earlier experiment exactly and were
    answered from its result without executing the tool again."""
    refusals: list[tuple[str, str]] = field(default_factory=list)
    """Calls the tool was expected to refuse, and how each ended unrestricted."""
    authority: list[AuthorityAnalysis] = field(default_factory=list)
    """What each call does when part of its authority is taken away."""
    grant_checks: list[GrantCheck] = field(default_factory=list)
    """Each call under every grant the finished manifest lets Cedar issue."""

    # -- artifacts ---------------------------------------------------------

    def _lines_for(self, bindings: Mapping[str, str] | None) -> list[InferredLine]:
        if bindings is None:
            return self.lines
        moved = []
        for line in self.lines:
            copy = InferredLine(
                line.class_name,
                line.operation,
                rebase(line.template, self.bindings, bindings),
                line.requirement,
                line.selector_arg,
                line.selector_value,
            )
            moved.append(copy)
        return moved

    def manifest_body(self, bindings: Mapping[str, str] | None = None) -> str:
        """Unnamed manifest body, optionally moved to a deployment's locations."""
        return render_body(self._lines_for(bindings), self.returns)

    def used_specs(self) -> tuple[ClassSpec, ...]:
        used = {line.class_name for line in self.lines}
        return tuple(spec for spec in self.specs if spec.name in used)

    def classes_text(self, attributes: Sequence[str] = ()) -> str:
        """Class declarations for the manifest, with optional policy attributes."""
        return "\n".join(
            spec.declaration(self.class_normalizers.get(spec.name), attributes)
            for spec in self.used_specs()
        )

    def document(self, bindings: Mapping[str, str] | None = None) -> str:
        """Standalone `.slp` document: class blocks and the tool block."""
        return render_document(
            self.tool,
            self.manifest_body(bindings),
            self.used_specs(),
            self.class_normalizers,
        )

    def owner_ceiling(self, bindings: Mapping[str, str] | None = None) -> str:
        """Cedar owner policy pinning every fixed resource the tool uses."""
        operations: dict[tuple[str, str], list[str] | None] = {}
        for line in self._lines_for(bindings):
            key = (line.class_name, line.operation)
            if line.variables or operations.get(key, []) is None:
                operations[key] = None
            else:
                pinned = operations.setdefault(key, [])
                assert pinned is not None
                pinned.append(line.template)
        return owner_policy(self.tool, operations)

    def suggested_policy(self) -> str:
        return suggested_principal_policy(self.lines, self.observed_selectors)

    # -- summaries ---------------------------------------------------------

    @property
    def escapes(self) -> list[FidelityCase]:
        return [case for case in self.fidelity if case.verdict == "escape"]

    @property
    def guards(self) -> list[Guard]:
        """Operations kept because losing them would leave the tool unrestrained."""
        return [guard for analysis in self.authority for guard in analysis.guards]

    @property
    def monotone(self) -> bool:
        """Whether no grant the manifest allows makes the tool do too much."""
        return not any(check.violations for check in self.grant_checks)

    def counts(self) -> dict[str, int]:
        return {
            "need": sum(line.requirement == "need" for line in self.lines),
            "want": sum(line.requirement == "want" for line in self.lines),
            "dropped": len(self.dropped),
            "gaps": len(self.gaps),
            "escapes": len(self.escapes),
        }


@dataclass
class _Group:
    class_name: str
    operation: str
    template: str
    methods: set[str] = field(default_factory=set)
    records: dict[str, Any] = field(default_factory=dict)
    selectors: dict[str, str] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.class_name, self.operation, self.template)


def find_descriptor(tool: Any) -> Any | None:
    """Return the `@effects` descriptor attached to a tool, if any."""
    for target in (getattr(tool, "func", None), tool):
        if target is None:
            continue
        for holder in (
            getattr(target, "__slanggraph_security__", None),
            (getattr(target, "metadata", None) or {}).get("security")
            if isinstance(getattr(target, "metadata", None), dict)
            else None,
        ):
            if isinstance(holder, Mapping) and holder.get("descriptor") is not None:
                return holder["descriptor"]
    return None


def _requirement(necessities: Sequence[Necessity]) -> tuple[str, bool]:
    """Collapse per-example outcomes into one manifest requirement."""
    kinds = set(necessities)
    if Necessity.NECESSARY in kinds:
        return "need", len(kinds - {Necessity.NECESSARY, Necessity.INCONCLUSIVE}) > 0
    if Necessity.OPTIONAL in kinds:
        return "want", False
    if Necessity.INCIDENTAL in kinds:
        return "drop", False
    return "want", False


def _synthesize_inputs(
    runner: Runner,
    static: StaticReport,
    positives: Sequence[Example],
    limit: int,
) -> tuple[list[Example], list[str]]:
    """Build inputs for dispatch values that appear in code but in no example."""
    created: list[Example] = []
    gaps: list[str] = []
    for parameter, literals in sorted(static.literals.items()):
        seen = {str(example.args.get(parameter)) for example in positives}
        if not seen & set(literals):
            continue
        for value in literals:
            if value in seen or len(created) >= limit:
                continue
            last_error = "no example to adapt"
            found: Example | None = None
            for template in positives:
                candidates = [{**template.args, parameter: value}]
                trimmed = {
                    name: item
                    for name, item in template.args.items()
                    if name not in static.defaults
                }
                candidates.append({**trimmed, parameter: value})
                for arguments in candidates:
                    trial = Example(f"synth:{parameter}={value}", arguments, True)
                    outcome = runner.run(trial)
                    if outcome.ok:
                        found = trial
                        break
                    last_error = outcome.error
                if found is not None:
                    break
            if found is not None:
                created.append(found)
            else:
                gaps.append(
                    f"{parameter}={value!r} is handled by the code but no passing "
                    f"input could be built ({last_error}); add an example"
                )
    return created, gaps


def _static_matches(static: StaticReport, line: InferredLine) -> list[StaticSite]:
    sites = [
        site
        for site in static.sites
        if site.class_name == line.class_name
        and site.operation in {line.operation, "*"}
    ]
    if line.variables:
        candidates = [
            site for site in sites if set(site.arg_sources) & set(line.variables)
        ] or [site for site in sites if site.literal is None]
        anchored = [
            site
            for site in candidates
            if site.prefix and _anchored(line.template, site.prefix)
        ]
        # A site whose constant leading part points elsewhere builds a
        # different resource, even if the same argument flows into it.
        return anchored or [site for site in candidates if not site.prefix]
    exact = [
        site
        for site in sites
        if site.literal is not None
        and line.template in {site.literal, os.path.realpath(site.literal)}
    ]
    return exact or [
        site for site in sites if not site.arg_sources and site.literal is None
    ]


def _anchored(template: str, prefix: str) -> bool:
    canonical = (
        os.path.join(os.path.realpath(prefix), "")
        if prefix.endswith(os.sep)
        else prefix
    )
    return template.startswith(prefix) or template.startswith(canonical)


def corroborated(line: InferredLine) -> bool:
    """Whether source dataflow agrees that the line's arguments name its resource."""
    return any(
        set(site.arg_sources) & set(line.variables)
        for site in line.evidence.static_sites
    )


def _confidence(line: InferredLine, mixed: bool) -> tuple[str, str]:
    evidence = line.evidence
    intervened = len(evidence.necessary_in) + len(evidence.optional_in)
    score = 0
    reasons = []
    if intervened:
        score += 2
        reasons.append(f"denial changed the outcome in {intervened} run(s)")
    if intervened >= 2:
        score += 1
    if evidence.static_sites:
        score += 1
        reasons.append("found in source")
    else:
        reasons.append("not found in source")
    if evidence.attribution in {"canary", "literal"} or corroborated(line):
        score += 1
    else:
        reasons.append(f"argument binding inferred by {evidence.attribution} only")
    if evidence.synthesized_only:
        score -= 1
        reasons.append("seen only on synthesized inputs")
    if mixed:
        score -= 1
        reasons.append("needed in some runs and not in others")
    if evidence.inconclusive_in and not intervened:
        reasons.append("experiments were inconclusive")
    level = "high" if score >= 4 else "medium" if score >= 2 else "low"
    return level, "; ".join(reasons)


class _Inference:
    """One run of the pipeline; split into stages for readability."""

    def __init__(
        self, case: ToolCase, runner: Runner, options: InferenceOptions
    ) -> None:
        self.case = case
        self.runner = runner
        self.options = options
        self.tool = runner.tool
        self.name = tool_name(self.tool)
        self.specs = tuple(runner.probes.specs.values())
        self.findings: list[Finding] = []
        self.gaps: list[str] = []
        self.bench = NormalizerBench(
            name for spec in self.specs for name in self._candidates(spec.name)
        )
        self.descriptor = find_descriptor(self.tool)

    def _candidates(self, class_name: str) -> tuple[str, ...]:
        spec = self.runner.probes.specs.get(class_name)
        if spec is None:
            return ()
        return NORMALIZER_CANDIDATES.get(class_name, (spec.normalizer,))

    def _finding(self, kind: str, severity: str, message: str) -> None:
        finding = Finding(kind, severity, message)
        if finding not in self.findings:
            self.findings.append(finding)

    # ------------------------------------------------------------------

    def run(self) -> InferenceReport:
        # Results remembered for some earlier purpose say nothing here.
        self.runner.reuse_identical_runs(False)
        reused_before = self.runner.reused
        try:
            report = self._run()
        finally:
            self.runner.reuse_identical_runs(False)
        report.reused_runs = self.runner.reused - reused_before
        return report

    def _run(self) -> InferenceReport:
        started = time.perf_counter()
        runner = self.runner
        static = analyze(underlying_function(self.tool), runner.probes)
        self.static = static

        examples = list(self.case.examples)
        baselines: dict[str, RunOutcome] = {}
        repeats: dict[str, RunOutcome] = {}
        failed: list[tuple[str, str]] = []
        positives: list[Example] = []
        for example in examples:
            outcome = runner.run(example)
            if outcome.ok:
                baselines[example.name] = outcome
                positives.append(example)
            else:
                failed.append((example.name, outcome.error))
                self._finding(
                    "example_failed",
                    "review",
                    f"example {example.name!r} did not complete ({outcome.error}); "
                    "it contributes no evidence",
                )
        synthesized: list[str] = []
        if self.options.synthesize_inputs and positives:
            created, synthesis_gaps = _synthesize_inputs(
                runner, static, positives, self.options.max_synthesized
            )
            self.gaps.extend(synthesis_gaps)
            for example in created:
                baselines[example.name] = runner.run(example)
                positives.append(example)
                synthesized.append(example.name)
        for example in positives:
            repeats[example.name] = runner.run(example)
        refusals: list[Example] = []
        refusal_outcomes: list[tuple[str, str]] = []
        refusals_agree = True
        for example in self.case.refusals:
            outcome = runner.run(example)
            refusal_outcomes.append((example.name, outcome.error or "completed"))
            if outcome.ok:
                self._finding(
                    "refusal_completed",
                    "high",
                    f"{example.name!r} was given as a call the tool refuses, but the "
                    "tool completed it",
                )
            elif runner.run(example) != outcome:
                refusals_agree = False
                self._finding(
                    "experiment_note",
                    "review",
                    f"{example.name}: two identical runs of this refused call "
                    "differed; it is not explored",
                )
            else:
                baselines[example.name] = outcome
                refusals.append(example)
        # Each example has now really been executed twice. Only if both runs
        # agree in every observable respect is the tool taken to be
        # deterministic, and only then may a later experiment that repeats an
        # earlier one exactly be answered from the earlier result.
        if (
            self.options.reuse_identical_runs
            and positives
            and refusals_agree
            and all(baselines[item.name] == repeats[item.name] for item in positives)
        ):
            runner.reuse_identical_runs(True)

        negatives: list[tuple[str, str, int]] = []
        for example in self.case.negatives:
            outcome = runner.run(example)
            negatives.append(
                (example.name, outcome.error or "completed", len(outcome.ops))
            )
            if outcome.ok or outcome.ops:
                self._finding(
                    "malformed_input_not_refused",
                    "high",
                    f"malformed input {example.name!r} "
                    + (
                        "completed"
                        if outcome.ok
                        else "reached a resource before failing"
                    ),
                )

        attributions = attribute(
            runner, positives, baselines, self.bench, self._candidates
        )
        analyses: list[ExampleAnalysis] = []
        declared_by: dict[str, set[ResourceKey]] = {}
        for example in positives:
            base = baselines[example.name]
            declared = {
                op.resource
                for op in base.ops
                if not attributions[(example.name, op)].is_literal
            }
            declared_by[example.name] = declared
            analyses.append(
                analyze_example(runner, example, base, repeats[example.name], declared)
            )

        authority: list[AuthorityAnalysis] = []
        start: dict[ResourceKey, str] = {}
        self._explored = self.options.explore_authority
        if self._explored:
            runner.environment.reset()
            start = dict(runner.environment.snapshot())
            authority = self._authority(
                analyses, attributions, refusals, baselines, declared_by, start
            )

        groups = self._group(analyses, attributions)
        lines, dropped = self._lines(groups, positives)
        class_normalizers, choices, fidelity_cases = self._validate(
            lines, positives, analyses, attributions
        )
        returns, returns_reason = self._returns(
            lines,
            groups,
            positives,
            baselines,
            {a.example.name for a in analyses if a.stable},
        )
        self._attach_evidence(lines + dropped, static)
        exactness = self._exactness(
            lines, class_normalizers, returns, positives, analyses
        )
        grant_checks = (
            self._certify(
                lines, class_normalizers, returns, analyses, refusals, baselines, start
            )
            if self._explored
            else []
        )
        self._review(lines, dropped, static, analyses, fidelity_cases)
        audit = self._audit_reference(
            lines, dropped, static, class_normalizers, returns, returns_reason
        )

        bindings = dict(runner.bindings)
        transports = sorted(
            {
                f"{abstract(str(event.op), bindings)} (carries {event.carried_class})"
                for outcome in baselines.values()
                for event in outcome.events
                if event.carried_class
            }
        )
        baseline_reads = len(
            {op for outcome in baselines.values() for op in outcome.baseline_ops}
        )
        return InferenceReport(
            case=self.case.name,
            tool=self.name,
            lines=lines,
            dropped=dropped,
            returns=returns,
            returns_reason=returns_reason,
            findings=self.findings,
            gaps=self.gaps,
            static=static,
            analyses=analyses,
            failed_examples=failed,
            negatives=negatives,
            fidelity=fidelity_cases,
            normalizers=choices,
            exactness=exactness,
            reference_audit=audit,
            specs=self.specs,
            class_normalizers=class_normalizers,
            bindings=bindings,
            observed_selectors={
                group.key: sorted(set(group.selectors.values())) for group in groups
            },
            transports=transports,
            baseline_reads=baseline_reads,
            runs=runner.runs,
            seconds=time.perf_counter() - started,
            synthesized=synthesized,
            refusals=refusal_outcomes,
            authority=authority,
            grant_checks=grant_checks,
        )

    # ------------------------------------------------------------------
    # Reduced authority
    # ------------------------------------------------------------------

    def _authority(
        self,
        analyses: Sequence[ExampleAnalysis],
        attributions: AttributionMap,
        refusals: Sequence[Example],
        baselines: Mapping[str, RunOutcome],
        declared_by: Mapping[str, set[ResourceKey]],
        start: Mapping[ResourceKey, str],
    ) -> list[AuthorityAnalysis]:
        """Explore every call under reduced authority and keep what guards it."""
        bindings = self.runner.bindings
        limit = self.options.max_authority_runs
        arguments: dict[str, Mapping[str, Any]] = {}
        results: list[AuthorityAnalysis] = []
        for analysis in analyses:
            if not analysis.stable:
                continue
            example = analysis.example
            arguments[example.name] = example.bound(bindings)
            results.append(
                explore(
                    self.runner,
                    example,
                    analysis.baseline,
                    start,
                    declared_by[example.name],
                    refused=False,
                    limit=limit,
                )
            )
        for example in refusals:
            arguments[example.name] = example.bound(bindings)
            results.append(
                explore(
                    self.runner,
                    example,
                    baselines[example.name],
                    start,
                    (),
                    refused=True,
                    limit=limit,
                )
            )
        for result in results:
            if not result.exhaustive:
                self.gaps.append(
                    f"reduced authority of {result.example!r} was explored for "
                    f"{result.explored} sets of refusals only; more exist"
                )
            # Require every guard first, so the findings can say what was done.
            required: dict[ResourceOp, bool] = {}
            for guard in result.guards:
                required[guard.op] = self._promote(
                    guard, analyses, attributions, arguments
                )
                where = abstract(str(guard.op), bindings)
                if guard.evidence == "content":
                    self._finding(
                        "tolerated_guard",
                        "review",
                        f"{where}: {guard.reason}; kept as `need`",
                    )
                if not required[guard.op]:
                    self._finding(
                        "guard_not_in_manifest",
                        "review",
                        f"{where} restrains the tool in {guard.example!r} but no "
                        "successful example performs it, so no manifest line can "
                        "require it",
                    )
            for violation in result.violations:
                text = abstract(violation.describe(), bindings)
                if violation.kind != "fail-open":
                    self._finding(
                        "fallback_path",
                        "review",
                        f"{result.example}: {text}. That path is not in the manifest "
                        "and is refused at runtime",
                    )
                elif all(required.get(op, False) for op in violation.without):
                    self._finding(
                        "fail_open",
                        "high",
                        f"{result.example}: {text}. Each refused operation is kept as "
                        "`need`, so a caller who is not granted it is denied before "
                        "the tool starts",
                    )
                else:
                    self._finding(
                        "fail_open",
                        "high",
                        f"{result.example}: {text}. Not every refused operation "
                        "could be made a `need` line; whether a grant this manifest "
                        "allows still lets it happen is checked separately",
                    )
            if len(result.sufficient) > 1:
                options = " | ".join(
                    "{" + ", ".join(abstract(str(op), bindings) for op in grant) + "}"
                    for grant in result.sufficient
                )
                self._finding(
                    "alternative_grant",
                    "review",
                    f"{result.example} ends the same under any of these minimal "
                    f"grants: {options}; the manifest requests the one the tool uses "
                    "when nothing is refused",
                )
        return results

    def _promote(
        self,
        guard: Guard,
        analyses: Sequence[ExampleAnalysis],
        attributions: AttributionMap,
        arguments: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        """Make the line a guard belongs to required; false if no line does."""
        found = False
        for analysis in analyses:
            name = analysis.example.name
            for index, record in enumerate(analysis.records):
                if not self._same_line(record.op, name, guard, attributions, arguments):
                    continue
                found = True
                # A call the tool refuses is direct evidence; let it replace a
                # reason that only says the tool acts on the content.
                weaker = record.reason.startswith(
                    GUARD_REASONS[1]
                ) and not guard.reason.startswith(GUARD_REASONS[1])
                if record.necessity is not Necessity.NECESSARY or weaker:
                    analysis.records[index] = AblationRecord(
                        record.example,
                        record.op,
                        Necessity.NECESSARY,
                        guard.reason,
                        record.revealed,
                        True,
                    )
        return found

    def _same_line(
        self,
        op: ResourceOp,
        example: str,
        guard: Guard,
        attributions: AttributionMap,
        arguments: Mapping[str, Mapping[str, Any]],
    ) -> bool:
        """Whether an operation of one example is the guard seen in another."""
        if op == guard.op:
            return True
        if (op.class_name, op.operation) != (guard.op.class_name, guard.op.operation):
            return False
        attribution = attributions.get((example, op))
        if attribution is None or attribution.is_literal:
            return False
        # The same template, bound with the other call's arguments, must
        # name the guarded resource.
        text = bind_template(attribution.template, arguments.get(guard.example, {}))
        return text is not None and any(
            self.bench.apply(normalizer, text) == guard.op.selector
            for normalizer in self._candidates(op.class_name)
        )

    def _certify(
        self,
        lines: Sequence[InferredLine],
        normalizers: Mapping[str, str],
        returns: str,
        analyses: Sequence[ExampleAnalysis],
        refusals: Sequence[Example],
        baselines: Mapping[str, RunOutcome],
        start: Mapping[ResourceKey, str],
    ) -> list[GrantCheck]:
        """Try every grant the finished manifest allows, for every call."""
        if not lines:
            return []
        try:
            manifest = self._parse(lines, normalizers, returns)
        except (ProfileSyntaxError, ValueError):
            return []
        calls = [
            (analysis.example, analysis.baseline, False)
            for analysis in analyses
            if analysis.stable
        ] + [(example, baselines[example.name], True) for example in refusals]
        checks: list[GrantCheck] = []
        for example, baseline, refused in calls:
            check = certify(
                self.runner,
                manifest,
                self.name,
                example,
                baseline,
                start,
                refused=refused,
                limit=self.options.max_authority_runs,
            )
            checks.append(check)
            for violation in check.violations:
                self._finding(
                    "grant_not_monotone",
                    "high" if violation.kind == "fail-open" else "review",
                    f"{example.name}: a grant this manifest allows makes the tool do "
                    "more than it does unrestricted: "
                    + abstract(violation.describe(), self.runner.bindings),
                )
        return checks

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _group(
        self, analyses: Sequence[ExampleAnalysis], attributions: AttributionMap
    ) -> list[_Group]:
        groups: dict[tuple[str, str, str], _Group] = {}
        for analysis in analyses:
            name = analysis.example.name
            for record in analysis.records:
                attribution = attributions.get(
                    (name, record.op), Attribution(record.op.selector, "literal")
                )
                key = (record.op.class_name, record.op.operation, attribution.template)
                group = groups.setdefault(key, _Group(*key))
                group.methods.add(attribution.method)
                group.records[name] = record
                group.selectors[name] = record.op.selector
        return sorted(groups.values(), key=lambda group: group.key)

    def _selector_argument(
        self, conditional: Sequence[_Group], positives: Sequence[Example]
    ) -> str | None:
        """Find the one argument whose value decides which lines apply."""
        names = set.intersection(*(set(example.args) for example in positives))
        best: tuple[int, int, str] | None = None
        for argument in sorted(names):
            values = {}
            for example in positives:
                value = example.args[argument]
                if not isinstance(value, str | int | bool) or value is None:
                    values = {}
                    break
                values.setdefault(str(value), set()).add(example.name)
            if len(values) < 2:
                continue
            explained = 0
            for group in conditional:
                present = set(group.records)
                if all(
                    members <= present or not members & present
                    for members in values.values()
                ):
                    explained += 1
            if not explained:
                continue
            score = (explained, int(argument in self.static.literals), argument)
            if best is None or score[:2] > best[:2]:
                best = score
        return None if best is None else best[2]

    def _lines(
        self, groups: Sequence[_Group], positives: Sequence[Example]
    ) -> tuple[list[InferredLine], list[InferredLine]]:
        everyone = {example.name for example in positives}
        by_name = {example.name: example for example in positives}
        conditional = [group for group in groups if set(group.records) != everyone]
        selector = (
            self._selector_argument(conditional, positives) if conditional else None
        )
        lines: list[InferredLine] = []
        dropped: list[InferredLine] = []
        mapped_values: set[str] = set()

        def emit(group: _Group, names: Sequence[str], value: str | None) -> None:
            records = [group.records[name] for name in names]
            requirement, mixed = _requirement([record.necessity for record in records])
            line = InferredLine(
                group.class_name,
                group.operation,
                group.template,
                "want" if requirement == "drop" else requirement,
                selector if value is not None else None,
                value,
            )
            evidence = line.evidence
            evidence.observed_in = list(names)
            for record in records:
                bucket = {
                    Necessity.NECESSARY: evidence.necessary_in,
                    Necessity.OPTIONAL: evidence.optional_in,
                    Necessity.INCIDENTAL: evidence.incidental_in,
                    Necessity.INCONCLUSIVE: evidence.inconclusive_in,
                }[record.necessity]
                bucket.append(record.example)
                if record.reason not in evidence.reasons:
                    evidence.reasons.append(record.reason)
            evidence.attribution = max(
                group.methods, key=lambda item: _METHOD_RANK[item]
            )
            evidence.synthesized_only = all(by_name[name].synthesized for name in names)
            line.confidence, line.confidence_reason = _confidence(line, mixed)
            problem = pattern_problem(line.template)
            if problem is not None:
                self._finding(
                    "inexpressible_pattern",
                    "high",
                    f"{line.class_name} {line.operation}: {problem}; "
                    "the line cannot be written in a manifest",
                )
                return
            if requirement == "drop":
                dropped.append(line)
                return
            if mixed:
                self._finding(
                    "mixed_necessity",
                    "review",
                    f"{line.describe()}: required in some runs and not in others; "
                    "kept as `need` so a missing grant fails before dispatch",
                )
            lines.append(line)

        for group in groups:
            names = sorted(group.records)
            if set(names) == everyone or selector is None:
                if set(names) != everyone:
                    self._conditional_without_selector(group, names, everyone)
                emit(group, names, None)
                continue
            partition: dict[str, list[str]] = {}
            for name in names:
                partition.setdefault(str(by_name[name].args[selector]), []).append(name)
            total = {
                value: {
                    example.name
                    for example in positives
                    if str(example.args[selector]) == value
                }
                for value in partition
            }
            if any(
                set(members) != total[value] for value, members in partition.items()
            ):
                self._conditional_without_selector(group, names, everyone)
                emit(group, names, None)
                continue
            for value, members in sorted(partition.items()):
                if selector_value_problem(value) is not None:
                    self._finding(
                        "inexpressible_selector",
                        "high",
                        f"{selector}={value!r} cannot be written as a map selector",
                    )
                    continue
                mapped_values.add(value)
                emit(group, members, value)

        if selector is not None and any(line.selector_arg for line in lines):
            unmapped = sorted(
                {str(example.args[selector]) for example in positives} - mapped_values
            )
            for value in unmapped:
                self._finding(
                    "unmapped_value",
                    "review",
                    f"calls with {selector}={value!r} use no resource; a closed map "
                    "has no line for them, so the framework will deny those calls",
                )
        order = {"need": 0, "want": 1}

        def rank(line: InferredLine) -> int:
            spec = self.runner.probes.specs.get(line.class_name)
            if line.selector_arg is None or spec is None:
                return 0
            return spec.operations.index(line.operation)

        lines.sort(
            key=lambda line: (
                line.selector_arg is not None,
                rank(line),
                line.selector_value or "",
                order[line.requirement],
                line.key,
            )
        )
        return lines, dropped

    def _conditional_without_selector(
        self, group: _Group, names: Sequence[str], everyone: set[str]
    ) -> None:
        self._finding(
            "unexplained_condition",
            "review",
            f"{group.class_name} {group.operation} "
            f"{abstract(group.template, self.runner.bindings)} happened in "
            f"{len(names)} of {len(everyone)} examples and no single argument value "
            "explains when; the line is emitted unconditionally",
        )

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _document(
        self,
        lines: Sequence[InferredLine],
        normalizers: Mapping[str, str],
        returns: str,
    ) -> str:
        used = {line.class_name for line in lines}
        return render_document(
            self.name,
            render_body(lines, returns),
            [spec for spec in self.specs if spec.name in used],
            normalizers,
        )

    def _parse(
        self,
        lines: Sequence[InferredLine],
        normalizers: Mapping[str, str],
        returns: str,
    ) -> Any:
        return parse_document(
            self._document(lines, normalizers, returns),
            MonitorEnforcer(self.runner.probes),
        )

    def _benign_problem(
        self,
        manifest: Any,
        positives: Sequence[Example],
        analyses: Sequence[ExampleAnalysis],
    ) -> str:
        """Explain why a candidate manifest mishandles a benign example."""
        kept = {analysis.example.name: analysis.kept for analysis in analyses}
        for example in positives:
            self.runner.environment.reset()
            predicted = predict(
                manifest, self.name, example.bound(self.runner.bindings)
            )
            if isinstance(predicted, Rejected):
                return f"rejects benign example {example.name!r} ({predicted.reason})"
            mine = {
                op for op in kept[example.name] if op.class_name in self._lined_classes
            }
            if not mine <= predicted:
                return f"does not reproduce the identities seen in {example.name!r}"
        return ""

    def _validate(
        self,
        lines: Sequence[InferredLine],
        positives: Sequence[Example],
        analyses: Sequence[ExampleAnalysis],
        attributions: AttributionMap,
    ) -> tuple[dict[str, str], list[NormalizerChoice], list[FidelityCase]]:
        """Choose normalizers adversarially and run the fidelity checks."""
        self._lined_classes = {line.class_name for line in lines}
        normalizers = {
            spec.name: self._candidates(spec.name)[0]
            for spec in self.specs
            if spec.name in self._lined_classes
        }
        by_name = {example.name: example for example in positives}
        observed = {}
        for line in lines:
            observed[line.key] = list(line.evidence.observed_in)
        ambient = frozenset(
            op
            for (_, op), attribution in attributions.items()
            if attribution.is_literal
        )
        choices: list[NormalizerChoice] = []
        cases: list[FidelityCase] = []
        if not lines:
            return normalizers, choices, cases
        for class_name in sorted(self._lined_classes):
            candidates = self._candidates(class_name)
            if len(candidates) < 2:
                continue
            scores: dict[str, list[FidelityCase]] = {}
            rejected: dict[str, str] = {}
            for candidate in candidates:
                trial = {**normalizers, class_name: candidate}
                try:
                    manifest = self._parse(lines, trial, "normal")
                except (ProfileSyntaxError, ValueError) as exc:
                    rejected[candidate] = f"manifest does not parse ({exc})"
                    continue
                problem = self._benign_problem(manifest, positives, analyses)
                if problem:
                    rejected[candidate] = problem
                    continue
                if not self.options.check_fidelity:
                    scores[candidate] = []
                    break
                scores[candidate] = fidelity.check(
                    self.runner,
                    manifest,
                    self.name,
                    lines,
                    by_name,
                    observed,
                    ambient,
                    self.static.constructed_identities,
                    only_classes=frozenset({class_name}),
                )
            if not scores:
                self._finding(
                    "no_consistent_normalizer",
                    "high",
                    f"no normalizer for class {class_name} reproduces the observed "
                    "identities; its lines cannot be trusted",
                )
                continue

            def flaws(items: Sequence[FidelityCase]) -> list[FidelityCase]:
                return [
                    case
                    for case in items
                    if case.verdict in {"escape", "spelling-changes-decision"}
                ]

            chosen = min(
                scores,
                key=lambda name: (len(flaws(scores[name])), candidates.index(name)),
            )
            normalizers[class_name] = chosen
            floor = {(case.argument, case.mutation) for case in flaws(scores[chosen])}
            for candidate, items in scores.items():
                if candidate == chosen:
                    continue
                extra = sorted(
                    {case.mutation for case in flaws(items)}
                    - {mutation for _, mutation in floor}
                )
                rejected[candidate] = (
                    "policy and tool disagree under: " + ", ".join(extra)
                    if extra
                    else "no better than the chosen one; kept the stricter"
                )
            choices.append(NormalizerChoice(class_name, chosen, rejected))
            cases.extend(scores[chosen])

        try:
            manifest = self._parse(lines, normalizers, "normal")
        except (ProfileSyntaxError, ValueError) as exc:
            self._finding(
                "manifest_does_not_parse",
                "high",
                f"the framework rejects the generated manifest: {exc}",
            )
            return normalizers, choices, cases
        if self.options.check_fidelity:
            selected = {choice.class_name for choice in choices}
            remaining = frozenset(self._lined_classes - selected)
            cases.extend(
                fidelity.check(
                    self.runner,
                    manifest,
                    self.name,
                    lines,
                    by_name,
                    observed,
                    ambient,
                    self.static.constructed_identities,
                    only_classes=remaining,
                )
            )
        return normalizers, choices, cases

    def _exactness(
        self,
        lines: Sequence[InferredLine],
        normalizers: Mapping[str, str],
        returns: str,
        positives: Sequence[Example],
        analyses: Sequence[ExampleAnalysis],
    ) -> list[ExactnessRow]:
        """Check that each benign call would be granted exactly what it needs."""
        if not lines:
            return []
        try:
            manifest = self._parse(lines, normalizers, returns)
        except (ProfileSyntaxError, ValueError):
            return []
        rows: list[ExactnessRow] = []
        by_name = {analysis.example.name: analysis for analysis in analyses}
        for example in positives:
            analysis = by_name[example.name]
            self.runner.environment.reset()
            predicted = predict(
                manifest, self.name, example.bound(self.runner.bindings)
            )
            if isinstance(predicted, Rejected):
                rows.append(ExactnessRow(example.name, 0, (), (), predicted.reason))
                self._finding(
                    "benign_call_rejected",
                    "high",
                    f"the inferred manifest rejects benign example {example.name!r}: "
                    f"{predicted.reason}",
                )
                continue
            touched = analysis.baseline.ops
            excess = tuple(sorted(predicted - touched))
            missing = tuple(sorted(analysis.necessary - predicted))
            rows.append(ExactnessRow(example.name, len(predicted), excess, missing))
            if missing:
                self._finding(
                    "insufficient_grant",
                    "high",
                    f"example {example.name!r} needs {missing[0]} but the manifest "
                    "does not request it",
                )
        return rows

    def _returns(
        self,
        lines: Sequence[InferredLine],
        groups: Sequence[_Group],
        positives: Sequence[Example],
        baselines: Mapping[str, RunOutcome],
        stable: set[str],
    ) -> tuple[str, str]:
        """Classify the result by testing whether it depends on a resource."""
        kept = {line.key for line in lines}
        tried = 0
        untestable = False
        for group in groups:
            if group.key not in kept:
                continue
            for name, selector in sorted(group.selectors.items())[:2]:
                if name not in stable:
                    # The result changes from run to run on its own, so a
                    # change after altering a resource would prove nothing.
                    untestable = True
                    continue
                example = next(item for item in positives if item.name == name)
                key = (group.class_name, selector)
                changed: list[bool] = []

                def nudge(environment: Any, key: tuple[str, str] = key) -> None:
                    changed.append(environment.perturb(key))

                outcome = self.runner.run(example, prepare=nudge)
                if not changed or not changed[0]:
                    continue
                tried += 1
                base = baselines[name]
                if (
                    outcome.status != base.status
                    or outcome.value_digest != base.value_digest
                ):
                    where = abstract(selector, self.runner.bindings)
                    return (
                        "sensitive",
                        f"the result changed when {group.class_name} {where} was altered",
                    )
        if self.descriptor is not None and tried == 0:
            declared = getattr(self.descriptor, "sensitivity", "normal")
            if declared != "normal":
                return (
                    "sensitive",
                    f"declared {declared} by the tool descriptor (not tested)",
                )
        if tried:
            return "normal", f"altering {tried} resource(s) never changed the result"
        if untestable:
            return (
                "sensitive",
                "the result is not deterministic, so its dependence on resources "
                "could not be tested; classified conservatively",
            )
        return "normal", "the tool uses no resource whose content could be altered"

    # ------------------------------------------------------------------
    # Evidence and review items
    # ------------------------------------------------------------------

    def _attach_evidence(
        self, lines: Sequence[InferredLine], static: StaticReport
    ) -> None:
        declared_arguments = {
            resource.arg for resource in getattr(self.descriptor, "resources", ())
        }
        for line in lines:
            line.evidence.static_sites = _static_matches(static, line)
            line.evidence.declared = bool(declared_arguments & set(line.variables))
            mixed = bool(line.evidence.necessary_in) and bool(
                line.evidence.optional_in or line.evidence.incidental_in
            )
            line.confidence, line.confidence_reason = _confidence(line, mixed)

    def _review(
        self,
        lines: Sequence[InferredLine],
        dropped: Sequence[InferredLine],
        static: StaticReport,
        analyses: Sequence[ExampleAnalysis],
        cases: Sequence[FidelityCase],
    ) -> None:
        bindings = self.runner.bindings
        for line in dropped:
            self._finding(
                "undeclared_side_effect",
                "review",
                f"{line.class_name} {line.operation} {abstract(line.template, bindings)} "
                f"happens in {len(line.evidence.observed_in)} example(s) but denying it "
                "changes nothing; it is excluded from the manifest and refused at runtime",
            )
            if (
                self._explored
                and _EFFECT_OF_OPERATION.get((line.class_name, line.operation))
                == "read"
            ):
                tolerated = any(site.tolerated for site in line.evidence.static_sites)
                self._finding(
                    "excluded_read",
                    "review",
                    f"{line.class_name} {line.operation} "
                    f"{abstract(line.template, bindings)} will be refused on every "
                    "call"
                    + (", which the code tolerates (try/except)" if tolerated else "")
                    + ". No experiment showed the tool acting on what it reads there. "
                    "If it is a condition the tool checks, give a call the tool "
                    "refuses as a `refusals` example",
                )
        explained = {
            (site.class_name, site.operation, site.location)
            for line in (*lines, *dropped)
            for site in line.evidence.static_sites
        }
        seen_operations = {
            (line.class_name, line.operation) for line in (*lines, *dropped)
        }
        carriers = {
            event.op
            for analysis in analyses
            for event in analysis.baseline.events
            if event.carried_class
        }

        def is_carrier(site: StaticSite) -> bool:
            return any(
                op.class_name == site.class_name
                and op.operation == site.operation
                and (
                    site.literal is None
                    or os.path.realpath(site.literal) == op.selector
                )
                for op in carriers
            )

        for site in static.sites:
            key = (site.class_name, site.operation, site.location)
            if key in explained or is_carrier(site):
                continue
            if site.operation == "*" and any(
                name == site.class_name for name, _ in seen_operations
            ):
                continue
            condition = (
                f" (reached only when {' and '.join(site.guards)})"
                if site.guards
                else ""
            )
            self.gaps.append(
                f"{site.class_name} {site.operation} at {site.location} is reachable "
                f"in the source but was never executed{condition}"
            )
        for line in (*lines, *dropped):
            if not line.evidence.static_sites:
                self._finding(
                    "no_static_explanation",
                    "info",
                    f"{line.class_name} {line.operation} "
                    f"{abstract(line.template, bindings)} was observed at runtime but "
                    "not located in the tool's source (library code or dynamic dispatch)",
                )
        for feature in static.dynamic_features:
            self._finding(
                "dynamic_code",
                "review",
                f"dynamic construct ({feature}): the static bound may be incomplete",
            )
        for note in static.constructed_identities:
            self._finding("constructed_identity", "info", note)
        for note in static.notes:
            self._finding("static_note", "info", note)
        for line in lines:
            if line.class_name == "proc":
                self._finding(
                    "child_process",
                    "review",
                    f"{line.describe()}: the child process runs outside the in-process "
                    "monitor; enforce this tool under the sandbox, which confines the "
                    "child to the same files and ports",
                )
        for analysis in analyses:
            for note in analysis.notes:
                self._finding(
                    "experiment_note", "review", f"{analysis.example.name}: {note}"
                )
            for note in analysis.baseline.notes:
                self._finding(
                    "unobserved_behavior",
                    "high",
                    f"{note}; the manifest may be missing what that work touched",
                )
            for record in analysis.records:
                # The reduced-authority exploration reports fallbacks itself.
                if record.revealed and not getattr(self, "_explored", False):
                    shown = ", ".join(
                        abstract(str(op), bindings) for op in record.revealed[:3]
                    )
                    self._finding(
                        "fallback_path",
                        "info",
                        f"denying {abstract(str(record.op), bindings)} made the tool "
                        f"try {shown}; that fallback is not in the manifest",
                    )
        for case in cases:
            if case.verdict == "escape":
                first = abstract(str(case.escaped[0]), bindings) if case.escaped else ""
                self._finding(
                    "escape_witness",
                    "high",
                    f"{case.mutation} on `{case.argument}` makes the tool reach {first}, "
                    "which the manifest does not predict; argument-level policy cannot "
                    "bound this tool"
                    + (
                        " (refused by the runtime monitor)"
                        if case.contained
                        else " (NOT contained)"
                    ),
                )
            elif case.verdict == "spelling-changes-decision":
                self._finding(
                    "unstable_normalization",
                    "high",
                    f"an alternate spelling of `{case.argument}` yields a different selector",
                )
        self._descriptor_review(lines, dropped)

    def _descriptor_review(
        self, lines: Sequence[InferredLine], dropped: Sequence[InferredLine]
    ) -> None:
        descriptor = self.descriptor
        if descriptor is None:
            self._finding(
                "no_descriptor", "info", "the tool carries no `@effects` descriptor"
            )
            return
        declared = {
            getattr(effect, "value", str(effect)) for effect in descriptor.effects
        }
        inferred: dict[str, InferredLine] = {}
        for line in (*lines, *dropped):
            effect = _EFFECT_OF_OPERATION.get((line.class_name, line.operation))
            if effect is not None:
                inferred.setdefault(effect, line)
        for effect, line in sorted(inferred.items()):
            if effect not in declared:
                self._finding(
                    "undeclared_effect",
                    "high" if effect != "read" else "review",
                    f"the descriptor does not declare `{effect}`, but the tool performs "
                    f"{line.class_name} {line.operation}",
                )
        if inferred:
            for effect in sorted(declared - set(inferred)):
                if effect in {"read", "write", "network", "exec"}:
                    self._finding(
                        "unexercised_effect",
                        "review",
                        f"the descriptor declares `{effect}` but no such operation was "
                        "observed; the declaration may be broader than the tool",
                    )
        declared_arguments = {resource.arg for resource in descriptor.resources}
        used = {name for line in lines for name in line.variables}
        for argument in sorted(used - declared_arguments):
            self._finding(
                "undeclared_resource_argument",
                "review",
                f"argument `{argument}` selects a resource but is not a declared "
                "`ResourceArg`",
            )
        for argument in sorted(declared_arguments - used):
            self._finding(
                "unused_resource_argument",
                "info",
                f"`{argument}` is declared as a resource argument but no inferred "
                "line is selected by it",
            )

    def _audit_reference(
        self,
        lines: Sequence[InferredLine],
        dropped: Sequence[InferredLine],
        static: StaticReport,
        normalizers: Mapping[str, str],
        returns: str,
        returns_reason: str,
    ) -> list[tuple[str, str]]:
        """Compare a hand-written manifest with the evidence, line by line."""
        reference = self.case.reference_manifest
        if reference is None:
            return []
        bindings = self.runner.bindings
        body = "\n".join(
            bind_template_text(row, bindings) for row in reference.strip().splitlines()
        )
        document = render_document(self.name, body, self.specs, normalizers)
        try:
            parsed = parse_document(document, MonitorEnforcer(self.runner.probes))
        except (ProfileSyntaxError, ValueError) as exc:
            return [("reference manifest", f"does not parse: {exc}")]
        inferred = {
            (line.selector_arg, line.selector_value, *line.key): line for line in lines
        }
        unneeded = {line.key: line for line in dropped}
        verdicts: list[tuple[str, str]] = []
        matched: set[tuple[Any, ...]] = set()
        for rule in parsed.tools[self.name].rules:
            key = (
                rule.selector_arg,
                rule.selector_value,
                rule.class_name,
                rule.operation,
                rule.pattern,
            )
            prefix = (
                f"map {rule.selector_arg}={rule.selector_value} "
                if rule.selector_arg
                else ""
            )
            text = (
                f"{prefix}{rule.class_name} {rule.operation} "
                f"{abstract(rule.pattern, bindings)} {rule.requirement.value}"
            )
            line = inferred.get(key)
            if line is not None:
                matched.add(key)
                if line.requirement == rule.requirement.value:
                    verdicts.append((text, "confirmed by experiment"))
                elif rule.requirement.value == "need":
                    verdicts.append(
                        (
                            text,
                            "stronger than needed: the tool tolerates denial (`want`)",
                        )
                    )
                else:
                    verdicts.append(
                        (
                            text,
                            "too weak: the call fails without it, so it must be `need`",
                        )
                    )
                continue
            core = (rule.class_name, rule.operation, rule.pattern)
            if core in unneeded:
                verdicts.append(
                    (text, "overprivileged: performed, but denying it changes nothing")
                )
            elif static.sites_for(rule.class_name, rule.operation):
                verdicts.append(
                    (text, "unverified: possible in the source, never observed")
                )
            else:
                verdicts.append(
                    (
                        text,
                        "overprivileged: never performed and not found in the source",
                    )
                )
        for key, line in inferred.items():
            if key not in matched:
                verdicts.append(
                    (
                        abstract(line.describe(), bindings),
                        "missing from the reference: the tool needs it",
                    )
                )
        if not parsed.tools[self.name].rules and not inferred:
            verdicts.append(
                (
                    "(no resource lines)",
                    "confirmed: the tool performs no resource operation",
                )
            )
        declared = parsed.tools[self.name].returns
        verdicts.append(
            (
                f"returns {declared}",
                "confirmed by experiment"
                if declared == returns
                else f"differs: evidence says `{returns}` ({returns_reason})",
            )
        )
        return verdicts


def bind_template_text(row: str, bindings: Mapping[str, str]) -> str:
    """Expand `${name}` environment placeholders in one reference manifest row."""
    result = row
    for name, value in bindings.items():
        result = result.replace("${" + name + "}", value)
    return result


def infer(
    case: ToolCase,
    *,
    options: InferenceOptions | None = None,
    runner: Runner | None = None,
) -> InferenceReport:
    """Infer a least-privilege manifest for one tool case.

    Pass a `runner` to keep its environment alive afterwards, for example to
    enforce the inferred manifest against the same files. Otherwise the
    environment is created and destroyed here.
    """
    owned = runner is None
    active = runner or Runner(case)
    try:
        return _Inference(case, active, options or InferenceOptions()).run()
    finally:
        if owned:
            active.close()


__all__ = (
    "ExactnessRow",
    "InferenceOptions",
    "InferenceReport",
    "NormalizerChoice",
    "find_descriptor",
    "infer",
)
