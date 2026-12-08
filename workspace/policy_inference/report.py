"""Human-readable and machine-readable views of an inference result."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .authority import GUARD_REASONS
from .engine import InferenceReport, corroborated
from .manifest_tools import abstract
from .model import InferredLine, ResourceOp

_SEVERITY_ORDER = {"high": 0, "review": 1, "info": 2}


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _one_line(text: str, limit: int = 110) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _evidence_rows(
    line: InferredLine, total: int, bindings: Mapping[str, str]
) -> list[str]:
    evidence = line.evidence
    observed = len(evidence.observed_in)
    parts = []
    # A guard is required for another reason than an ordinary `need` line:
    # refusing it does not stop the call, it stops the tool restraining itself.
    guard = bool(evidence.reasons) and all(
        reason.startswith(GUARD_REASONS) for reason in evidence.reasons
    )
    for label, names in (
        (
            "the tool is unrestrained without it"
            if guard
            else "call failed or lost its effect",
            evidence.necessary_in,
        ),
        ("result changed", evidence.optional_in),
        ("nothing changed", evidence.incidental_in),
        ("inconclusive", evidence.inconclusive_in),
    ):
        if names:
            parts.append(f"{label} in {len(names)}/{observed}")
    rows = [f"denied in {_plural(observed, 'run')}: " + ", ".join(parts)]
    if evidence.reasons:
        rows.append("e.g. " + _one_line(abstract(evidence.reasons[0], bindings)))
    where = [site.location for site in evidence.static_sites[:2]]
    source = "source " + ", ".join(where) if where else "not located in source"
    tolerated = any(site.tolerated for site in evidence.static_sites)
    if tolerated:
        source += " (inside try/except)"
    binding = {
        "canary": "argument binding proven by marked run",
        "argument": "argument binding by equality (marked run was rejected)",
        "alignment": "argument binding by comparing examples",
        "literal": "fixed resource",
    }[evidence.attribution]
    if evidence.attribution in {"argument", "alignment"} and corroborated(line):
        binding += ", confirmed by dataflow in source"
    declared = "; declared in descriptor" if evidence.declared else ""
    rows.append(f"{source}; {binding}{declared}")
    if observed < total and line.selector_arg is None:
        rows.append(f"seen in {observed} of {total} examples")
    rows.append(f"confidence {line.confidence}: {line.confidence_reason}")
    return rows


def render(report: InferenceReport) -> str:
    """Render the review a human reads before accepting a manifest."""
    bindings = report.bindings
    total = len(report.analyses)
    out: list[str] = []
    counts = report.counts()
    out.append(f"== {report.case} (tool `{report.tool}`) ==")
    provided = total - len(report.synthesized)
    out.append(
        f"{_plural(provided, 'example')}"
        + (f" + {len(report.synthesized)} synthesized" if report.synthesized else "")
        + f", {_plural(len(report.negatives), 'malformed input')}, "
        f"{report.runs} monitored runs in {report.seconds:.2f}s"
        + (
            f" ({report.reused_runs} answered from an identical earlier run)"
            if report.reused_runs
            else ""
        )
    )
    out.append("")
    out.append("Inferred manifest")
    if not report.lines:
        blind = any(
            finding.kind == "unobserved_behavior" for finding in report.findings
        )
        out.append(
            "  (no resource lines observed, but part of the tool's work was not "
            "observable; see review items)"
            if blind
            else "  (no resource lines: the tool needs no protected resource)"
        )
    for line in report.lines:
        prefix = (
            f"map {line.selector_arg}={line.selector_value}  "
            if line.selector_arg is not None
            else ""
        )
        out.append(
            f"  {line.requirement:4s} {prefix}{line.class_name} {line.operation} "
            f"{abstract(line.template, bindings)}"
        )
        out.extend(f"         {row}" for row in _evidence_rows(line, total, bindings))
    out.append(f"  returns {report.returns}  ({report.returns_reason})")
    if report.dropped:
        out.append("")
        out.append("Performed but not needed (excluded, refused at runtime)")
        for line in report.dropped:
            out.append(
                f"  drop {line.class_name} {line.operation} "
                f"{abstract(line.template, bindings)}"
            )
            out.extend(
                f"         {row}" for row in _evidence_rows(line, total, bindings)[:3]
            )
    if report.transports:
        out.append("")
        out.append("Carriers (reachable only while an operation they carry is granted)")
        out.extend(f"  {item}" for item in report.transports)
    if report.normalizers:
        out.append("")
        out.append("Normalizer selection")
        for choice in report.normalizers:
            out.append(f"  {choice.class_name}: {choice.chosen}")
            for name, reason in choice.rejected.items():
                out.append(f"         not {name}: {reason}")
    if report.exactness:
        exact = sum(row.exact for row in report.exactness)
        out.append("")
        out.append(
            f"Per-call exactness: {exact}/{len(report.exactness)} benign calls would be "
            "granted only operations they perform, with nothing they need missing"
        )
        for row in report.exactness:
            if row.exact:
                continue
            detail = row.rejected or ", ".join(
                [
                    *(f"extra {abstract(str(op), bindings)}" for op in row.excess),
                    *(f"missing {abstract(str(op), bindings)}" for op in row.missing),
                ]
            )
            out.append(f"  {row.example}: {detail}")
    if report.fidelity:
        verdicts = Counter(case.verdict for case in report.fidelity)
        summary = ", ".join(
            f"{count} {name}" for name, count in sorted(verdicts.items())
        )
        out.append("")
        out.append(
            f"Adversarial fidelity: {_plural(len(report.fidelity), 'variant')} ({summary})"
        )
        grouped: dict[tuple[str, str, str], list[Any]] = {}
        for case in report.fidelity:
            grouped.setdefault((case.verdict, case.argument, case.mutation), []).append(
                case
            )
        for (verdict, argument, mutation), cases in grouped.items():
            sample = cases[0]
            extra = ""
            if sample.escaped:
                extra = " -> " + abstract(str(sample.escaped[0]), bindings)
                extra += (
                    " [refused at runtime]"
                    if all(case.contained for case in cases)
                    else " [NOT CONTAINED]"
                )
            times = f" x{len(cases)}" if len(cases) > 1 else ""
            detail = (
                f": {_one_line(abstract(sample.detail, bindings), 90)}"
                if sample.detail
                else ""
            )
            out.append(f"  {verdict:25s} {argument}/{mutation}{times}{detail}{extra}")
    if report.authority:
        out.append("")
        out.extend(_authority_rows(report))
    if report.negatives:
        out.append("")
        out.append("Malformed inputs")
        for name, error, operations in report.negatives:
            state = (
                "no resource touched"
                if not operations
                else f"{operations} operation(s)!"
            )
            out.append(f"  {name}: {_one_line(error, 80)} ({state})")
    if report.gaps:
        out.append("")
        out.append("Coverage gaps (possible in the source, no evidence either way)")
        out.extend(f"  - {gap}" for gap in report.gaps)
    if report.findings:
        out.append("")
        out.append("Review items")
        ordered = sorted(
            report.findings, key=lambda item: _SEVERITY_ORDER.get(item.severity, 9)
        )
        for finding in ordered:
            out.append(f"  [{finding.severity}] {finding.kind}: {finding.message}")
    if report.reference_audit:
        out.append("")
        out.append("Audit of the hand-written manifest")
        for text, verdict in report.reference_audit:
            out.append(f"  {text}")
            out.append(f"         {verdict}")
    out.append("")
    out.append(
        f"Summary: {counts['need']} need, {counts['want']} want, "
        f"{counts['dropped']} excluded, {_plural(counts['gaps'], 'coverage gap')}, "
        f"{counts['escapes']} escape witness" + ("" if counts["escapes"] == 1 else "es")
    )
    return "\n".join(out) + "\n"


def _authority_rows(report: InferenceReport) -> list[str]:
    """Summarize what the tool does when part of its authority is taken away."""
    bindings = report.bindings
    explored = sum(item.explored for item in report.authority)
    refused = sum(item.refused for item in report.authority)
    rows = [
        "Reduced authority: "
        f"{_plural(explored, 'set')} of refusals over "
        f"{_plural(len(report.authority), 'call')}"
        + (f" ({refused} of them refused by the tool itself)" if refused else "")
        + (
            ""
            if all(item.exhaustive for item in report.authority)
            else ", not exhaustive"
        )
    ]
    for item in report.authority:
        for violation in item.violations:
            rows.append(
                f"  {violation.kind:9s} {item.example}: "
                + _one_line(abstract(violation.describe(), bindings), 220)
            )
    seen: set[str] = set()
    strength = {"refusal": 0, "effect": 1, "content": 2}
    for guard in sorted(report.guards, key=lambda item: strength[item.evidence]):
        text = abstract(str(guard.op), bindings)
        if text in seen:
            continue
        seen.add(text)
        how = {
            "refusal": "a call the tool refuses went through without it",
            "effect": "the tool did something new without it",
            "content": "the tool acts on its content yet goes ahead without it",
        }[guard.evidence]
        rows.append(f"  guard     {text}  ({how}; kept as need)")
    for item in report.authority:
        if len(item.sufficient) > 1:
            options = " | ".join(
                "{" + ", ".join(abstract(str(op), bindings) for op in grant) + "}"
                for grant in item.sufficient
            )
            rows.append(f"  choice    {item.example}: any of {options} is enough")
    if len(rows) == 1:
        rows.append("  with less authority the tool never did more")
    if report.grant_checks:
        grants = sum(check.grants for check in report.grant_checks)
        failed = [
            violation for check in report.grant_checks for violation in check.violations
        ]
        rejected = sum(bool(check.rejected) for check in report.grant_checks)
        rows.append(
            f"  {_plural(grants, 'grant')} this manifest allows "
            + ("was" if grants == 1 else "were")
            + " enforced"
            + (f", {rejected} call(s) are refused before any grant" if rejected else "")
            + (
                ": none makes the tool do more than it does unrestricted"
                if not failed
                else f": {len(failed)} DO make the tool do more"
            )
        )
        for violation in failed:
            rows.append(
                f"  NOT MONOTONE {violation.example}: "
                + _one_line(abstract(violation.describe(), bindings), 220)
            )
    return rows


def _plain(value: Any) -> Any:
    if isinstance(value, ResourceOp):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _plain(item) for key, item in asdict(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_plain(item) for item in value]
    return value


def to_json(report: InferenceReport) -> dict[str, Any]:
    """Return the complete evidence in a form another tool can audit."""

    def line(item: InferredLine, requirement: str | None = None) -> dict[str, Any]:
        return {
            "line": item.describe() if requirement is None else None,
            "class": item.class_name,
            "operation": item.operation,
            "pattern": item.template,
            "requirement": requirement or item.requirement,
            "selector": (
                {"argument": item.selector_arg, "value": item.selector_value}
                if item.selector_arg is not None
                else None
            ),
            "confidence": item.confidence,
            "confidence_reason": item.confidence_reason,
            "evidence": _plain(item.evidence) | {"level": item.evidence.level},
        }

    return {
        "case": report.case,
        "tool": report.tool,
        "summary": report.counts(),
        "returns": {"class": report.returns, "reason": report.returns_reason},
        "lines": [line(item) for item in report.lines],
        "excluded": [line(item, "excluded") for item in report.dropped],
        "classes": {
            spec.name: {
                "operations": list(spec.operations),
                "object": spec.object_kind,
                "normalizer": report.class_normalizers.get(spec.name, spec.normalizer),
            }
            for spec in report.used_specs()
        },
        "normalizer_selection": _plain(report.normalizers),
        "exactness": _plain(report.exactness),
        "fidelity": _plain(report.fidelity),
        "coverage_gaps": list(report.gaps),
        "findings": _plain(report.findings),
        "reference_audit": [
            {"line": text, "verdict": verdict}
            for text, verdict in report.reference_audit
        ],
        "examples": [
            {
                "name": analysis.example.name,
                "synthesized": analysis.example.synthesized,
                "deterministic": analysis.stable,
                "inferred_grant_reproduces_outcome": analysis.minimal_reproduces,
                "completes_on_need_lines_alone": analysis.need_only_completes,
                "experiments": _plain(analysis.records),
            }
            for analysis in report.analyses
        ],
        "failed_examples": [
            {"name": name, "error": error} for name, error in report.failed_examples
        ],
        "refusals": [
            {"name": name, "outcome": outcome} for name, outcome in report.refusals
        ],
        "reduced_authority": _plain(report.authority),
        "grant_checks": _plain(report.grant_checks),
        "malformed_inputs": [
            {"name": name, "outcome": error, "operations": operations}
            for name, error, operations in report.negatives
        ],
        "static": {
            "functions": list(report.static.functions),
            "sites": _plain(report.static.sites),
            "argument_literals": _plain(report.static.literals),
            "dynamic_features": list(report.static.dynamic_features),
        },
        "carriers": list(report.transports),
        "interpreter_baseline_operations": report.baseline_reads,
        "environment_bindings": dict(report.bindings),
        "cost": {
            "runs": report.runs,
            "reused_runs": report.reused_runs,
            "seconds": round(report.seconds, 3),
        },
    }


def comparable_evidence(report: InferenceReport) -> str:
    """Return the evidence without what legitimately differs between two runs.

    Each run builds its world in a new temporary directory and takes a
    different amount of time. With those two things removed, two inference
    runs of the same tool reached the same conclusions from the same
    experiments exactly when this text is equal.
    """
    evidence = to_json(report)
    del evidence["cost"], evidence["environment_bindings"]
    text = json.dumps(evidence, indent=2, sort_keys=True)
    return abstract(text, report.bindings)


def write_artifacts(
    report: InferenceReport,
    directory: str | Path,
    bindings: Mapping[str, str] | None = None,
) -> list[Path]:
    """Write every artifact a reviewer can inspect independently."""
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    files = {
        "manifest.slp": report.document(bindings),
        "manifest_body.slp": report.manifest_body(bindings),
        "owner_ceiling.cedar": report.owner_ceiling(bindings),
        "suggested_policy.cedar": report.suggested_policy(),
        "evidence.json": json.dumps(to_json(report), indent=2, sort_keys=True) + "\n",
        "report.txt": render(report),
    }
    written = []
    for name, content in files.items():
        path = target / name
        path.write_text(content, encoding="utf-8")
        written.append(path)
    return written
