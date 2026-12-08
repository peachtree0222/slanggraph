"""Command line: run inference on the demonstration cases and summarize it.

The summary table is the evaluation this project reports. Each row compares
the inferred manifest with two simpler ways of producing one:

- *observed* is what a tracing-only approach would request: every operation
  the tool performed, each as a required line;
- *static* is the number of resource operations visible in the source.

It then says how the manifest held up: whether every benign call would be
granted exactly what it touches, whether hostile variants escaped the
predicted grant and were refused at runtime, and how the result compares with
a hand-written manifest when one exists.

`--compare-snapshots` measures the two shortcuts the engine takes when it
repeats experiments: restoring the environment from an in-memory image
instead of rebuilding it, and answering an experiment that exactly repeats an
earlier one from its recorded result. It runs every case with and without
them and fails unless both ways produce the same evidence.
"""

from __future__ import annotations

import argparse
import codecs
import json
import locale
import os
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .demo.cases import CASES
from .engine import InferenceOptions, InferenceReport, infer
from .environment import ResetCounts, snapshot_rewind
from .monitor import Mode, MonitorSession, activate
from .report import comparable_evidence, render, to_json, write_artifacts
from .runner import Runner, scoped_invoke


def _reference_summary(report: InferenceReport) -> str:
    if not report.reference_audit:
        return "-"
    kinds = Counter()
    for _, verdict in report.reference_audit:
        kinds[verdict.split(":")[0].split(" by ")[0]] += 1
    if set(kinds) == {"confirmed"}:
        return "identical to hand-written"
    return ", ".join(f"{count} {name}" for name, count in sorted(kinds.items()))


def summary_table(reports: Sequence[InferenceReport]) -> str:
    """Render one evaluation row per case."""
    header = (
        "case",
        "examples",
        "runs",
        "ms",
        "static",
        "observed",
        "need",
        "want",
        "excluded",
        "exact calls",
        "escapes (refused)",
        "gaps",
        "vs hand-written manifest",
    )
    rows = [header]
    for report in reports:
        provided = len(report.analyses) - len(report.synthesized)
        examples = str(provided) + (
            f"+{len(report.synthesized)}" if report.synthesized else ""
        )
        counts = report.counts()
        exact = sum(row.exact for row in report.exactness)
        escapes = report.escapes
        refused = sum(bool(case.contained) for case in escapes)
        rows.append(
            (
                report.case,
                examples,
                str(report.runs),
                f"{report.seconds * 1000:.0f}",
                str(len(report.static.sites)),
                str(len(report.lines) + len(report.dropped)),
                str(counts["need"]),
                str(counts["want"]),
                str(counts["dropped"]),
                f"{exact}/{len(report.exactness)}" if report.exactness else "-",
                f"{len(escapes)} ({refused})" if escapes else "0",
                str(counts["gaps"]),
                _reference_summary(report),
            )
        )
    return _table(rows)


def _table(rows: Sequence[Sequence[str]]) -> str:
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    lines = []
    for position, row in enumerate(rows):
        lines.append(
            "  ".join(
                cell.ljust(width) for cell, width in zip(row, widths, strict=True)
            )
        )
        if position == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class SnapshotMeasurement:
    """One case inferred without and with the snapshot shortcuts."""

    case: str
    runs: int
    reused: int
    plain_resets: ResetCounts | None
    snapshot_resets: ResetCounts | None
    plain_seconds: float
    snapshot_seconds: float
    same_evidence: bool

    @property
    def executed(self) -> int:
        return self.runs - self.reused


def _infer_counting(
    name: str, options: InferenceOptions
) -> tuple[InferenceReport, ResetCounts | None]:
    case = CASES[name]()
    runner = Runner(case)
    try:
        report = infer(case, options=options, runner=runner)
        counts = getattr(runner.environment, "resets", None)
        return report, counts if isinstance(counts, ResetCounts) else None
    finally:
        runner.close()


def measure_snapshots(
    name: str, options: InferenceOptions, repeats: int = 3
) -> SnapshotMeasurement:
    """Infer one case both ways and check that the evidence is identical.

    Time is the best of `repeats` attempts each way; everything else is the
    same on every attempt, which is itself checked.
    """
    plain_options = replace(options, reuse_identical_runs=False)
    snapshot_options = replace(options, reuse_identical_runs=True)
    evidence: set[str] = set()
    plain_seconds = snapshot_seconds = float("inf")
    for _ in range(max(1, repeats)):
        with snapshot_rewind(False):
            plain, plain_resets = _infer_counting(name, plain_options)
        with snapshot_rewind(True):
            fast, fast_resets = _infer_counting(name, snapshot_options)
        evidence.update((comparable_evidence(plain), comparable_evidence(fast)))
        plain_seconds = min(plain_seconds, plain.seconds)
        snapshot_seconds = min(snapshot_seconds, fast.seconds)
    return SnapshotMeasurement(
        case=name,
        runs=fast.runs,
        reused=fast.reused_runs,
        plain_resets=plain_resets,
        snapshot_resets=fast_resets,
        plain_seconds=plain_seconds,
        snapshot_seconds=snapshot_seconds,
        same_evidence=len(evidence) == 1 and plain.runs == fast.runs,
    )


def snapshot_table(measurements: Sequence[SnapshotMeasurement]) -> str:
    """Render what the snapshot shortcuts saved, one row per case."""

    def resets(counts: ResetCounts | None, rebuilt: bool) -> str:
        if counts is None:
            return "-"
        if rebuilt:
            return str(counts.built)
        return f"{counts.built} / {counts.repaired} / {counts.rewritten}"

    rows: list[tuple[str, ...]] = [
        (
            "case",
            "runs",
            "executed",
            "reused",
            "rebuilds before",
            "built / repaired / rewritten",
            "ms before",
            "ms after",
            "same evidence",
        )
    ]
    for item in measurements:
        rows.append(
            (
                item.case,
                str(item.runs),
                str(item.executed),
                str(item.reused),
                resets(item.plain_resets, True),
                resets(item.snapshot_resets, False),
                f"{item.plain_seconds * 1000:.0f}",
                f"{item.snapshot_seconds * 1000:.0f}",
                "yes" if item.same_evidence else "NO",
            )
        )
    before = sum(item.plain_seconds for item in measurements)
    after = sum(item.snapshot_seconds for item in measurements)
    rows.append(
        (
            "total",
            str(sum(item.runs for item in measurements)),
            str(sum(item.executed for item in measurements)),
            str(sum(item.reused for item in measurements)),
            "",
            "",
            f"{before * 1000:.0f}",
            f"{after * 1000:.0f}",
            "yes" if all(item.same_evidence for item in measurements) else "NO",
        )
    )
    return _table(rows)


def measure_overhead(case_name: str, iterations: int) -> dict[str, float]:
    """Time one benign call with and without the enforcing monitor."""
    case = CASES[case_name]()
    runner = Runner(case)
    try:
        report = infer(
            case, runner=runner, options=InferenceOptions(check_fidelity=False)
        )
        example = case.examples[0]
        arguments = example.bound(runner.bindings)
        kept = next(
            analysis.kept
            for analysis in report.analyses
            if analysis.example.name == example.name
        )

        class _Idle:
            def __enter__(self) -> None:
                return None

            def __exit__(self, *_: object) -> None:
                return None

        def timed(enter: object) -> list[float]:
            samples = []
            for _ in range(iterations):
                runner.environment.reset()
                started = time.perf_counter()
                scoped_invoke(runner.tool, arguments, enter)  # type: ignore[arg-type]
                samples.append(time.perf_counter() - started)
            return samples

        timed(_Idle)  # warm up imports and caches
        plain = timed(_Idle)
        enforced = timed(
            lambda: activate(
                MonitorSession(runner.probes, mode=Mode.ENFORCE, allowed=kept)
            )
        )
    finally:
        runner.close()
    plain_us = statistics.median(plain) * 1e6
    enforced_us = statistics.median(enforced) * 1e6
    return {
        "iterations": float(iterations),
        "unmonitored_median_us": round(plain_us, 1),
        "enforced_median_us": round(enforced_us, 1),
        "added_us": round(enforced_us - plain_us, 1),
    }


def _output_is_closed() -> bool:
    try:
        sys.stdout.write("\n")
        sys.stdout.flush()
    except (BrokenPipeError, ValueError):
        return True
    return False


def guarded(body: Callable[[], int | None]) -> int:
    """Run a script body and end quietly if its output pipe is closed early.

    `script | head` closes the pipe as soon as it has enough lines. The write
    that follows fails with `BrokenPipeError`, which is not a fault of the
    script, so it ends with status 1 and no traceback, as command-line tools
    conventionally do. Any other failure propagates unchanged.
    """
    try:
        code = body()
        sys.stdout.flush()
    except BrokenPipeError:
        if not _output_is_closed():
            raise
        # The interpreter flushes once more at exit. Sending that to the null
        # device keeps it from reporting the same closed pipe again.
        try:
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        except (AttributeError, OSError, ValueError):
            pass
        return 1
    return int(code or 0)


def require_utf8() -> None:
    """Re-run the current script under Python's UTF-8 mode if the locale needs it.

    The framework decodes the Cedar CLI's output with the locale encoding and
    Cedar prints non-ASCII symbols, so in any other locale every authorization
    fails inside the framework before a script's own code is reached.
    """
    encoding = locale.getpreferredencoding(False)
    if sys.flags.utf8_mode or codecs.lookup(encoding).name == "utf-8":
        return
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line; see `guarded` for the closed-pipe behavior."""
    return guarded(lambda: _main(argv))


def _main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="policy_inference",
        description="Infer least-privilege manifests for the demonstration tools.",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=sorted(CASES),
        help="case to run (repeatable); default is every case",
    )
    parser.add_argument(
        "--artifacts", type=Path, help="write manifests and evidence here"
    )
    parser.add_argument(
        "--summary", action="store_true", help="print only the summary table"
    )
    parser.add_argument("--json", action="store_true", help="print evidence as JSON")
    parser.add_argument(
        "--no-fidelity", action="store_true", help="skip the adversarial variants"
    )
    parser.add_argument(
        "--overhead",
        type=int,
        metavar="N",
        help="also time N calls per case with and without the enforcing monitor",
    )
    parser.add_argument(
        "--no-snapshots",
        action="store_true",
        help="rebuild the environment before every run and never reuse a result",
    )
    parser.add_argument(
        "--compare-snapshots",
        action="store_true",
        help="run each case with and without the snapshot shortcuts and "
        "check that the evidence is identical",
    )
    args = parser.parse_args(argv)
    names = args.case or list(CASES)
    options = InferenceOptions(
        check_fidelity=not args.no_fidelity,
        reuse_identical_runs=not args.no_snapshots,
    )
    if args.compare_snapshots:
        measurements = [measure_snapshots(name, options) for name in names]
        print(snapshot_table(measurements))
        if not all(item.same_evidence for item in measurements):
            print("the snapshot shortcuts changed the evidence", file=sys.stderr)
            return 1
        print("Both ways produced identical evidence for every case.")
        return 0
    with snapshot_rewind(not args.no_snapshots):
        return _report(args, names, options)


def _report(
    args: argparse.Namespace, names: Sequence[str], options: InferenceOptions
) -> int:
    reports = []
    for name in names:
        report = infer(CASES[name](), options=options)
        reports.append(report)
        if args.artifacts is not None:
            write_artifacts(report, args.artifacts / name)
        if args.json:
            continue
        if not args.summary:
            print(render(report))
    if args.json:
        json.dump(
            [to_json(report) for report in reports],
            sys.stdout,
            indent=2,
            sort_keys=True,
        )
        sys.stdout.write("\n")
        return 0
    print(summary_table(reports))
    if args.artifacts is not None:
        print(f"artifacts written under {args.artifacts}")
    if args.overhead:
        print("Runtime monitor overhead per call (median)")
        for name in names:
            numbers = measure_overhead(name, args.overhead)
            print(
                f"  {name:16s} unmonitored {numbers['unmonitored_median_us']:8.1f} us   "
                f"enforced {numbers['enforced_median_us']:8.1f} us   "
                f"added {numbers['added_us']:7.1f} us"
            )
    return 0
