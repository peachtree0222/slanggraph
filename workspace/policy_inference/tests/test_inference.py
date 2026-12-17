"""Inference on small purpose-built tools, one behavior per test."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool
from policy_inference import (
    DirectoryEnvironment,
    Environment,
    Example,
    InferenceReport,
    ToolCase,
    infer,
)
from policy_inference.environment import private_directory
from policy_inference.manifest_tools import abstract
from policy_inference.runner import describe_error


def run(
    files: Mapping[str, str],
    build: Callable[[Environment], Any],
    examples: Sequence[Example],
    **options: Any,
) -> InferenceReport:
    case = ToolCase(
        name="case",
        environment=lambda: DirectoryEnvironment(dict(files)),
        build=build,
        examples=examples,
        **options,
    )
    return infer(case)


def rows(report: InferenceReport) -> list[str]:
    return [abstract(line.describe(), report.bindings) for line in report.lines]


def kinds(report: InferenceReport) -> set[str]:
    return {finding.kind for finding in report.findings}


def test_need_want_and_incidental_are_separated() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def brief(key: str) -> dict[str, str]:
            """Read a record, optional notes, and log the access."""
            record = (root / "records" / f"{key}.txt").read_text()
            try:
                notes = (root / "notes" / f"{key}.txt").read_text()
            except OSError:
                notes = ""
            try:
                with open(root / "access.log", "a") as log:
                    log.write(key)
            except OSError:
                pass
            return {"record": record, "notes": notes}

        return brief

    report = run(
        {
            "records/a.txt": "A",
            "records/b.txt": "B",
            "notes/a.txt": "na",
            "notes/b.txt": "nb",
            "access.log": "",
        },
        build,
        [Example("a", {"key": "a"}), Example("b", {"key": "b"})],
    )
    assert rows(report) == [
        "fs read ${root}/records/@{key}.txt need",
        "fs read ${root}/notes/@{key}.txt want",
    ]
    assert [abstract(line.template, report.bindings) for line in report.dropped] == [
        "${root}/access.log"
    ]
    assert "undeclared_side_effect" in kinds(report)
    assert all(row.exact for row in report.exactness)
    assert all(analysis.minimal_reproduces for analysis in report.analyses)
    assert all(analysis.need_only_completes for analysis in report.analyses)


def test_attribution_ignores_the_random_environment_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Argument text that also occurs in the sandbox path must not confuse binding."""

    def fixed_directory(prefix: str = "", dir: str | None = None) -> str:
        # Honor the parent the engine chose, so the name is the only oddity.
        target = Path(dir or tmp_path) / f"x-a-b-notes-a-{os.getpid()}"
        target.mkdir()
        return os.fspath(target)

    monkeypatch.setattr(
        "policy_inference.environment.tempfile.mkdtemp", fixed_directory
    )

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def brief(key: str) -> str:
            """Read a record and its optional notes."""
            record = (root / "records" / f"{key}.txt").read_text()
            try:
                return record + (root / "notes" / f"{key}.txt").read_text()
            except OSError:
                return record

        return brief

    report = run(
        {
            "records/a.txt": "A",
            "records/b.txt": "B",
            "notes/a.txt": "n",
            "notes/b.txt": "m",
        },
        build,
        [Example("a", {"key": "a"}), Example("b", {"key": "b"})],
    )
    assert rows(report) == [
        "fs read ${root}/records/@{key}.txt need",
        "fs read ${root}/notes/@{key}.txt want",
    ]
    assert report.lines[1].evidence.attribution == "alignment"


def test_requested_effect_makes_a_swallowed_write_required() -> None:
    """A tool that hides the failure still needs the write the caller asked for."""

    def build(_environment: Environment) -> Any:
        @tool
        def save_note(path: str, text: str) -> str:
            """Save a note and never raise."""
            try:
                Path(path).write_text(text)
            except OSError:
                pass
            return "ok"

        return save_note

    report = run(
        {"notes/.keep": ""},
        build,
        [
            Example("one", {"path": "${root}/notes/one.txt", "text": "1"}),
            Example("two", {"path": "${root}/notes/two.txt", "text": "2"}),
        ],
    )
    assert rows(report) == ["fs write @{path} need"]
    assert "requested effect lost" in report.lines[0].evidence.reasons[0]
    assert report.class_normalizers["fs"] == "fs.canonical", (
        "the strict normalizer cannot name a file that does not exist yet"
    )


def test_alternative_paths_are_found_by_the_joint_check() -> None:
    """Either of two sources suffices, so no single denial breaks the call."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def rate(currency: str) -> float:
            """Look up a rate, preferring the cache."""
            try:
                rates = json.loads((root / "cache.json").read_text())
            except OSError:
                rates = json.loads((root / "source.json").read_text())
            return rates[currency]

        return rate

    report = run(
        {"cache.json": '{"usd": 1.0}', "source.json": '{"usd": 1.0}'},
        build,
        [Example("usd", {"currency": "usd"})],
    )
    assert rows(report) == ["fs read ${root}/cache.json need"]
    assert "alternative path" in report.lines[0].evidence.reasons[0]
    assert "fallback_path" in kinds(report)
    assert len(report.gaps) == 1 and "fs read" in report.gaps[0], (
        "the fallback read is in the source but no benign run performed it"
    )


def test_operations_selected_by_an_argument_become_a_closed_map() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def archive(name: str, mode: str) -> str:
            """Copy or delete a document."""
            source = root / "docs" / name
            if mode == "copy":
                shutil.copyfile(source, root / "archive" / name)
                return "copied"
            if mode == "delete":
                source.unlink()
                return "deleted"
            raise ValueError("unknown mode")

        return archive

    report = run(
        {"docs/x.txt": "x", "docs/y.txt": "y", "archive/.keep": ""},
        build,
        [
            Example("copy-x", {"name": "x.txt", "mode": "copy"}),
            Example("copy-y", {"name": "y.txt", "mode": "copy"}),
            Example("delete-x", {"name": "x.txt", "mode": "delete"}),
        ],
    )
    assert rows(report) == [
        "map mode=copy fs read ${root}/docs/@{name} need",
        "map mode=copy fs write ${root}/archive/@{name} need",
        "map mode=delete fs delete ${root}/docs/@{name} need",
    ]
    rejected = [case for case in report.fidelity if case.argument == "mode"]
    assert rejected and all(
        case.verdict == "rejected-before-dispatch" for case in rejected
    ), "a value outside the closed map never reaches the tool"


def test_unvisited_branch_is_a_gap_not_a_grant() -> None:
    """Authority nobody exercised is reported, never silently requested."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def read_or_purge(name: str, purge: bool = False) -> str:
            """Read a document, or delete it when asked."""
            if purge:
                (root / name).unlink()
                return "purged"
            return (root / name).read_text()

        return read_or_purge

    report = run({"a.txt": "A", "b.txt": "B"}, build, [Example("a", {"name": "a.txt"})])
    assert rows(report) == ["fs read ${root}/@{name} need"]
    assert len(report.gaps) == 1
    assert "fs delete" in report.gaps[0] and "purge" in report.gaps[0]


def test_nondeterministic_results_are_not_over_interpreted() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def stamp(label: str) -> str:
            """Label with a clock reading and an optional prefix."""
            try:
                prefix = (root / "prefix.txt").read_text()
            except OSError:
                prefix = ""
            return f"{prefix}{label}@{time.perf_counter_ns()}"

        return stamp

    report = run({"prefix.txt": "p-"}, build, [Example("a", {"label": "a"})])
    (line,) = report.lines
    assert line.requirement == "want"
    assert line.evidence.inconclusive_in == ["a"]
    assert line.confidence != "high"
    assert (
        report.returns == "sensitive" and "not deterministic" in report.returns_reason
    )
    assert "experiment_note" in kinds(report)


def test_unobservable_work_is_reported_loudly() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def threaded(name: str) -> str:
            """Read a file from a worker thread."""
            box: list[str] = []

            def work() -> None:
                try:
                    box.append((root / name).read_text())
                except OSError:
                    box.append("")

            worker = threading.Thread(target=work)
            worker.start()
            worker.join()
            return box[0]

        return threaded

    report = run({"t.txt": "threaded"}, build, [Example("t", {"name": "t.txt"})])
    assert report.lines == []
    high = [finding for finding in report.findings if finding.severity == "high"]
    assert any(finding.kind == "unobserved_behavior" for finding in high)
    assert not report.analyses[0].minimal_reproduces


def test_malformed_input_that_reaches_a_resource_is_flagged() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def late_check(name: str) -> str:
            """Validate only after reading."""
            text = (root / "data.txt").read_text()
            if not name.isalpha():
                raise ValueError("bad name")
            return text + name

        return late_check

    report = run(
        {"data.txt": "d"},
        build,
        [Example("ok", {"name": "abc"})],
        negatives=[Example("digits", {"name": "123"})],
    )
    assert report.negatives == [("digits", "ValueError: bad name", 1)]
    assert "malformed_input_not_refused" in kinds(report)


def test_identity_that_cannot_be_written_is_withheld() -> None:
    """A resource name with a space cannot be one manifest token; fail closed."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def banner() -> str:
            """Read a fixed file."""
            return (root / "my banner.txt").read_text()

        return banner

    report = run({"my banner.txt": "hi"}, build, [Example("b", {})])
    assert report.lines == []
    assert "inexpressible_pattern" in kinds(report)


def test_two_arguments_joined_into_one_identity() -> None:
    def build(_environment: Environment) -> Any:
        @tool
        def read_in(directory: str, name: str) -> str:
            """Read a named file in a directory."""
            return (Path(directory) / name).read_text()

        return read_in

    report = run(
        {"d/a.txt": "A", "d/b.txt": "B"},
        build,
        [
            Example("a", {"directory": "${root}/d", "name": "a.txt"}),
            Example("b", {"directory": "${root}/d", "name": "b.txt"}),
        ],
    )
    assert rows(report) == ["fs read @{directory}/@{name} need"]
    assert report.lines[0].evidence.attribution == "canary"


def test_failed_examples_contribute_nothing() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def read(name: str) -> str:
            """Read a document."""
            return (root / name).read_text()

        return read

    report = run({}, build, [Example("missing", {"name": "nope.txt"})])
    assert report.lines == [] and report.analyses == []
    assert report.failed_examples[0][0] == "missing"
    assert "example_failed" in kinds(report)
    assert len(report.gaps) == 1, "the read is still visible in the source"


def test_inference_is_deterministic() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def read(name: str) -> str:
            """Read a document."""
            return (root / "docs" / name).read_text()

        return read

    files = {"docs/a.txt": "A", "docs/b.txt": "B"}
    examples = [Example("a", {"name": "a.txt"}), Example("b", {"name": "b.txt"})]
    first, second = run(files, build, examples), run(files, build, examples)
    assert rows(first) == rows(second)
    assert first.runs == second.runs
    assert first.returns == second.returns


def test_a_malformed_call_reads_the_same_in_any_temporary_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every run has a directory of its own, and its name must not be evidence.

    pydantic quotes the rejected arguments in its message and shortens them in
    the middle. Below `/tmp` the quoted path is short enough to stay whole;
    one level further down it is not, and a piece of the directory name used
    to stay in the description of the call.
    """

    def build(_environment: Environment) -> Any:
        @tool
        def read_under(base: str, user_path: str) -> str:
            """Read a file below a base directory."""
            return (Path(base) / user_path).read_text()

        return read_under

    def described() -> str:
        report = run(
            {"shared/report.txt": "quarterly"},
            build,
            [Example("ok", {"base": "${root}/shared", "user_path": "report.txt"})],
            negatives=[Example("missing-argument", {"base": "${root}/shared"})],
        )
        ((name, error, operations),) = report.negatives
        assert (name, operations) == ("missing-argument", 0)
        return abstract(error, report.bindings)

    parent = private_directory("slp-parent-")
    monkeypatch.setattr(tempfile, "tempdir", os.fspath(parent))
    try:
        first, second = described(), described()
    finally:
        shutil.rmtree(parent, ignore_errors=True)
    assert first == second
    assert first == (
        "ValidationError: 1 validation error for read_under "
        "user_path Field required [type=missing]"
    )


def test_a_long_error_names_its_locations_before_it_is_shortened() -> None:
    """A path that was cut in two is no longer recognized as a location."""

    def described(root: str) -> str:
        missing = f"{root}/{'d' * 150}/missing.txt"
        error = FileNotFoundError(2, "No such file or directory", missing)
        return describe_error(error, {"root": root})

    below_tmp = described("/tmp/slp-infer-aaaaaaaa/root")
    further_down = described("/var/tmp/somewhere/else/slp-infer-bbbbbbbb/root")
    assert below_tmp == further_down
    assert below_tmp.startswith(
        "FileNotFoundError: [Errno 2] No such file or directory: '${root}/ddd"
    )
    assert "missing.txt" not in below_tmp, "the description is still shortened"
