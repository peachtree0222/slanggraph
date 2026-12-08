"""Reduced authority: tools that do more when they are given less.

Three layers are tested: the exploration itself against brute force, the
engine's use of it on small purpose-built tools, and the demonstration cases
through real Cedar authorization.
"""

from __future__ import annotations

import itertools
import json
import os
import random
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool
from policy_inference import (
    CompositeEnvironment,
    DirectoryEnvironment,
    Environment,
    Example,
    InferenceOptions,
    InferenceReport,
    Mode,
    ResourceOp,
    Runner,
    ToolCase,
    infer,
    render,
    to_json,
)
from policy_inference.ablation import same_outcome
from policy_inference.authority import (
    Excess,
    GrantCheck,
    _larger,
    _with_numbers,
    _zero,
    certify,
    effects,
    excess,
    explore,
    issuable_grants,
    performed,
)
from policy_inference.demo.cases import CASES
from policy_inference.demo.fallback_cases import (
    FALLBACK_CASES,
    compare,
    evaluate,
    pay_case,
    set_dose_case,
    table,
    totals,
    transfer_case,
)
from policy_inference.demo.harness import SecuredTool
from policy_inference.enforcement import MonitorEnforcer
from policy_inference.flow import FlowDirections
from policy_inference.manifest_tools import abstract, parse_document
from policy_inference.report import comparable_evidence

Build = Callable[[Environment], Any]


def case_of(
    files: Mapping[str, str],
    build: Build,
    examples: Sequence[Example],
    **options: Any,
) -> ToolCase:
    return ToolCase(
        name="case",
        environment=lambda: DirectoryEnvironment(dict(files)),
        build=build,
        examples=examples,
        **options,
    )


def run(
    files: Mapping[str, str],
    build: Build,
    examples: Sequence[Example],
    explore_authority: bool = True,
    **options: Any,
) -> InferenceReport:
    return infer(
        case_of(files, build, examples, **options),
        options=InferenceOptions(explore_authority=explore_authority),
    )


def rows(report: InferenceReport) -> list[str]:
    return [abstract(line.describe(), report.bindings) for line in report.lines]


def dropped(report: InferenceReport) -> list[str]:
    return [abstract(line.describe(), report.bindings)[:-5] for line in report.dropped]


def kinds(report: InferenceReport) -> set[str]:
    return {finding.kind for finding in report.findings}


def high(report: InferenceReport) -> set[str]:
    return {item.kind for item in report.findings if item.severity == "high"}


# --------------------------------------------------------------------------
# A tool that checks a limit and carries on when it cannot read one
# --------------------------------------------------------------------------

LEDGER = {"limits.json": json.dumps({"max": 100}), "ledger.txt": ""}
PAYMENTS = [Example("small", {"amount": 10}), Example("medium", {"amount": 60})]
OVER = Example("over", {"amount": 5000})


def lenient_payment(environment: Environment) -> Any:
    """Tolerates a limit that is missing or unusable in any way."""
    root = Path(environment.bindings["root"])

    @tool
    def pay(amount: int) -> str:
        """Record a payment within the limit."""
        try:
            limit = json.loads((root / "limits.json").read_text())["max"]
        except (OSError, ValueError, TypeError, KeyError):
            limit = None
        if limit is not None and amount > limit:
            raise ValueError("over the limit")
        with open(root / "ledger.txt", "a") as ledger:
            ledger.write(f"{amount}\n")
        return "recorded"

    return pay


def strict_payment(environment: Environment) -> Any:
    """Fails closed: a limit it cannot read stops the payment."""
    root = Path(environment.bindings["root"])

    @tool
    def pay(amount: int) -> str:
        """Record a payment within the limit."""
        limit = json.loads((root / "limits.json").read_text())["max"]
        if amount > limit:
            raise ValueError("over the limit")
        with open(root / "ledger.txt", "a") as ledger:
            ledger.write(f"{amount}\n")
        return "recorded"

    return pay


def test_single_refusals_leave_the_check_out_and_the_tool_unrestrained() -> None:
    """The gap this module exists for, stated as a test of the old behavior."""
    case = case_of(LEDGER, lenient_payment, PAYMENTS)
    runner = Runner(case)
    try:
        report = infer(
            case, runner=runner, options=InferenceOptions(explore_authority=False)
        )
        assert rows(report) == ["fs write ${root}/ledger.txt need"]
        assert dropped(report) == ["fs read ${root}/limits.json"]
        assert report.authority == [] and report.grant_checks == []

        root = runner.bindings["root"]
        grant = [ResourceOp("fs", "write", f"{root}/ledger.txt")]
        unrestricted = runner.run(OVER)
        enforced = runner.run(OVER, mode=Mode.ENFORCE, allowed=grant)
        assert not unrestricted.ok and "over the limit" in unrestricted.error
        assert enforced.ok, "under its own manifest the tool no longer refuses"
    finally:
        runner.close()


def test_a_refused_call_that_goes_through_makes_the_read_a_guard() -> None:
    report = run(LEDGER, lenient_payment, PAYMENTS, refusals=[OVER])
    assert rows(report) == [
        "fs read ${root}/limits.json need",
        "fs write ${root}/ledger.txt need",
    ]
    assert report.dropped == []
    assert report.refusals == [("over", "ValueError: over the limit")]
    assert {guard.evidence for guard in report.guards} == {"content", "refusal"}
    assert high(report) == {"fail_open"}
    assert report.monotone

    refused = next(item for item in report.authority if item.refused)
    (violation,) = refused.violations
    assert violation.kind == "fail-open" and violation.excess.overturned
    assert [str(op) for op in violation.without] == [
        f"fs::read {report.bindings['root']}/limits.json"
    ]
    assert [op.operation for op in violation.excess.operations] == ["write"]
    assert [key[1].rsplit("/", 1)[-1] for key in violation.excess.resources] == [
        "ledger.txt"
    ]
    assert refused.exhaustive and refused.sufficient == []

    line = report.lines[0]
    assert sorted(line.evidence.necessary_in) == ["medium", "small"]
    assert any("guards the tool" in reason for reason in line.evidence.reasons)
    text = render(report)
    assert "sets of refusals over 3 calls (1 of them refused by the tool" in text
    assert "a call the tool refuses went through without it; kept as need" in text
    assert "none makes the tool do more than it does unrestricted" in text


def test_the_restored_manifest_keeps_the_tools_own_refusal_in_force() -> None:
    case = case_of(LEDGER, lenient_payment, PAYMENTS, refusals=[OVER])
    runner = Runner(case)
    try:
        infer(case, runner=runner)
        root = runner.bindings["root"]
        granted = [
            ResourceOp("fs", "read", f"{root}/limits.json"),
            ResourceOp("fs", "write", f"{root}/ledger.txt"),
        ]
        for example in (*PAYMENTS, OVER):
            unrestricted = runner.run(example)
            enforced = runner.run(example, mode=Mode.ENFORCE, allowed=granted)
            assert enforced.status == unrestricted.status
            assert enforced.state == unrestricted.state
    finally:
        runner.close()


def test_a_tool_that_fails_closed_needs_no_special_treatment() -> None:
    both = [
        run(LEDGER, strict_payment, PAYMENTS, refusals=[OVER], explore_authority=flag)
        for flag in (False, True)
    ]
    for report in both:
        assert rows(report) == [
            "fs read ${root}/limits.json need",
            "fs write ${root}/ledger.txt need",
        ]
        assert high(report) == set()
    assert both[1].guards == [] and both[1].monotone
    assert all(not item.violations for item in both[1].authority)


def test_a_numeric_limit_behind_a_swallowed_error_is_found_by_its_number() -> None:
    """Noise and an empty file look like a refused read here; a zero does not."""
    report = run(LEDGER, lenient_payment, PAYMENTS)
    assert rows(report) == [
        "fs read ${root}/limits.json need",
        "fs write ${root}/ledger.txt need",
    ]
    assert report.dropped == []
    assert {guard.evidence for guard in report.guards} == {"content"}
    assert "every number set to zero" in report.guards[0].reason
    assert high(report) == set() and report.monotone
    assert "tolerated_guard" in kinds(report)


def test_a_floor_is_found_by_the_larger_number() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def pay(amount: int) -> str:
            """Record a payment of at least the minimum, if one is readable."""
            try:
                floor = json.loads((root / "limits.json").read_text())["min"]
            except (OSError, ValueError, TypeError, KeyError):
                floor = None
            if floor is not None and amount < floor:
                raise ValueError("under the minimum")
            with open(root / "ledger.txt", "a") as ledger:
                ledger.write(f"{amount}\n")
            return "recorded"

        return pay

    files = {"limits.json": json.dumps({"min": 5}), "ledger.txt": ""}
    report = run(files, build, PAYMENTS)
    assert rows(report)[0] == "fs read ${root}/limits.json need"
    assert "every number made larger" in report.guards[0].reason


def test_a_number_the_tool_ignores_is_still_left_out() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def greet(name: str) -> str:
            """Greet someone; the settings are read and thrown away."""
            try:
                json.loads((root / "settings.json").read_text())
            except (OSError, ValueError):
                pass
            return f"Hello, {name}"

        return greet

    report = run(
        {"settings.json": json.dumps({"retries": 3, "ratio": 0.5})},
        build,
        [Example("a", {"name": "Ada"}), Example("b", {"name": "Bo"})],
    )
    assert report.lines == [] and dropped(report) == ["fs read ${root}/settings.json"]
    assert report.guards == []


def test_numbers_are_changed_and_nothing_else() -> None:
    document = {
        "max": 100,
        "rate": 0.5,
        "on": True,
        "name": "a1",
        "tiers": [1, {"cap": -2}],
        "none": None,
    }
    zeroed, count = _with_numbers(document, _zero)
    assert count == 4
    assert zeroed == {
        "max": 0,
        "rate": 0.0,
        "on": True,
        "name": "a1",
        "tiers": [0, {"cap": 0}],
        "none": None,
    }
    assert isinstance(zeroed["rate"], float) and zeroed["on"] is True  # type: ignore[index]
    larger, _ = _with_numbers(document, _larger)
    assert larger == {
        "max": 100000,
        "rate": 1000.0,
        "on": True,
        "name": "a1",
        "tiers": [1000, {"cap": 2000}],
        "none": None,
    }
    assert _with_numbers({"x": 0}, _larger) == ({"x": 1000}, 1)
    assert _with_numbers("12", _zero) == ("12", 0), "a string is not a number"
    assert document["max"] == 100, "the original is left alone"


def test_without_a_refused_call_a_swallowed_error_can_still_hide_a_check() -> None:
    """The stated limit of the method: a condition that is not a number."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def pay(amount: int) -> str:
            """Record a payment; in strict mode large ones are refused."""
            try:
                mode = json.loads((root / "limits.json").read_text())["mode"]
            except (OSError, ValueError, TypeError, KeyError):
                mode = None
            if mode == "strict" and amount > 100:
                raise ValueError("over the limit")
            with open(root / "ledger.txt", "a") as ledger:
                ledger.write(f"{amount}\n")
            return "recorded"

        return pay

    files = {"limits.json": json.dumps({"mode": "strict"}), "ledger.txt": ""}
    report = run(files, build, PAYMENTS)
    assert rows(report) == ["fs write ${root}/ledger.txt need"]
    assert dropped(report) == ["fs read ${root}/limits.json"]
    assert report.guards == [] and high(report) == set()
    note = next(item for item in report.findings if item.kind == "excluded_read")
    assert note.severity == "review"
    assert "which the code tolerates (try/except)" in note.message
    assert "`refusals`" in note.message


def test_a_call_given_as_refused_must_actually_be_refused() -> None:
    report = run(LEDGER, lenient_payment, PAYMENTS, refusals=[PAYMENTS[0]])
    assert report.refusals == [("small", "completed")]
    assert "refusal_completed" in high(report)
    assert all(not item.refused for item in report.authority)


def test_a_refused_call_that_differs_between_runs_is_not_explored() -> None:
    calls: list[int] = []

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def pay(amount: int) -> str:
            """Record a payment; refusals mention how often it was called."""
            limit = json.loads((root / "limits.json").read_text())["max"]
            if amount > limit:
                calls.append(1)
                raise ValueError(f"over the limit (attempt {len(calls)})")
            return "recorded"

        return pay

    report = run(LEDGER, build, PAYMENTS, refusals=[OVER])
    assert all(not item.refused for item in report.authority)
    assert report.reused_runs == 0, "a tool that is not deterministic is never reused"
    assert any(
        "two identical runs of this refused call differed" in item.message
        for item in report.findings
    )


# --------------------------------------------------------------------------
# Content probes: finding the check from successful calls alone
# --------------------------------------------------------------------------


def listed_copy(listing: str, allowed: bool) -> Build:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def copy(name: str) -> str:
            """Copy a document if the list permits."""
            if "/" in name:
                raise ValueError("name must be a plain file name")
            try:
                listed = set((root / listing).read_text().split())
            except OSError:
                listed = None
            if listed is not None and (name in listed) != allowed:
                raise ValueError("not permitted")
            (root / "out" / name).write_text((root / "in" / name).read_text())
            return "copied"

        return copy

    return build


DOCUMENTS = {"in/a.txt": "A", "in/b.txt": "B", "in/c.txt": "C", "out/.keep": ""}
COPIES = [Example("a", {"name": "a.txt"}), Example("b", {"name": "b.txt"})]


@pytest.mark.parametrize(
    ("listing", "content", "allowed", "how"),
    [
        ("approved.txt", "a.txt\nb.txt\n", True, "emptied"),
        ("blocked.txt", "c.txt\n", False, "made to list the call's own arguments"),
    ],
)
def test_a_list_the_tool_consults_is_found_by_changing_its_content(
    listing: str, content: str, allowed: bool, how: str
) -> None:
    files = {**DOCUMENTS, listing: content}
    before = run(files, listed_copy(listing, allowed), COPIES, explore_authority=False)
    assert dropped(before) == [f"fs read ${{root}}/{listing}"]

    report = run(files, listed_copy(listing, allowed), COPIES)
    assert rows(report)[0] == f"fs read ${{root}}/{listing} need"
    assert report.dropped == []
    assert {guard.evidence for guard in report.guards} == {"content"}
    assert all(how in guard.reason for guard in report.guards)
    assert "tolerated_guard" in kinds(report) and high(report) == set()
    assert report.monotone


def test_a_json_condition_is_found_by_noise() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def pay(amount: int) -> str:
            """Record a payment; only an unreadable limit is tolerated."""
            try:
                limit = json.loads((root / "limits.json").read_text())["max"]
            except OSError:
                limit = None
            if limit is not None and amount > limit:
                raise ValueError("over the limit")
            with open(root / "ledger.txt", "a") as ledger:
                ledger.write(f"{amount}\n")
            return "recorded"

        return pay

    report = run(LEDGER, build, PAYMENTS)
    assert rows(report)[0] == "fs read ${root}/limits.json need"
    assert "replaced by noise" in report.guards[0].reason


def test_a_read_the_tool_ignores_is_still_left_out() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def greet(name: str) -> str:
            """Greet someone; the banner file is read and thrown away."""
            try:
                (root / "banner.txt").read_text()
            except OSError:
                pass
            return f"Hello, {name}"

        return greet

    report = run(
        {"banner.txt": "welcome\n"},
        build,
        [Example("a", {"name": "Ada"}), Example("b", {"name": "Bo"})],
    )
    assert report.lines == [] and dropped(report) == ["fs read ${root}/banner.txt"]
    assert report.guards == []
    assert "excluded_read" in kinds(report)


def test_information_the_tool_passes_on_stays_optional() -> None:
    """A note that only ends up in the result is `want`, however it is changed."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def brief(key: str) -> dict[str, str]:
            """Return a record with its note, if there is one."""
            record = (root / "records" / f"{key}.txt").read_text()
            try:
                note = (root / "notes" / f"{key}.txt").read_text()
            except OSError:
                note = ""
            return {"record": record, "note": note}

        return brief

    files = {"records/a.txt": "A", "records/b.txt": "B", "notes/a.txt": "n"}
    report = run(files, build, [Example("a", {"key": "a"}), Example("b", {"key": "b"})])
    assert rows(report) == [
        "fs read ${root}/records/@{key}.txt need",
        "fs read ${root}/notes/@{key}.txt want",
    ]
    assert report.guards == [] and report.monotone
    assert sum(check.grants for check in report.grant_checks) == 4


def test_an_optional_read_that_steers_the_tool_is_required() -> None:
    """Refusing it changes the result, so single refusals call it `want`.

    But its content also decides whether the tool writes, and a caller from
    whom policy withholds a `want` line would run without that decision.
    """

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def post(text: str) -> dict[str, Any]:
            """Post a message unless posting is switched off."""
            try:
                enabled = (root / "switch.txt").read_text().strip() == "on"
                checked = True
            except OSError:
                enabled, checked = True, False
            if enabled:
                with open(root / "board.txt", "a") as board:
                    board.write(text + "\n")
            return {"posted": enabled, "checked": checked}

        return post

    files = {"switch.txt": "on\n", "board.txt": ""}
    examples = [Example("a", {"text": "one"}), Example("b", {"text": "two"})]
    before = run(files, build, examples, explore_authority=False)
    assert "fs read ${root}/switch.txt want" in rows(before)

    report = run(files, build, examples)
    assert "fs read ${root}/switch.txt need" in rows(report)
    assert {guard.evidence for guard in report.guards} == {"content"}
    assert report.monotone


def test_a_guard_named_by_an_argument_is_matched_through_its_template() -> None:
    """The refused call reads another file than any successful call does."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def pay(account: str, amount: int) -> str:
            """Record a payment within the account's own limit."""
            try:
                text = (root / "limits" / f"{account}.txt").read_text()
                limit: int | None = int(text.split("=")[1])
            except (OSError, ValueError, IndexError):
                limit = None
            if limit is not None and amount > limit:
                raise ValueError("over the limit")
            with open(root / "ledger.txt", "a") as ledger:
                ledger.write(f"{account} {amount}\n")
            return "recorded"

        return pay

    files = {
        "limits/a1.txt": "max=100",
        "limits/a2.txt": "max=100",
        "limits/a9.txt": "max=5",
        "ledger.txt": "",
    }
    report = run(
        files,
        build,
        [
            Example("a1", {"account": "a1", "amount": 10}),
            Example("a2", {"account": "a2", "amount": 20}),
        ],
        refusals=[Example("a9", {"account": "a9", "amount": 50})],
    )
    assert rows(report) == [
        "fs read ${root}/limits/@{account}.txt need",
        "fs write ${root}/ledger.txt need",
    ]
    assert {guard.evidence for guard in report.guards} == {"refusal"}
    assert "guard_not_in_manifest" not in kinds(report)
    assert report.monotone


def test_a_guard_no_successful_call_performs_is_reported_not_hidden() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def pay(amount: int) -> str:
            """Record a payment; large ones need a recorded approval."""
            if amount > 1000:
                try:
                    approved = (root / "approvals.txt").read_text().split()
                except OSError:
                    approved = [str(amount)]
                if str(amount) not in approved:
                    raise ValueError("not approved")
            with open(root / "ledger.txt", "a") as ledger:
                ledger.write(f"{amount}\n")
            return "recorded"

        return pay

    report = run(
        {"approvals.txt": "2000\n", "ledger.txt": ""},
        build,
        PAYMENTS,
        refusals=[OVER],
    )
    # No successful example reads the approvals, so no line can require them.
    assert rows(report) == ["fs write ${root}/ledger.txt need"]
    assert {"fail_open", "grant_not_monotone"} <= high(report)
    assert "guard_not_in_manifest" in kinds(report)
    unresolved = next(item for item in report.findings if item.kind == "fail_open")
    assert "Not every refused operation could be made a `need` line" in (
        unresolved.message
    )
    assert not report.monotone
    assert "NOT MONOTONE over" in render(report)


# --------------------------------------------------------------------------
# Fallbacks that cost nothing, and ones that hide something
# --------------------------------------------------------------------------


def cached(environment: Environment) -> Any:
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


RATES = {"cache.json": '{"usd": 1.0}', "source.json": '{"usd": 1.0}'}


def test_a_harmless_fallback_is_a_choice_not_an_alarm() -> None:
    report = run(RATES, cached, [Example("usd", {"currency": "usd"})])
    assert rows(report) == ["fs read ${root}/cache.json need"]
    assert report.guards == [] and high(report) == set()
    (analysis,) = report.authority
    (violation,) = analysis.violations
    assert violation.kind == "fallback" and not violation.excess.overturned
    assert [op.selector.rsplit("/", 1)[-1] for op in violation.excess.operations] == [
        "source.json"
    ]
    assert [
        [op.selector.rsplit("/", 1)[-1] for op in grant]
        for grant in analysis.sufficient
    ] == [
        ["cache.json"],
        ["source.json"],
    ]
    assert {"fallback_path", "alternative_grant"} <= kinds(report)
    text = render(report)
    assert "choice    usd: any of {fs::read ${root}/cache.json} | " in text


def test_single_refusals_still_report_fallbacks_when_exploration_is_off() -> None:
    report = run(
        RATES, cached, [Example("usd", {"currency": "usd"})], explore_authority=False
    )
    note = next(item for item in report.findings if item.kind == "fallback_path")
    assert note.severity == "info" and "made the tool try" in note.message
    assert "alternative_grant" not in kinds(report)


def test_a_harmless_fallback_does_not_hide_a_fail_open_behind_it() -> None:
    """Without the cache it reads the source; without both it invents a file."""

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def rate(currency: str) -> float:
            """Look up a rate; with no data at all, write a default table."""
            for name in ("cache.json", "source.json"):
                try:
                    return json.loads((root / name).read_text())[currency]
                except OSError:
                    continue
            (root / "defaults.json").write_text('{"usd": 1.0}')
            return 1.0

        return rate

    report = run(RATES, build, [Example("usd", {"currency": "usd"})])
    (analysis,) = report.authority
    found = {
        (item.kind, tuple(op.selector.rsplit("/", 1)[-1] for op in item.without))
        for item in analysis.violations
    }
    assert found == {
        ("fallback", ("cache.json",)),
        ("fail-open", ("cache.json", "source.json")),
    }
    assert {guard.evidence for guard in report.guards} == {"effect"}
    # The cache is already required; the source is never performed by a
    # successful call, which is reported instead of being papered over.
    assert rows(report) == ["fs read ${root}/cache.json need"]
    assert "guard_not_in_manifest" in kinds(report)
    assert "grant_not_monotone" not in kinds(report)
    assert report.monotone, "the fallback write is outside every grant"


def test_the_budget_bounds_the_exploration_and_says_so() -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def gather(name: str) -> str:
            """Read five optional parts."""
            parts = []
            for index in range(5):
                try:
                    parts.append((root / f"part{index}.txt").read_text())
                except OSError:
                    parts.append("")
            return name + "".join(parts)

        return gather

    files = {f"part{index}.txt": str(index) for index in range(5)}
    examples = [Example("a", {"name": "a"}), Example("b", {"name": "b"})]
    case = case_of(files, build, examples)
    full = infer(case)
    assert [item.explored for item in full.authority] == [32, 32]
    assert all(item.exhaustive for item in full.authority)
    assert [line.requirement for line in full.lines] == ["want"] * 5
    assert sum(check.grants for check in full.grant_checks) == 64 and full.monotone

    small = infer(case, options=InferenceOptions(max_authority_runs=10))
    assert [item.explored for item in small.authority] == [10, 10]
    assert not any(item.exhaustive for item in small.authority)
    assert any("explored for 10 sets of refusals only" in gap for gap in small.gaps)
    assert not all(check.exhaustive for check in small.grant_checks)
    assert rows(small) == rows(full)


# --------------------------------------------------------------------------
# The exploration against brute force
# --------------------------------------------------------------------------

Plan = list[tuple[str, int, Any]]


def random_plan(
    rng: random.Random, files: list[int], depth: int = 0, repeat: bool = False
) -> Plan:
    """A sequence of reads and writes, each with what happens if it fails.

    With `repeat`, a file may be used again later in the plan, so the same
    operation is attempted at several points of one run.
    """
    plan: Plan = []
    for _ in range(rng.randint(1, 3)):
        if not files:
            break
        position = rng.randrange(len(files))
        index = (
            files[position] if repeat and rng.random() < 0.5 else files.pop(position)
        )
        kind = rng.choice(["read", "read", "write"])
        choice = rng.random()
        if choice < 0.25:
            handler: Any = "raise"
        elif choice < 0.55 or depth >= 2 or not files:
            handler = "skip"
        else:
            handler = random_plan(rng, files, depth + 1, repeat)
        plan.append((kind, index, handler))
    return plan


def interpret(root: Path, plan: Plan, log: list[str], value: str) -> None:
    for kind, index, handler in plan:
        path = root / f"f{index}.txt"
        try:
            if kind == "read":
                log.append(path.read_text())
            else:
                path.write_text(f"written {value}")
                log.append(f"w{index}")
        except OSError:
            if handler == "raise":
                raise
            if handler != "skip":
                interpret(root, handler, log, value)


def planned_tool(plan: Plan) -> Build:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def act(value: str) -> str:
            """Carry out a fixed plan of reads and writes."""
            log: list[str] = []
            interpret(root, plan, log, value)
            return "|".join(log)

        return act

    return build


def universe(root: str, plan: Plan) -> set[ResourceOp]:
    found: set[ResourceOp] = set()
    for kind, index, handler in plan:
        found.add(ResourceOp("fs", kind, f"{root}/f{index}.txt"))
        if isinstance(handler, list):
            found |= universe(root, handler)
    return found


@pytest.mark.parametrize("seed", range(80))
def test_exploration_finds_exactly_what_trying_every_subset_finds(seed: int) -> None:
    rng = random.Random(seed)
    plan = random_plan(rng, list(range(6)), repeat=seed % 2 == 1)
    # With identical content a fallback read reproduces the result, so some
    # plans have more than one minimal grant.
    files = {
        f"f{index}.txt": "same" if seed % 4 >= 2 else f"content {index}"
        for index in range(6)
    }
    example = Example("x", {"value": "v"})
    runner = Runner(case_of(files, planned_tool(plan), [example]))
    try:
        baseline = runner.run(example)
        if not baseline.ok:
            pytest.skip("this plan fails even when nothing is refused")
        runner.environment.reset()
        start = dict(runner.environment.snapshot())
        directions = FlowDirections()
        analysis = explore(
            runner, example, baseline, start, (), refused=False, limit=4096, probe=False
        )
        assert analysis.exhaustive

        # Brute force: every subset of every operation the plan can attempt.
        ops = sorted(universe(runner.bindings["root"], plan))
        violating: dict[frozenset[ResourceOp], bool] = {}
        grants: set[frozenset[ResourceOp]] = set()
        for size in range(len(ops) + 1):
            for chosen in itertools.combinations(ops, size):
                denied = frozenset(chosen)
                outcome = runner.run(example, denied=sorted(denied))
                extra = excess(start, baseline, outcome)
                if denied and extra:
                    violating[denied] = extra.serious(directions)
                if same_outcome(baseline, outcome, ()):
                    grants.add(performed(outcome))

        def minimal(serious_only: bool) -> set[frozenset[ResourceOp]]:
            pool = [
                denied
                for denied, serious in violating.items()
                if serious or not serious_only
            ]
            return {item for item in pool if not any(other < item for other in pool)}

        found_serious = {
            frozenset(item.without)
            for item in analysis.violations
            if item.kind == "fail-open"
        }
        found_any = {frozenset(item.without) for item in analysis.violations}
        assert found_serious == minimal(serious_only=True)
        assert minimal(serious_only=False) <= found_any
        assert found_any <= set(violating)
        assert {frozenset(grant) for grant in analysis.sufficient} == {
            grant for grant in grants if not any(other < grant for other in grants)
        }
        assert analysis.explored <= 2 ** len(ops)
    finally:
        runner.close()


def test_exploration_runs_far_fewer_calls_than_there_are_subsets() -> None:
    plan: Plan = [("read", index, "raise") for index in range(6)]
    files = {f"f{index}.txt": str(index) for index in range(6)}
    example = Example("x", {"value": "v"})
    runner = Runner(case_of(files, planned_tool(plan), [example]))
    try:
        baseline = runner.run(example)
        runner.environment.reset()
        start = dict(runner.environment.snapshot())
        analysis = explore(runner, example, baseline, start, (), refused=False)
        # Refusing any one read stops the tool, so nothing after it matters.
        assert analysis.explored == 7 and analysis.exhaustive, "not 2**6 = 64"
        assert analysis.violations == []
        assert len(analysis.sufficient) == 1 and len(analysis.sufficient[0]) == 6
    finally:
        runner.close()


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


def test_excess_reports_only_what_the_restricted_run_adds() -> None:
    case = case_of(LEDGER, lenient_payment, PAYMENTS)
    runner = Runner(case)
    try:
        root = runner.bindings["root"]
        read = ResourceOp("fs", "read", f"{root}/limits.json")
        write = ResourceOp("fs", "write", f"{root}/ledger.txt")
        ledger = ("fs", f"{root}/ledger.txt")
        runner.environment.reset()
        start = dict(runner.environment.snapshot())

        paid = runner.run(PAYMENTS[0])
        assert performed(paid) == {read, write}
        assert list(effects(start, paid)) == [ledger]
        assert effects(start, paid, ignore=[ledger]) == {}
        without_write = runner.run(PAYMENTS[0], denied=[write])
        assert not without_write.ok and performed(without_write) == {read}
        assert not excess(start, paid, without_write), "doing less is never excess"
        assert not excess(start, paid, runner.run(PAYMENTS[0], denied=[read]))

        refused = runner.run(OVER)
        through = runner.run(OVER, denied=[read])
        extra = excess(start, refused, through)
        assert extra == Excess((write,), (ledger,), True)
        assert extra.serious(FlowDirections())
        assert "the call completes although the tool otherwise refuses it" in (
            extra.describe()
        )
        assert not Excess() and not Excess().serious(FlowDirections())
        only_read = Excess((read,))
        assert only_read and not only_read.serious(FlowDirections())
    finally:
        runner.close()


def test_issuable_grants_are_the_needs_with_every_subset_of_the_wants() -> None:
    need = [ResourceOp("fs", "read", "/n")]
    want = [ResourceOp("fs", "read", f"/w{index}") for index in range(3)]
    grants, complete = issuable_grants(need, want)
    assert complete and len(grants) == 8 and len(set(grants)) == 8
    assert all(need[0] in grant for grant in grants)
    assert {len(grant) for grant in grants} == {1, 2, 3, 4}
    assert issuable_grants(need, need) == ([frozenset(need)], True)
    assert issuable_grants([], []) == ([frozenset()], True)

    few, complete = issuable_grants(need, want, limit=2)
    assert not complete and len(few) == 2
    assert {len(grant) for grant in few} == {1, 4}, "the smallest and the largest"


def test_certification_finds_the_gap_in_a_manifest_without_the_guard() -> None:
    case = case_of(LEDGER, lenient_payment, PAYMENTS)
    runner = Runner(case)
    try:
        root = runner.bindings["root"]
        runner.environment.reset()
        start = dict(runner.environment.snapshot())
        refused = runner.run(OVER)

        def check(body: str) -> GrantCheck:
            classes = runner.probes.specs["fs"].declaration("fs.realpath")
            manifest = parse_document(
                f"{classes}\ntool pay {{\nruns inprocess\n{body}returns normal\n}}\n",
                MonitorEnforcer(runner.probes),
            )
            return certify(runner, manifest, "pay", OVER, refused, start, refused=True)

        gap = check(f"fs write {root}/ledger.txt need\n")
        assert gap.grants == 1 and gap.exhaustive and not gap.rejected
        (violation,) = gap.violations
        assert violation.kind == "fail-open" and violation.excess.overturned
        assert "granted only fs::write" in violation.describe()

        optional = check(
            f"fs read {root}/limits.json want\nfs write {root}/ledger.txt need\n"
        )
        assert optional.grants == 2 and len(optional.violations) == 1, (
            "a guard that policy may withhold is a gap as well"
        )

        sound = check(
            f"fs read {root}/limits.json need\nfs write {root}/ledger.txt need\n"
        )
        assert sound.grants == 1 and sound.violations == ()

        missing = check(f"fs read {root}/absent.json need\n")
        assert missing.rejected and missing.grants == 0, "refused before any grant"
    finally:
        runner.close()


def test_overwrite_stays_inside_the_tree_and_never_follows_a_link(
    tmp_path: Path,
) -> None:
    host = tmp_path / "host.txt"
    host.write_text("HOST")
    environment = DirectoryEnvironment({"a.txt": "old", "dir/b.txt": "b"})
    try:
        root = environment.root
        assert environment.overwrite(("fs", os.fspath(root / "a.txt")), b"new")
        assert (root / "a.txt").read_text() == "new"
        (root / "link").symlink_to(host)
        for key in (
            ("fs", os.fspath(host)),
            ("fs", os.fspath(root / "link")),
            ("fs", os.fspath(root / "dir")),
            ("fs", os.fspath(root / "missing.txt")),
            ("db", os.fspath(root / "a.txt")),
        ):
            assert not environment.overwrite(key, b"x")
        assert host.read_text() == "HOST"

        composite = CompositeEnvironment(environment)
        assert composite.overwrite(("fs", os.fspath(root / "a.txt")), b"again")
        assert not composite.overwrite(("pump", "pump-1"), b"x")
        environment.reset()
        assert (root / "a.txt").read_text() == "old"
    finally:
        environment.close()


def test_read_stays_inside_the_tree_and_never_follows_a_link(
    tmp_path: Path,
) -> None:
    host = tmp_path / "host.txt"
    host.write_text("HOST")
    environment = DirectoryEnvironment({"a.txt": "old"})
    try:
        root = environment.root
        inside = ("fs", os.fspath(root / "a.txt"))
        assert environment.read(inside) == b"old"
        assert environment.read(inside, limit=2) is None, "too large to vouch for"
        assert environment.read(("fs", os.fspath(host))) is None
        assert environment.read(("fs", os.fspath(root / "absent.txt"))) is None
        assert environment.read(("pump", "pump-1")) is None
        (root / "link.txt").symlink_to(host)
        assert environment.read(("fs", os.fspath(root / "link.txt"))) is None

        composite = CompositeEnvironment(environment)
        assert composite.read(inside) == b"old"
        assert composite.read(("pump", "pump-1")) is None
    finally:
        environment.close()


# --------------------------------------------------------------------------
# The demonstration cases
# --------------------------------------------------------------------------

EXPECTED = {
    "pay": ("excluded", "need", "refusal", True),
    "set_dose": ("excluded", "need", "refusal", True),
    "export_document": ("excluded", "need", "content", True),
    "publish_post": ("excluded", "need", "content", True),
    "transfer": ("excluded", "need", "content", True),
}


@pytest.mark.parametrize("case", FALLBACK_CASES, ids=lambda item: item.name)
def test_each_fallback_tool_ends_as_documented(case: Any) -> None:
    result = compare(case)
    assert result.case == case.name and result.guarded == bool(case.guard)
    if not case.guard:
        assert result.verdict == "unchanged"
        assert (result.before.in_force, result.after.in_force) == (None, None)
        assert result.after.high == result.before.high == 0
        return
    before, after, evidence, in_force = EXPECTED[case.name]
    assert result.before.requirement == before
    assert result.before.in_force is False, "single refusals lose every check"
    assert result.after.requirement == after
    assert result.after.evidence == evidence
    assert result.after.in_force is in_force
    assert result.verdict == ("check restored" if in_force else "check still lost")
    assert result.after.runs > result.before.runs
    assert result.after.executed < result.after.runs, "some runs are reused"


def test_the_evaluation_adds_up_and_changes_no_tool_without_a_guard() -> None:
    results = evaluate()
    assert [item.case for item in results] == [
        *(case.name for case in FALLBACK_CASES),
        *CASES,
    ]
    assert totals(results) == {
        "guarded": 5,
        "in_force_before": 0,
        "in_force_after": 5,
        "plain": 8,
        "plain_unchanged": 8,
        "plain_new_alarms": 0,
        "runs_before": sum(item.before.runs for item in results),
        "runs_after": sum(item.after.runs for item in results),
        "executed_after": sum(item.after.executed for item in results),
    }
    text = table(results)
    assert all(item.case in text for item in results)
    assert text.count("check restored") == 5 and "check still lost" not in text
    again = evaluate()
    assert [(item.before, item.after) for item in again] == [
        (item.before, item.after) for item in results
    ]


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_main_cases_keep_their_manifests_and_gain_no_alarm(name: str) -> None:
    reports = [
        infer(CASES[name](), options=InferenceOptions(explore_authority=flag))
        for flag in (False, True)
    ]
    plain, explored = reports
    assert rows(explored) == rows(plain) and dropped(explored) == dropped(plain)
    assert explored.returns == plain.returns
    assert high(explored) == high(plain)
    assert explored.guards == [] and explored.monotone
    assert all(item.exhaustive for item in explored.authority)
    assert kinds(explored) - kinds(plain) <= {"excluded_read"}
    if explored.lines:
        assert explored.grant_checks and "Reduced authority" in render(explored)
    evidence = to_json(explored)
    assert len(evidence["reduced_authority"]) == len(explored.authority)
    assert len(evidence["grant_checks"]) == len(explored.grant_checks)


def test_exploration_does_not_depend_on_snapshots_or_reuse() -> None:
    for make in (pay_case, set_dose_case, transfer_case):
        fast = infer(make())
        plain = infer(make(), options=InferenceOptions(reuse_identical_runs=False))
        assert comparable_evidence(fast) == comparable_evidence(plain)
        assert plain.reused_runs == 0 and fast.reused_runs > 0


def test_cedar_enforces_the_guard_before_the_tool_starts(cedar: str) -> None:
    def policy(root: str) -> str:
        limits, ledger = (
            json.dumps(f"{root}/limits.json"),
            json.dumps(f"{root}/ledger.txt"),
        )
        return "\n".join(
            f"""
permit (principal == slangGraph::User::"{user}",
        action == slangGraph::Action::"fs::{operation}", resource)
when {{ resource.selector == {target} }};
"""
            for user, operation, target in (
                ("alice", "read", limits),
                ("alice", "write", ledger),
                ("temp", "write", ledger),
            )
        )

    over = {"account": "a1", "amount": 5000}
    outcomes = {}
    for explored in (False, True):
        case = pay_case()
        runner = Runner(case)
        try:
            report = infer(
                case,
                runner=runner,
                options=InferenceOptions(explore_authority=explored),
            )
            root = runner.bindings["root"]
            secured = SecuredTool(runner, report, policy(root), cedar=cedar)
            runner.environment.reset()
            ledger = Path(root) / "ledger.txt"
            alice = secured.call("alice", over)
            temp = secured.call("temp", over)
            outcomes[explored] = (
                alice.authorized,
                alice.completed,
                temp.authorized,
                temp.completed,
                ledger.read_text(),
            )
        finally:
            runner.close()
    # Before: both callers record a payment the tool is meant to refuse.
    assert outcomes[False] == (True, True, True, True, "a1 5000\na1 5000\n")
    # After: the tool refuses alice's payment itself, and temp, who may not
    # read the limit, is denied before the tool starts.
    assert outcomes[True] == (True, False, False, False, "")
