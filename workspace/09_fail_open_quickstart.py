"""Example 9: least privilege that switched off a safety check, and the fix.

Examples 6 and 7 infer a manifest by refusing one operation at a time: what
the tool does not miss is left out. That is sound only if a tool with less
authority does less. This example shows a tool for which it is not, and the
experiment that finds such tools.

1. `pay` reads a limit before it records a payment, and carries on without
   one if the limit cannot be read. Inference by single refusals leaves the
   read out. Enforced, that manifest makes the tool record a payment it
   refuses when nothing restricts it. Alice is allowed to read the limit;
   it does not help her, because the tool is never granted the read.
2. The engine now also runs every call under every set of refusals that can
   change what it does. A refusal that lets a refused payment through marks
   the read as a guard and keeps it as `need`: with it the tool checks the
   limit, and a caller policy does not let read it is denied before the tool
   starts.
3. The same mistake in front of the pump of example 5, where the effect is a
   device command.
4. Six tools with a fallback and the seven tools of example 7, each inferred
   both ways. Whether a tool's own refusal still holds is measured by
   enforcing every grant the manifest allows.

Run from the repository root:

    python3 workspace/09_fail_open_quickstart.py

Every step asserts the outcome it describes, so the script fails loudly if
any claim stops being true.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from policy_inference import InferenceOptions, InferenceReport, Runner, infer, render
from policy_inference.cli import guarded, require_utf8
from policy_inference.demo.fallback_cases import (
    evaluate,
    pay_case,
    set_dose_case,
    table,
    totals,
)
from policy_inference.demo.harness import CallOutcome, SecuredTool
from policy_inference.runner import ToolCase

SINGLE_REFUSALS = InferenceOptions(explore_authority=False)


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def ledger_policy(root: str, _report: InferenceReport) -> str:
    """Alice may read the limit and write the ledger. Temp may only write it."""
    limits, ledger = json.dumps(f"{root}/limits.json"), json.dumps(f"{root}/ledger.txt")
    write = "\n".join(
        f"""
permit (
  principal == slangGraph::User::"{user}",
  action == slangGraph::Action::"fs::write",
  resource
) when {{ resource.selector == {ledger} }};
"""
        for user in ("alice", "temp")
    )
    return f"""
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"fs::read",
  resource
) when {{ resource.selector == {limits} }};
{write}"""


def pump_policy(root: str, report: InferenceReport) -> str:
    """Alice may read the safety limit and set the flow of pump-1.

    Cedar validates a policy against the classes a manifest uses, so the
    permit for the limit can only be stated when the manifest has a file line.
    """
    limits = json.dumps(f"{root}/safety/limits.json")
    read_limit = f"""
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"fs::read",
  resource
) when {{ resource.selector == {limits} }};
"""
    uses_files = any(line.class_name == "fs" for line in report.lines)
    return f"""
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"pump::set_flow",
  resource
) when {{ resource.selector == "pump-1" }};
{read_limit if uses_files else ""}"""


def show(title: str, outcome: CallOutcome, root: str) -> None:
    def short(text: object) -> str:
        return str(text).replace(root, "${root}")

    print(f"\n{title}")
    if not outcome.authorized:
        print("  authorization: DENY before dispatch")
        print(f"  reason: {short(outcome.denial)[:150]}")
        return
    print("  authorization: ALLOW")
    for op in outcome.granted:
        print(f"  grant: {short(op)}")
    for op in outcome.refused:
        print(f"  refused at runtime: {short(op)}")
    if outcome.completed:
        print(f"  result: {short(outcome.result)[:110]}")
    else:
        print(f"  the tool itself refused: {short(outcome.error)[:110]}")


def manifest_rows(report: InferenceReport) -> None:
    root = report.bindings["root"]
    for row in report.manifest_body().strip().splitlines():
        print("  " + row.replace(root, "${root}"))
    for line in report.dropped:
        print(f"  (left out: {line.describe().replace(root, '${root}')[:-5]})")


def secured(case: ToolCase, options: InferenceOptions, policy, cedar: str):
    """Infer one way and put the tool behind Cedar and the monitor."""
    runner = Runner(case)
    report = infer(case, runner=runner, options=options)
    root = runner.bindings["root"]
    tool = SecuredTool(runner, report, policy(root, report), cedar=cedar)
    runner.environment.reset()
    return runner, report, tool


def part_one(cedar: str) -> None:
    banner("Part 1. The manifest that single refusals infer for `pay`")
    runner, report, tool = secured(pay_case(), SINGLE_REFUSALS, ledger_policy, cedar)
    try:
        root = runner.bindings["root"]
        ledger = Path(root) / "ledger.txt"
        print("Refusing the read of the limit changed no successful payment, so:")
        manifest_rows(report)
        assert [line.operation for line in report.lines] == ["write"]
        assert [line.operation for line in report.dropped] == ["read"]

        small = tool.call("alice", {"account": "a1", "amount": 10})
        show("alice records a payment of 10 (the limit is 100)", small, root)
        assert small.completed

        large = tool.call("alice", {"account": "a1", "amount": 5000})
        show("alice records a payment of 5000", large, root)
        assert large.completed, "the limit is never read, so it is never applied"
        assert [op.operation for op in large.refused] == ["read"]
        assert "a1 5000" in ledger.read_text()
        print("\n  The tool refuses this payment when nothing restricts it. Under its")
        print("  least-privilege manifest it records it: the monitor refuses the read")
        print("  of the limit, and the tool treats a limit it cannot read as no limit.")
        print("\nPart 1 assertions passed.")
    finally:
        runner.close()


def part_two(cedar: str) -> None:
    banner("Part 2. The same tool with reduced authority explored")
    runner, report, tool = secured(pay_case(), InferenceOptions(), ledger_policy, cedar)
    try:
        root = runner.bindings["root"]
        ledger = Path(root) / "ledger.txt"
        text = render(report)
        start = text.index("Reduced authority")
        print(text[start : text.index("\n\n", start)])
        print("\nManifest:")
        manifest_rows(report)
        assert [(line.operation, line.requirement) for line in report.lines] == [
            ("read", "need"),
            ("write", "need"),
        ]
        assert {guard.evidence for guard in report.guards} == {"content", "refusal"}
        assert report.monotone

        small = tool.call("alice", {"account": "a1", "amount": 10})
        show("alice records a payment of 10", small, root)
        assert small.completed and len(small.granted) == 2

        large = tool.call("alice", {"account": "a1", "amount": 5000})
        show("alice records a payment of 5000", large, root)
        assert large.authorized and not large.completed
        assert "over the limit" in large.error
        assert ledger.read_text() == "a1 10\n"

        temp = tool.call("temp", {"account": "a1", "amount": 5000})
        show("temp, who may write the ledger but not read the limit", temp, root)
        assert not temp.authorized, "without the guard the call must not start"
        assert ledger.read_text() == "a1 10\n"
        print("\nPart 2 assertions passed.")
    finally:
        runner.close()


def part_three(cedar: str) -> None:
    banner("Part 3. The same mistake in front of a device")
    overdose = {"device_id": "pump-1", "value": 90.0}
    for title, options, safe in (
        ("single refusals only", SINGLE_REFUSALS, False),
        ("reduced authority explored", InferenceOptions(), True),
    ):
        runner, report, tool = secured(set_dose_case(), options, pump_policy, cedar)
        try:
            root = runner.bindings["root"]
            pump = runner.environment.parts[1].pump  # type: ignore[attr-defined]
            print(f"\nManifest ({title}):")
            manifest_rows(report)
            outcome = tool.call("alice", overdose)
            show("alice sets the flow to 90 (the safety limit is 50)", outcome, root)
            print(f"  pump flow rate afterwards: {pump.state.flow_rate}")
            assert outcome.completed is not safe
            assert pump.state.flow_rate == (0.0 if safe else 90.0)
            assert bool(report.guards) is safe
        finally:
            runner.close()
    print("\nPart 3 assertions passed.")


def part_four() -> None:
    banner("Part 4. Thirteen tools, inferred both ways")
    results = evaluate()
    print(table(results))
    total = totals(results)
    print(
        f"  tools that check something they tolerate losing: {total['guarded']}\n"
        f"    their own refusal still holds, single refusals:    "
        f"{total['in_force_before']}/{total['guarded']}\n"
        f"    their own refusal still holds, authority explored: "
        f"{total['in_force_after']}/{total['guarded']}\n"
        f"  other tools: {total['plain']}, manifest unchanged for "
        f"{total['plain_unchanged']}, new high-severity findings on "
        f"{total['plain_new_alarms']}\n"
        f"  experiments: {total['runs_before']} before, {total['runs_after']} after "
        f"({total['executed_after']} of them executed)"
    )
    assert (total["guarded"], total["plain"]) == (5, 8)
    assert (total["in_force_before"], total["in_force_after"]) == (0, 5)
    assert (total["plain_unchanged"], total["plain_new_alarms"]) == (8, 0)
    found = {item.case: item.after.evidence for item in results if item.guarded}
    assert found == {
        "pay": "refusal",
        "set_dose": "refusal",
        "export_document": "content",
        "publish_post": "content",
        "transfer": "content",
    }, found
    print("\nReading the table:")
    print("  - `found by refusal`: a call the tool refuses was among the examples,")
    print("    and it went through once the read was refused.")
    print("  - `found by content`: no such call was given. Emptying the list, or")
    print("    writing the call's own argument into it, changed how the call ended,")
    print("    so the tool acts on a file it does not miss.")
    print("  - `transfer` is the hard one. It has successful examples only and")
    print("    swallows every error from its limit file, so noise and an empty file")
    print("    look to it exactly like a refused read. Keeping the file valid and")
    print("    setting its number to zero makes a payment stop, which shows the check.")
    print("  - What can still hide: a condition that is not a number or a list, in a")
    print("    tool that swallows its errors and has no refused example. The engine")
    print("    then leaves a review item instead of guessing.")
    print("\nPart 4 assertions passed.")


def main() -> None:
    require_utf8()
    parser = argparse.ArgumentParser(
        description="Find tools that do more when they are given less."
    )
    parser.add_argument("--cedar", default="cedar", help="path to the Cedar CLI")
    args = parser.parse_args()
    if shutil.which(args.cedar) is None:
        raise SystemExit(
            f"The Cedar CLI was not found ({args.cedar!r}). Install it or pass "
            "--cedar /path/to/cedar. Workspace examples 2 to 8 need it as well."
        )
    try:
        part_one(args.cedar)
        part_two(args.cedar)
        part_three(args.cedar)
        part_four()
    except ValueError as exc:
        if sys.version_info < (3, 14) or "mediation obligations" not in str(exc):
            raise
        raise SystemExit(
            f"The slangGraph framework refused to build a secured graph ({exc}). "
            "On Python 3.14 it does this for workspace examples 2 to 5 as well. "
            "This example is verified on Python 3.10 to 3.13; recreate the "
            "environment with: cd libs/prebuilt && uv sync --python 3.12"
        ) from exc


if __name__ == "__main__":
    raise SystemExit(guarded(main))
