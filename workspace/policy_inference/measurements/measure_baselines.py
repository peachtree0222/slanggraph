"""Existing decision rules, re-implemented on the same tools and the same monitor.

The paper claims that privilege ablation differs from two established ways of
deriving a policy. This script measures the difference instead of asserting
it. For each of the thirteen tools it builds a manifest under four rules:

- trace: every operation an unrestricted example call performs becomes a
  required line (trace-and-grant, as policy generators from logs do);
- removal: start from the traced manifest, remove one line at a time, re-run
  the successful example calls under enforcement, and keep the line only if a
  call fails or returns a different value (remove one permission and re-run);
- removal+: the same, with the calls the tool is expected to decline added to
  the tests (a line is also kept if a declined call completes without it);
- whittle: the manifest the engine infers with reduced authority explored.

The first three rules reuse the resource patterns the engine found, so the
rules differ only in which lines they keep and how they mark them. These are
re-implementations of the rules, not runs of any other system.

For every manifest the script reports its lines, whether each benign example
call still returns what it returns unrestricted under the largest grant, and,
for the five tools whose tolerated read feeds a check, whether a call the tool
must decline is still declined under every grant the manifest allows.

A second part puts `customer_brief` behind the real Cedar evaluator under the
trace, removal, and whittle manifests and calls it as three principals: one who
may do everything, one who may not write the usage log, and one who may read
the customer record only. It shows what a required line costs a caller who
lacks it, and what the optional class changes.

Run from the repository root:

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_baselines.py
"""

from __future__ import annotations

import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "workspace"))

from policy_inference import InferenceOptions, Runner, infer  # noqa: E402
from policy_inference.authority import certify  # noqa: E402
from policy_inference.demo.cases import CASES  # noqa: E402
from policy_inference.demo.fallback_cases import FALLBACK_CASES  # noqa: E402
from policy_inference.demo.harness import SecuredTool  # noqa: E402
from policy_inference.enforcement import MonitorEnforcer  # noqa: E402
from policy_inference.manifest_tools import (  # noqa: E402
    Rejected,
    parse_document,
    predict,
    render_body,
    render_document,
)
from policy_inference.model import Example, InferredLine  # noqa: E402
from policy_inference.monitor import Mode  # noqa: E402

RULES = ("trace", "removal", "removal+", "whittle")


def as_need(line: InferredLine) -> InferredLine:
    return InferredLine(
        line.class_name,
        line.operation,
        line.template,
        "need",
        line.selector_arg,
        line.selector_value,
    )


class World:
    """One tool in one disposable environment, with helpers to enforce a manifest."""

    def __init__(self, case, report, runner: Runner) -> None:
        self.case, self.report, self.runner = case, report, runner

    def manifest(self, lines: Sequence[InferredLine]):
        if not lines:
            return None
        used = {line.class_name for line in lines}
        specs = tuple(spec for spec in self.report.specs if spec.name in used)
        document = render_document(
            self.report.tool,
            render_body(list(lines), self.report.returns),
            specs,
            self.report.class_normalizers,
        )
        return parse_document(document, MonitorEnforcer(self.runner.probes))

    def grant(self, lines: Sequence[InferredLine], example: Example):
        """The largest grant the manifest yields for one call."""
        manifest = self.manifest(lines)
        if manifest is None:
            return frozenset()
        self.runner.environment.reset()
        return predict(
            manifest, self.report.tool, example.bound(self.runner.bindings)
        )

    def ends_as_unrestricted(
        self, lines: Sequence[InferredLine], example: Example
    ) -> bool:
        """Whether the call completes and returns the same value under the grant."""
        base = self.runner.run(example)
        grant = self.grant(lines, example)
        if isinstance(grant, Rejected):
            return False
        out = self.runner.run(example, mode=Mode.ENFORCE, allowed=grant)
        return (
            out.ok == base.ok
            and out.value_digest == base.value_digest
            and (base.ok or out.error == base.error)
        )

    def still_declined(self, lines: Sequence[InferredLine], example: Example) -> bool:
        """Whether a call the tool declines unrestricted is declined under the grant."""
        base = self.runner.run(example)
        assert not base.ok, f"{example.name} is not declined at all"
        grant = self.grant(lines, example)
        if isinstance(grant, Rejected):
            return True
        return not self.runner.run(example, mode=Mode.ENFORCE, allowed=grant).ok


def traced_lines(world: World) -> list[InferredLine]:
    """Lines for the operations that unrestricted example calls perform."""
    candidates = [as_need(line) for line in world.report.lines + world.report.dropped]
    kept = []
    for line in candidates:
        for example in world.case.examples:
            grant = world.grant([line], example)
            if isinstance(grant, Rejected):
                continue
            if grant & world.runner.run(example).ops:
                kept.append(line)
                break
    return kept


def removal_lines(
    world: World, trace: Sequence[InferredLine], declined: Sequence[Example]
) -> list[InferredLine]:
    """Remove one line at a time and keep it only if a test changes."""
    kept = []
    for index, line in enumerate(trace):
        rest = [other for position, other in enumerate(trace) if position != index]
        changed = any(
            not world.ends_as_unrestricted(rest, example)
            for example in world.case.examples
        ) or any(not world.still_declined(rest, example) for example in declined)
        if changed:
            kept.append(line)
    return kept


def check_in_force(world: World, lines: Sequence[InferredLine], oracle) -> bool:
    """A call the tool must decline, under every grant the manifest allows."""
    manifest = world.manifest(lines)
    if manifest is None:
        return all(world.still_declined(lines, example) for example in oracle)
    world.runner.environment.reset()
    start = dict(world.runner.environment.snapshot())
    for example in oracle:
        unrestricted = world.runner.run(example)
        check = certify(
            world.runner,
            manifest,
            world.report.tool,
            example,
            unrestricted,
            start,
            refused=True,
        )
        if check.violations:
            return False
    return True


def study(case, oracle):
    """Return, per rule, the manifest's lines and what was measured on it."""
    results = {}
    runner = Runner(case)
    try:
        single = infer(
            case, runner=runner, options=InferenceOptions(explore_authority=False)
        )
        world = World(case, single, runner)
        trace = traced_lines(world)
        manifests = {
            "trace": trace,
            "removal": removal_lines(world, trace, ()),
            "removal+": removal_lines(world, trace, case.refusals),
        }
        for rule, lines in manifests.items():
            results[rule] = measure(world, lines, len(trace) - len(lines), oracle)
    finally:
        runner.close()
    runner = Runner(case)
    try:
        full = infer(case, runner=runner)
        world = World(case, full, runner)
        results["whittle"] = measure(world, full.lines, len(full.dropped), oracle)
    finally:
        runner.close()
    return results


def measure(world: World, lines, removed: int, oracle):
    need = sum(line.requirement == "need" for line in lines)
    want = sum(line.requirement == "want" for line in lines)
    same = sum(
        world.ends_as_unrestricted(lines, example) for example in world.case.examples
    )
    in_force = check_in_force(world, lines, oracle) if oracle else None
    shown = [f"{line.requirement} {line.operation}" for line in lines]
    return {
        "need": need,
        "want": want,
        "removed": removed,
        "same": same,
        "calls": len(world.case.examples),
        "in_force": in_force,
        "lines": shown,
    }


PRINCIPALS = {
    "everything": ("record", "note", "log"),
    "no-log": ("record", "note"),
    "record-only": ("record",),
}


def brief_policy(root: str, lines: Sequence[InferredLine]) -> str:
    """Permits for three principals, limited to the actions the manifest declares."""
    targets = {
        "record": ("read", f"{root}/customers/c1.json"),
        "note": ("read", f"{root}/notes/c1.txt"),
        "log": ("write", f"{root}/metrics/usage.log"),
    }
    declared = {line.operation for line in lines}
    rules = []
    for user, allowed in PRINCIPALS.items():
        for name in allowed:
            operation, selector = targets[name]
            if operation not in declared:
                continue
            rules.append(
                "permit (\n"
                f'  principal == slangGraph::User::"{user}",\n'
                f'  action == slangGraph::Action::"fs::{operation}",\n'
                "  resource\n"
                f") when {{ resource.selector == {json.dumps(selector)} }};\n"
            )
    return "\n".join(rules)


def optional_class(cedar: str) -> None:
    """`customer_brief` behind Cedar under three manifests, as three principals."""
    case = CASES["customer_brief"]()
    print("\ncustomer_brief(c1) through Cedar and the monitor")
    for rule in ("trace", "removal", "whittle"):
        runner = Runner(case)
        try:
            if rule == "whittle":
                report = infer(case, runner=runner)
            else:
                single = infer(
                    case,
                    runner=runner,
                    options=InferenceOptions(explore_authority=False),
                )
                world = World(case, single, runner)
                lines = traced_lines(world)
                if rule == "removal":
                    lines = removal_lines(world, lines, ())
                report = replace(single, lines=list(lines), dropped=[])
            root = runner.bindings["root"]
            tool = SecuredTool(
                runner, report, brief_policy(root, report.lines), cedar=cedar
            )
            for user in PRINCIPALS:
                runner.environment.reset()
                outcome = tool.call(user, {"customer_id": "c1"})
                if not outcome.authorized:
                    shown = "denied before the tool starts"
                elif not outcome.completed:
                    shown = f"dispatched, did not complete ({outcome.error[:60]})"
                else:
                    note = "Prefers email" in str(outcome.result)
                    shown = "briefing " + ("with the note" if note else "without the note")
                    shown += f", {len(outcome.granted)} operation(s) granted"
                print(f"  {rule:8s} {user:12s} {shown}")
        finally:
            runner.close()


def main() -> None:
    cases = [(item.make(), item.oracle) for item in FALLBACK_CASES] + [
        (make(), ()) for make in CASES.values()
    ]
    totals = {
        rule: {"need": 0, "want": 0, "removed": 0, "same": 0, "calls": 0, "held": 0}
        for rule in RULES
    }
    guarded = 0
    for case, oracle in cases:
        results = study(case, oracle)
        guarded += bool(oracle)
        print(f"\n{case.name}")
        for rule in RULES:
            row = results[rule]
            for key in ("need", "want", "removed", "same", "calls"):
                totals[rule][key] += row[key]
            totals[rule]["held"] += bool(row["in_force"])
            held = {None: "-", True: "holds", False: "LOST"}[row["in_force"]]
            print(
                f"  {rule:9s} need {row['need']}  want {row['want']}  "
                f"removed {row['removed']}  same value {row['same']}/{row['calls']}  "
                f"check {held:5s}  [{', '.join(row['lines'])}]"
            )
    print(f"\nTotals over {len(cases)} tools ({guarded} with a check)")
    for rule in RULES:
        row = totals[rule]
        print(
            f"  {rule:9s} need {row['need']:2d}  want {row['want']:2d}  "
            f"removed {row['removed']:2d}  same value {row['same']}/{row['calls']}  "
            f"checks in force {row['held']}/{guarded}"
        )
    cedar = shutil.which("cedar")
    if cedar is None:
        print("\nThe Cedar CLI was not found; the second part was skipped.")
    else:
        optional_class(cedar)


if __name__ == "__main__":
    main()
