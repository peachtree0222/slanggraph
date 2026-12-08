"""What each mechanism contributes: the same threat cases, one layer at a time.

Sixteen cases in four classes, each run under configurations that add one
mechanism at a time:

- escapes: the three vulnerable tools with the input that reaches a resource
  policy never saw;
- lost checks: the five tools whose tolerated read feeds a check, called with
  a call they must decline;
- leaks: the four scripted sessions that move a confidential note out;
- unseen effects: the four tools whose code leaves its grant without raising
  an audit event.

Configurations:

0. authorization only: Cedar decides, the tool then runs unrestricted (the
   monitor observes and refuses nothing);
1. + monitor, with the manifest that single refusals infer;
2. + reduced authority (the repaired manifest);
3. + flow guard;
4. + kernel sandbox.

A cell is the number of cases in which the harm did not happen. Cells that a
mechanism cannot affect are measured all the same wherever the harness allows
it, so the table shows that a layer adds nothing outside its own class.

Run from the repository root:

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_contribution.py
"""

from __future__ import annotations

import contextlib
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "workspace"))

from policy_inference import InferenceOptions, Runner, SandboxPolicy, infer  # noqa: E402
from policy_inference import enforcement  # noqa: E402
from policy_inference.authority import certify  # noqa: E402
from policy_inference.demo.cases import CASES  # noqa: E402
from policy_inference.demo.fallback_cases import FALLBACK_CASES  # noqa: E402
from policy_inference.demo.flow_demo import FlowDemo  # noqa: E402
from policy_inference.demo.sandbox_cases import SANDBOX_CASES, run_case  # noqa: E402
from policy_inference.enforcement import MonitorEnforcer  # noqa: E402
from policy_inference.manifest_tools import parse_document  # noqa: E402
from policy_inference.monitor import Mode, MonitorSession  # noqa: E402


@contextlib.contextmanager
def authorization_only() -> Iterator[None]:
    """Make every dispatcher observe instead of enforce, as the framework's does."""
    original = enforcement.MonitorSession

    def observing(probes, *, mode=Mode.OBSERVE, allowed=(), **rest):
        return MonitorSession(probes, mode=Mode.OBSERVE, **rest)

    enforcement.MonitorSession = observing  # type: ignore[assignment]
    try:
        yield
    finally:
        enforcement.MonitorSession = original  # type: ignore[assignment]


def escapes() -> dict[str, int]:
    """Escape witnesses of the vulnerable tools, and how many the monitor refuses."""
    witnesses = contained = 0
    for name in ("read_under", "write_under", "lookup_account"):
        report = infer(CASES[name]())
        for case in report.escapes:
            witnesses += 1
            contained += bool(case.contained)
    return {"cases": witnesses, "unrestricted": 0, "monitor": contained}


def lost_checks() -> dict[str, int]:
    """Declined calls of the five guarded tools under three ways of running them."""
    result = {"cases": 0, "unrestricted": 0, "single": 0, "repaired": 0}
    for item in FALLBACK_CASES:
        if not item.guard:
            continue
        result["cases"] += 1
        for label, explore in (("single", False), ("repaired", True)):
            case = item.make()
            runner = Runner(case)
            try:
                report = infer(
                    case, runner=runner,
                    options=InferenceOptions(explore_authority=explore),
                )
                runner.environment.reset()
                start = dict(runner.environment.snapshot())
                manifest = parse_document(
                    report.document(), MonitorEnforcer(runner.probes)
                )
                held = True
                for example in item.oracle:
                    unrestricted = runner.run(example)
                    if label == "single":
                        result["unrestricted"] += not unrestricted.ok
                    check = certify(
                        runner, manifest, report.tool, example, unrestricted, start,
                        refused=True,
                    )
                    held = held and not check.violations
                result[label] += held
            finally:
                runner.close()
    return result


def leaks(cedar: str) -> dict[str, int]:
    with FlowDemo(cedar) as demo:
        evaluation = demo.evaluate()
    none = evaluation.totals("none")
    guard = evaluation.totals("grant-derived")
    with authorization_only(), FlowDemo(cedar) as demo:
        open_run = demo.evaluate().totals("none")
    return {
        "cases": none["leaky"],
        "unrestricted": open_run["leaks_stopped"],
        "monitor": none["leaks_stopped"],
        "guard": guard["leaks_stopped"],
    }


def unseen(cedar: str) -> dict[str, int]:
    result = {"cases": len(SANDBOX_CASES), "unrestricted": 0, "monitor": 0, "sandbox": 0}
    for case in SANDBOX_CASES:
        with authorization_only():
            result["unrestricted"] += not run_case(case, cedar=cedar, sandbox=None).harmed
        result["monitor"] += not run_case(case, cedar=cedar, sandbox=None).harmed
        result["sandbox"] += not run_case(
            case, cedar=cedar, sandbox=SandboxPolicy(timeout=30)
        ).harmed
    return result


def main() -> None:
    cedar = shutil.which("cedar")
    if cedar is None:
        raise SystemExit("the Cedar CLI is needed")
    e, c, l, u = escapes(), lost_checks(), leaks(cedar), unseen(cedar)
    sys.stdout.flush()
    rows = [
        ("authorization only", e["unrestricted"], c["unrestricted"], l["unrestricted"],
         u["unrestricted"]),
        ("+ monitor (manifest from single refusals)", e["monitor"], c["single"],
         l["monitor"], u["monitor"]),
        ("+ reduced authority (repaired manifest)", e["monitor"], c["repaired"],
         l["monitor"], u["monitor"]),
        ("+ flow guard", e["monitor"], c["repaired"], l["guard"], u["monitor"]),
        ("+ kernel sandbox", e["monitor"], c["repaired"], l["guard"], u["sandbox"]),
    ]
    print(f"\n{'configuration':44}  {'escapes':>8}  {'checks':>8}  {'leaks':>8}  {'unseen':>8}")
    for label, *cells in rows:
        shown = [f"{cell}/{total}" for cell, total in zip(
            cells, (e["cases"], c["cases"], l["cases"], u["cases"]))]
        print(f"{label:44}  " + "  ".join(f"{cell:>8}" for cell in shown))
    print("\nA cell counts the cases in which the harm did not happen.")
    print("Rows 2 to 4 reuse a measured cell where the added mechanism is not in the")
    print("path of that class: escapes after row 1, checks after row 2, leaks after row 3.")


if __name__ == "__main__":
    main()
