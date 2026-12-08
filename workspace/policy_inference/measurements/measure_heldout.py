"""Held-out calls: infer a manifest without one example, then test that example.

For every tool and every benign example call, the manifest is inferred from the
remaining examples only. The held-out call is then judged against that
manifest:

- rejected: the framework refuses to construct a grant for the call;
- insufficient: under the grant the manifest predicts, the call does not end
  as it does unrestricted (it fails, returns something else, or loses an
  effect the caller asked for);
- over-granted: the call ends as it does unrestricted, but the predicted grant
  holds an operation the call does not perform;
- exact: the call ends as it does unrestricted and the grant holds only
  operations it performs.

Run from the repository root:

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_heldout.py
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "workspace"))

from policy_inference import Runner, infer  # noqa: E402
from policy_inference.ablation import same_outcome  # noqa: E402
from policy_inference.demo import cases as C  # noqa: E402
from policy_inference.demo.fallback_cases import FALLBACK_CASES  # noqa: E402
from policy_inference.enforcement import MonitorEnforcer  # noqa: E402
from policy_inference.manifest_tools import Rejected, parse_document, predict  # noqa: E402
from policy_inference.monitor import Mode  # noqa: E402

ORIGINS = {
    "customer_brief": "this study",
    "read_file": "instructor example",
    "control_pump": "instructor example",
    "greet": "instructor example",
    "read_under": "vulnerable tool",
    "write_under": "vulnerable tool",
    "lookup_account": "vulnerable tool",
}


def all_cases():
    seven = [
        C.customer_brief_case,
        C.read_file_case,
        C.control_pump_case,
        C.greet_case,
        C.read_under_case,
        C.write_under_case,
        C.lookup_account_case,
    ]
    return [make() for make in seven] + [item.make() for item in FALLBACK_CASES]


def judge(case, held_out):
    rest = [example for example in case.examples if example.name != held_out.name]
    reduced = replace(case, examples=rest)
    runner = Runner(reduced)
    try:
        report = infer(reduced, runner=runner)
        unrestricted = runner.run(held_out)
        if not report.lines:
            # An empty manifest requests nothing, so the grant is empty.
            predicted = frozenset()
        else:
            manifest = parse_document(report.document(), MonitorEnforcer(runner.probes))
            runner.environment.reset()
            predicted = predict(manifest, report.tool, held_out.bound(runner.bindings))
            if isinstance(predicted, Rejected):
                return "rejected", predicted.reason
        enforced = runner.run(held_out, mode=Mode.ENFORCE, allowed=predicted)
        # Effects the caller asked for are changes to resources the grant names.
        named = {op.resource for op in predicted}
        if not unrestricted.ok:
            return "insufficient", "the held-out call fails even when unrestricted"
        if not same_outcome(unrestricted, enforced, named):
            return "insufficient", enforced.error or "result or effect differs"
        surplus = sorted(predicted - unrestricted.ops)
        if surplus:
            return "over-granted", str(surplus[0])
        return "exact", ""
    finally:
        runner.close()


def main() -> None:
    totals: dict[str, int] = {}
    by_origin: dict[str, dict[str, int]] = {}
    print(f"{'tool':18s} {'held-out call':16s} {'inferred from':>13s}  verdict")
    for case in all_cases():
        for held_out in case.examples:
            if len(case.examples) < 2:
                continue
            verdict, detail = judge(case, held_out)
            origin = ORIGINS.get(case.name, "this study")
            totals[verdict] = totals.get(verdict, 0) + 1
            by_origin.setdefault(origin, {}).setdefault(verdict, 0)
            by_origin[origin][verdict] += 1
            shown = f"{verdict}" + (f"  ({detail[:70]})" if detail else "")
            print(f"{case.name:18s} {held_out.name:16s} {len(case.examples) - 1:>9d} call(s)  {shown}")
    count = sum(totals.values())
    print()
    for origin, verdicts in by_origin.items():
        print(f"{origin:20s} " + ", ".join(f"{k} {v}" for k, v in sorted(verdicts.items())))
    print(f"{'all':20s} " + ", ".join(f"{k} {v}" for k, v in sorted(totals.items())) + f"  of {count} held-out calls")


if __name__ == "__main__":
    main()
