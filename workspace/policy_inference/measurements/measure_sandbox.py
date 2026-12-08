"""What the kernel sandbox costs per call.

Three figures:

1. the confinement alone: fork, close inherited descriptors, Landlock and the
   socket filter, an empty body, the reply, and the wait, as the median of 300
   runs in a process that has loaded the framework and the package;
2. a secured call through the agent graph (Cedar, the monitor) for a read and
   for a write, with and without the sandbox, as the median of 40 calls,
   repeated three times;
3. peak resident memory of the agent process after those calls.

Run from the repository root:

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_sandbox.py
"""

from __future__ import annotations

import resource
import shutil
import statistics
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "workspace"))

from policy_inference import Runner, SandboxPolicy, infer  # noqa: E402
from policy_inference.demo.cases import CASES  # noqa: E402
from policy_inference.demo.fallback_cases import pay_case  # noqa: E402
from policy_inference.demo.harness import SecuredTool  # noqa: E402
from policy_inference.sandbox import Confinement, run_confined, support  # noqa: E402


def median_ms(samples: list[float]) -> float:
    return statistics.median(samples) * 1000


def confinement_alone(runs: int = 300) -> float:
    samples = []
    for _ in range(runs):
        started = time.perf_counter()
        run_confined(lambda: {"status": "ok"}, Confinement())
        samples.append(time.perf_counter() - started)
    return median_ms(samples)


def secured_calls(case, arguments, cedar: str, calls: int = 40, repeats: int = 3):
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        actions = sorted({(line.class_name, line.operation) for line in report.lines})
        policy = "\n".join(
            'permit (principal == slangGraph::User::"alice", '
            f'action == slangGraph::Action::"{c}::{o}", resource);'
            for c, o in actions
        )
        bound = {
            key: value.replace("${root}", runner.bindings["root"])
            if isinstance(value, str)
            else value
            for key, value in arguments.items()
        }
        figures = {}
        for label, sandbox in (("monitor", None), ("sandbox", SandboxPolicy())):
            secured = SecuredTool(runner, report, policy, cedar=cedar, sandbox=sandbox)
            medians = []
            for _ in range(repeats):
                samples = []
                for _ in range(calls):
                    started = time.perf_counter()
                    outcome = secured.call("alice", dict(bound))
                    samples.append(time.perf_counter() - started)
                    assert outcome.completed, outcome.error
                medians.append(median_ms(samples))
            figures[label] = (min(medians), max(medians))
        return figures
    finally:
        runner.close()


def main() -> None:
    print("kernel layer:", support().describe())
    print(f"confinement alone: {confinement_alone():.2f} ms (median of 300)")
    cedar = shutil.which("cedar")
    read_case = CASES["read_file"]()
    read = secured_calls(read_case, dict(read_case.examples[0].args), cedar)
    write = secured_calls(pay_case(), {"account": "a1", "amount": 10}, cedar)
    for name, figures in (("read (read_file)", read), ("write (pay)", write)):
        for label, (low, high) in figures.items():
            print(f"secured call, {name:17s} {label:8s} {low:.1f} to {high:.1f} ms")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"peak resident memory of the agent process: {peak:.1f} MiB")


if __name__ == "__main__":
    main()
