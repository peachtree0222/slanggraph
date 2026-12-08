"""Memory and idle-hook cost, for the paper's cost table.

Each mode runs in its own process so that peak resident size is that mode's.

    MODE in: import | agent-framework | agent-monitor | agent-guard | hook | overhead

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_memory.py MODE

`import`           loads the framework and the package and does nothing else;
`agent-*`          builds one secured graph and makes 40 calls through it;
`hook`             times opening a file before and after the audit hook is
                   installed, with no monitoring session active;
`overhead`         per-tool cost of the enforcing monitor with quartiles.
"""

from __future__ import annotations

import json
import os
import resource
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "workspace"))

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode  # noqa: E402
from langgraph.prebuilt.security import (  # noqa: E402
    Confidentiality,
    Principal,
    cedar_security,
    with_principal,
)
from policy_inference import (  # noqa: E402
    BoundTool,
    DirectoryEnvironment,
    Example,
    FlowGuard,
    InferenceOptions,
    LabelRule,
    ResourceLabels,
    Runner,
    ToolCase,
    infer,
    monitored_cedar_security,
    session_security,
)
from policy_inference import monitor as monitor_module  # noqa: E402
from policy_inference.demo.cases import CASES, build_read_file  # noqa: E402
from policy_inference.monitor import Mode, MonitorSession, activate  # noqa: E402
from policy_inference.runner import scoped_invoke  # noqa: E402


def peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def agent(mode: str) -> None:
    world = DirectoryEnvironment({"docs/a.txt": "alpha\n", "docs/b.txt": "beta\n"})
    case = ToolCase(
        name="read_file",
        environment=lambda: world,
        build=build_read_file,
        examples=[
            Example("a", {"path": "${root}/docs/a.txt"}),
            Example("b", {"path": "${root}/docs/b.txt"}),
        ],
    )
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        root = runner.bindings["root"]
        world.reset()
        policy = f"""
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"fs::read",
  resource
) when {{ resource.selector like {json.dumps(root + "/docs/*")} }};
"""
        tool = runner.tool
        if mode == "agent-framework":
            security = cedar_security(tool, policy=policy, manifest=report.manifest_body())
        elif mode == "agent-monitor":
            security = monitored_cedar_security(
                tool,
                manifest=report.manifest_body(),
                classes=report.classes_text(),
                policy=policy,
                probes=runner.probes,
                owner_ceiling=report.owner_ceiling(),
            )
        else:
            guard = FlowGuard(
                ResourceLabels([LabelRule("fs", f"{root}/docs/*", Confidentiality.INTERNAL)])
            )
            security = session_security(
                [BoundTool.from_inference(runner, report)], policy=policy, guard=guard
            )
        builder = StateGraph(MessagesState)
        builder.add_node("tools", ToolNode([tool]))
        builder.add_edge(START, "tools")
        graph = builder.compile(security=security)
        config = with_principal(
            {}, Principal("alice", frozenset(), frozenset(), "bench"), modules=security.modules
        )
        for index in range(40):
            request = {"name": tool.name, "args": {"path": f"{root}/docs/a.txt"}, "id": f"c{index}"}
            state = graph.invoke(
                {"messages": [AIMessage(content="", tool_calls=[request])]}, config=config
            )
            assert getattr(state["messages"][-1], "status", None) != "error"
    finally:
        runner.close()
    print(f"{mode:16s} peak resident size {peak_mb():7.1f} MB")


def hook() -> None:
    directory = tempfile.mkdtemp(prefix="hook-cost-")
    path = os.path.join(directory, "f.txt")
    Path(path).write_text("x")

    def per_open(count: int = 100_000) -> float:
        started = time.perf_counter()
        for _ in range(count):
            with open(path):
                pass
        return (time.perf_counter() - started) / count * 1e9

    before = min(per_open() for _ in range(5))
    monitor_module.install()
    after = min(per_open() for _ in range(5))
    os.remove(path)
    os.rmdir(directory)
    print(
        f"open and close a file: {before:.0f} ns before the hook is installed, "
        f"{after:.0f} ns after (no session active): +{after - before:.0f} ns"
    )


def overhead(iterations: int = 500) -> None:
    print(f"{'tool':16s} {'unmonitored us (q1-q3)':>26s} {'enforced us (q1-q3)':>26s} {'added':>8s} {'relative':>9s}")
    for name, make in CASES.items():
        case = make()
        runner = Runner(case)
        try:
            report = infer(case, runner=runner, options=InferenceOptions(check_fidelity=False))
            example = case.examples[0]
            arguments = example.bound(runner.bindings)
            kept = next(a.kept for a in report.analyses if a.example.name == example.name)

            class Idle:
                def __enter__(self) -> None:
                    return None

                def __exit__(self, *_: object) -> None:
                    return None

            def timed(enter) -> list[float]:
                samples = []
                for _ in range(iterations):
                    runner.environment.reset()
                    started = time.perf_counter()
                    scoped_invoke(runner.tool, arguments, enter)
                    samples.append((time.perf_counter() - started) * 1e6)
                return samples

            timed(Idle)
            plain = timed(Idle)
            enforced = timed(
                lambda: activate(MonitorSession(runner.probes, mode=Mode.ENFORCE, allowed=kept))
            )
        finally:
            runner.close()

        def spread(samples: list[float]) -> tuple[float, float, float]:
            q1, median, q3 = statistics.quantiles(samples, n=4)
            return median, q1, q3

        p, p1, p3 = spread(plain)
        e, e1, e3 = spread(enforced)
        print(
            f"{name:16s} {p:9.1f} ({p1:6.1f}-{p3:6.1f}) {e:9.1f} ({e1:6.1f}-{e3:6.1f}) "
            f"{e - p:8.1f} {100 * (e - p) / p:8.0f}%"
        )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "import":
        print(f"{mode:16s} peak resident size {peak_mb():7.1f} MB")
    elif mode.startswith("agent-"):
        agent(mode)
    elif mode == "hook":
        hook()
    elif mode == "overhead":
        overhead()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
