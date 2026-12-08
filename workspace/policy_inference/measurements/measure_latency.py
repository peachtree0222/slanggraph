"""End-to-end latency of one secured tool call, for the paper's overhead table.

Two tools are measured: `read_file`, whose manifest has a read line only, and
`save_text`, whose manifest has an effect line, so that the flow guard's
mandatory rule is actually generated and evaluated.

Three configurations of the same tool, manifest, and Cedar policy:

- framework: the framework's own `cedar_security` (Cedar decides, the tool
  is then trusted to honor its grant);
- monitor:   `monitored_cedar_security` (Cedar decides, the audit-hook
  monitor enforces the grant);
- guard:     `session_security` with a `FlowGuard` (as `monitor`, plus the
  label hook, the generated mandatory rule, and the dispatch-time check).

Run from the repository root:

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_latency.py
"""

from __future__ import annotations

import json
import statistics
import sys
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
    LabelRule,
    ResourceLabels,
    Runner,
    ToolCase,
    infer,
    monitored_cedar_security,
    session_security,
)
from policy_inference.demo.cases import build_read_file  # noqa: E402
from policy_inference.demo.flow_demo import build_save_text  # noqa: E402

CALLS = 40


def graph_for(tool, security):
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([tool]))
    builder.add_edge(START, "tools")
    return builder.compile(security=security)


def time_calls(graph, security, name, arguments) -> list[float]:
    config = with_principal(
        {}, Principal("alice", frozenset(), frozenset(), "bench"), modules=security.modules
    )
    samples = []
    for index in range(CALLS + 3):
        request = {"name": name, "args": arguments, "id": f"call-{index}"}
        started = time.perf_counter()
        state = graph.invoke(
            {"messages": [AIMessage(content="", tool_calls=[request])]}, config=config
        )
        elapsed = time.perf_counter() - started
        message = state["messages"][-1]
        assert getattr(message, "status", None) != "error", message.content
        if index >= 3:  # the first calls warm caches
            samples.append(elapsed * 1000)
    return samples


def count_processes(graph, security, name, arguments) -> int:
    """Processes started while one secured call is handled (all are Cedar)."""
    import subprocess

    started = 0
    original = subprocess.run

    def counting(*args, **kwargs):
        nonlocal started
        started += 1
        return original(*args, **kwargs)

    config = with_principal(
        {}, Principal("alice", frozenset(), frozenset(), "bench"), modules=security.modules
    )
    subprocess.run = counting
    try:
        graph.invoke(
            {
                "messages": [
                    AIMessage(content="", tool_calls=[{"name": name, "args": arguments, "id": "count"}])
                ]
            },
            config=config,
        )
    finally:
        subprocess.run = original
    return started


def measure(label: str, build, examples, arguments_of, action: str) -> None:
    world = DirectoryEnvironment({"docs/a.txt": "alpha\n", "docs/b.txt": "beta\n"})
    case = ToolCase(name=label, environment=lambda: world, build=build, examples=examples)
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        root = runner.bindings["root"]
        world.reset()
        policy = f"""
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"{action}",
  resource
) when {{ resource.selector like {json.dumps(root + "/docs/*")} }};
"""
        arguments = arguments_of(root)
        tool = runner.tool

        try:
            plain = cedar_security(tool, policy=policy, manifest=report.manifest_body())
        except Exception as exc:  # the framework's built-in file class has no `write`
            plain = None
            skipped = f"{type(exc).__name__}: {str(exc).split(': ', 1)[-1]}"
        monitored = monitored_cedar_security(
            tool,
            manifest=report.manifest_body(),
            classes=report.classes_text(),
            policy=policy,
            probes=runner.probes,
            owner_ceiling=report.owner_ceiling(),
        )
        guard = FlowGuard(
            ResourceLabels([LabelRule("fs", f"{root}/docs/*", Confidentiality.INTERNAL)])
        )
        guarded = session_security(
            [BoundTool.from_inference(runner, report)], policy=policy, guard=guard
        )

        started = time.perf_counter()
        for _ in range(2000):
            tool.invoke(arguments)
        bare_us = (time.perf_counter() - started) / 2000 * 1e6

        print(f"\n{label}: manifest `{report.manifest_body().strip().splitlines()[1].strip()}`")
        print(f"  tool body alone, no security: {bare_us:.0f} us per call")
        print(f"  {'configuration':34s} {'median ms':>10s} {'min':>7s} {'max':>7s} {'Cedar processes':>16s}   ({CALLS} calls)")
        for name, security in (
            ("framework (Cedar, tool trusted)", plain),
            ("+ grant monitor", monitored),
            ("+ grant monitor + flow guard", guarded),
        ):
            if security is None:
                print(f"  {name:34s} not available ({skipped})")
                continue
            graph = graph_for(tool, security)
            samples = time_calls(graph, security, tool.name, arguments)
            processes = count_processes(graph, security, tool.name, arguments)
            print(
                f"  {name:34s} {statistics.median(samples):10.1f} {min(samples):7.1f} "
                f"{max(samples):7.1f} {processes:>16d}"
            )
    finally:
        runner.close()


def main() -> None:
    measure(
        "read_file",
        build_read_file,
        [
            Example("a", {"path": "${root}/docs/a.txt"}),
            Example("b", {"path": "${root}/docs/b.txt"}),
        ],
        lambda root: {"path": f"{root}/docs/a.txt"},
        "fs::read",
    )
    measure(
        "save_text",
        build_save_text,
        [
            Example("a", {"path": "${root}/docs/a.txt", "text": "one"}),
            Example("b", {"path": "${root}/docs/b.txt", "text": "two"}),
        ],
        lambda root: {"path": f"{root}/docs/a.txt", "text": "three"},
        "fs::write",
    )


if __name__ == "__main__":
    main()
