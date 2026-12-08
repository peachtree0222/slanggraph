"""Several inferred tools behind one secured graph.

`monitored_cedar_security` secures one tool. An agent has several, and a
session is what happens across them, so this module puts them behind a single
graph.

The framework accepts one host executor per graph and one declaration per
object class. Inference, however, validates each tool against its own class
declarations: `read_file` is checked with the strict `fs.realpath`, a tool
that creates files needs `fs.canonical`. Merging those into one declaration
would deploy a manifest under a normalizer it was never tested with. So each
tool keeps its own executor, built from exactly the manifest and classes the
engine validated, and `RoutingExecutor` hands every call to the right one.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.tools import BaseTool
from langgraph.prebuilt.security import (
    DacOverrides,
    HostExecutionDenied,
    HostExecutionResult,
    ObjectPolicyHostExecutor,
    PolicyConstraint,
    Principal,
    SecurityConfig,
    SessionFlowPolicy,
    ToolCall,
    ToolDac,
)

from .enforcement import (
    ExecutionRecord,
    monitored_executor,
    monitoring_dispatcher,
)
from .engine import InferenceReport
from .flow import ATTRIBUTES, FlowGuard
from .probes import ProbeSet
from .runner import Runner
from .sandbox import SandboxPolicy


@dataclass(frozen=True)
class BoundTool:
    """One tool together with the manifest inferred for it.

    `classes` renders the class declarations the manifest uses, given the
    names of any attributes policy should be able to read on a resource.
    """

    tool: BaseTool
    manifest: str
    classes: Callable[[Sequence[str]], str]
    probes: ProbeSet
    owner_ceiling: str | None = None

    @classmethod
    def from_inference(cls, runner: Runner, report: InferenceReport) -> BoundTool:
        return cls(
            runner.tool,
            report.manifest_body(),
            report.classes_text,
            runner.probes,
            report.owner_ceiling(),
        )


class RoutingExecutor:
    """One host executor per tool, presented to the framework as one."""

    authorizes_dac = True

    def __init__(self, executors: Mapping[str, ObjectPolicyHostExecutor]) -> None:
        if not executors:
            raise ValueError("a routing executor needs at least one tool")
        self.executors = dict(executors)

    def _route(self, call: ToolCall) -> ObjectPolicyHostExecutor:
        executor = self.executors.get(call.tool.name)
        if executor is None:
            raise HostExecutionDenied(f"routing:unknown_tool:{call.tool.name}")
        return executor

    def validate_tools(self, tool_names: Sequence[str]) -> None:
        missing = sorted(set(tool_names).difference(self.executors))
        if missing:
            raise ValueError("no executor for tools: " + ", ".join(missing))
        for name in tool_names:
            self.executors[name].validate_tools((name,))

    def invoke(
        self,
        principal: Principal,
        call: ToolCall,
        constraints: Sequence[PolicyConstraint],
    ) -> HostExecutionResult:
        return self._route(call).invoke(principal, call, constraints)

    async def ainvoke(
        self,
        principal: Principal,
        call: ToolCall,
        constraints: Sequence[PolicyConstraint],
    ) -> HostExecutionResult:
        return await self._route(call).ainvoke(principal, call, constraints)

    def confirm_termination(self, recovery: object) -> bool:
        return all(
            executor.confirm_termination(recovery)  # type: ignore[arg-type]
            for executor in self.executors.values()
        )

    def records(self, tool_name: str) -> tuple[ExecutionRecord, ...]:
        """Enforcement records of one tool, oldest first."""
        executor = self.executors.get(tool_name)
        dispatcher = monitoring_dispatcher(getattr(executor, "dispatcher", None))
        return dispatcher.records() if dispatcher is not None else ()


def session_security(
    tools: Sequence[BoundTool],
    *,
    policy: str,
    guard: FlowGuard | None = None,
    flow_policy: SessionFlowPolicy | None = None,
    mac_forbids: str = "",
    owner: str = "application",
    executable: str | Path = "cedar",
    sandbox: SandboxPolicy | None = None,
) -> SecurityConfig:
    """Secure several tools for use in one graph under one Cedar policy.

    Every tool is authorized by Cedar and run under the monitor, as with
    `monitored_cedar_security`. Two optional controls act across calls:

    - `guard` derives flow control from each issued grant (`flow.py`);
    - `flow_policy` is the framework's own tool-level `SessionFlowPolicy`,
      accepted here so the two can be compared on the same graph.

    A tool without resource lines is bound to an empty grant. With `sandbox`,
    every call also runs in a child process that the kernel confines to its
    grant (`sandbox.py`).
    """
    if not tools:
        raise ValueError("at least one tool is required")
    attributes = ATTRIBUTES if guard is not None else ()

    def forbids(parsed: object) -> str:
        parts = [mac_forbids]
        if guard is not None:
            parts.insert(0, guard.forbids(parsed))  # type: ignore[arg-type]
        return "\n".join(part for part in parts if part.strip())

    executors: dict[str, ObjectPolicyHostExecutor] = {}
    for bound in tools:
        name = bound.tool.name
        if name in executors:
            raise ValueError(f"tool {name} is bound twice")
        executor = monitored_executor(
            bound.tool,
            manifest=bound.manifest,
            classes=bound.classes(attributes),
            policy=policy,
            probes=bound.probes,
            owner_ceiling=bound.owner_ceiling,
            mac_forbids=forbids,
            owner=owner,
            executable=executable,
            labels=guard.present if guard is not None else None,
            wrap=guard.wrap if guard is not None else None,
            sandbox=sandbox,
        )
        if guard is not None:
            guard.attach(executor.authorizer.manifest)
        executors[name] = executor
    return SecurityConfig(
        host_executor=RoutingExecutor(executors),
        dac_overrides=DacOverrides(
            {name: ToolDac("__cedar__", {"*": "x"}) for name in executors}
        ),
        flow_policy=flow_policy,
    )


def session_records(
    security: SecurityConfig, tool_name: str
) -> tuple[ExecutionRecord, ...]:
    """Return one tool's enforcement records from a `session_security` config."""
    executor = security.host_executor
    return executor.records(tool_name) if isinstance(executor, RoutingExecutor) else ()
