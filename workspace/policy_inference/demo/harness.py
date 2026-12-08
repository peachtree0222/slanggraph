"""Bind an inferred manifest to its tool and call it through a secured graph.

This is the last stage of the pipeline, shared by the quickstart and the
tests: Cedar authorization per invocation, an exact grant, and runtime
enforcement of that grant. Everything here goes through the public graph API,
the same way the workspace examples invoke a tool.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.security import Principal, SessionFlowPolicy, with_principal

from ..enforcement import ExecutionRecord, execution_records, monitored_cedar_security
from ..engine import InferenceReport
from ..flow import FlowGuard
from ..model import ResourceOp
from ..runner import Runner, tool_name
from ..sandbox import SandboxPolicy
from ..session import BoundTool, session_records, session_security


@dataclass(frozen=True)
class CallOutcome:
    """What one secured invocation did.

    `authorized` means Cedar issued a grant and the tool was dispatched.
    `completed` means the tool then returned a value. A call can be
    authorized and still not complete: the tool may reject its input, or
    the monitor may refuse an operation the grant does not cover.
    """

    authorized: bool
    completed: bool
    result: Any = None
    denial: str = ""
    error: str = ""
    record: ExecutionRecord | None = None

    @property
    def granted(self) -> tuple[ResourceOp, ...]:
        return self.record.granted if self.record is not None else ()

    @property
    def refused(self) -> tuple[ResourceOp, ...]:
        return self.record.refused if self.record is not None else ()


class SecuredTool:
    """One tool behind Cedar authorization and the runtime monitor."""

    def __init__(
        self,
        runner: Runner,
        report: InferenceReport,
        policy: str,
        *,
        cedar: str | Path = "cedar",
        mac_forbids: str = "",
        sandbox: SandboxPolicy | None = None,
    ) -> None:
        self.name = tool_name(runner.tool)
        self.security = monitored_cedar_security(
            runner.tool,
            manifest=report.manifest_body(),
            classes=report.classes_text(),
            policy=policy,
            owner_ceiling=report.owner_ceiling(),
            mac_forbids=mac_forbids,
            probes=runner.probes,
            executable=cedar,
            sandbox=sandbox,
        )
        builder = StateGraph(MessagesState)
        builder.add_node("tools", ToolNode([runner.tool]))
        builder.add_edge(START, "tools")
        self.graph = builder.compile(security=self.security)
        self._calls = itertools.count(1)

    @classmethod
    def from_manifest(
        cls,
        tool: Any,
        probes: Any,
        *,
        manifest: str,
        classes: str,
        policy: str,
        cedar: str | Path = "cedar",
        sandbox: SandboxPolicy | None = None,
    ) -> SecuredTool:
        """Bind a hand-written manifest, for tools whose effects cannot be inferred."""
        secured = cls.__new__(cls)
        secured.name = tool_name(tool)
        secured.security = monitored_cedar_security(
            tool,
            manifest=manifest,
            classes=classes,
            policy=policy,
            probes=probes,
            executable=cedar,
            sandbox=sandbox,
        )
        builder = StateGraph(MessagesState)
        builder.add_node("tools", ToolNode([tool]))
        builder.add_edge(START, "tools")
        secured.graph = builder.compile(security=secured.security)
        secured._calls = itertools.count(1)
        return secured

    def call(self, principal_id: str, arguments: dict[str, Any]) -> CallOutcome:
        """Invoke the tool once as the given principal."""
        before = len(execution_records(self.security))
        config = with_principal(
            {},
            Principal(principal_id, frozenset(), frozenset(), "demo-session"),
            modules=self.security.modules,
        )
        request = {
            "name": self.name,
            "args": arguments,
            "id": f"call-{next(self._calls)}",
        }
        result: Any = None
        denial = error = ""
        completed = False
        try:
            state = self.graph.invoke(
                {"messages": [AIMessage(content="", tool_calls=[request])]},
                config=config,
            )
        except Exception as exc:
            # Raised by the tool after dispatch: its own validation, or the
            # monitor refusing an operation outside the grant.
            error = f"{type(exc).__name__}: {exc}"
        else:
            message = state["messages"][-1]
            if getattr(message, "status", None) == "error":
                denial = str(message.content)
            else:
                result, completed = message.content, True
        records = execution_records(self.security)
        record = records[-1] if len(records) > before else None
        return CallOutcome(record is not None, completed, result, denial, error, record)


class SecuredAgent:
    """Several tools behind one graph, as an agent would hold them.

    Authorization and monitoring per call are the same as for `SecuredTool`.
    What is new is that calls by one user in one session share state, so a
    control that looks across calls has something to look at: either `guard`
    (this project's grant-derived flow control) or `flow_policy` (the
    framework's tool-level one).
    """

    def __init__(
        self,
        tools: Sequence[BoundTool],
        policy: str,
        *,
        cedar: str | Path = "cedar",
        guard: FlowGuard | None = None,
        flow_policy: SessionFlowPolicy | None = None,
        sandbox: SandboxPolicy | None = None,
    ) -> None:
        self.guard = guard
        self.security = session_security(
            tools,
            policy=policy,
            guard=guard,
            flow_policy=flow_policy,
            executable=cedar,
            sandbox=sandbox,
        )
        builder = StateGraph(MessagesState)
        builder.add_node("tools", ToolNode([bound.tool for bound in tools]))
        builder.add_edge(START, "tools")
        self.graph = builder.compile(security=self.security)
        self._calls = itertools.count(1)
        self.last_call_id = ""

    def call(
        self,
        principal_id: str,
        tool: str,
        arguments: dict[str, Any],
        *,
        session: str = "demo-session",
    ) -> CallOutcome:
        """Invoke one tool as the given principal within the given session."""
        call_id = f"call-{next(self._calls)}"
        self.last_call_id = call_id
        config = with_principal(
            {},
            Principal(principal_id, frozenset(), frozenset(), session),
            modules=self.security.modules,
        )
        request = {"name": tool, "args": arguments, "id": call_id}
        result: Any = None
        denial = error = ""
        completed = False
        try:
            state = self.graph.invoke(
                {"messages": [AIMessage(content="", tool_calls=[request])]},
                config=config,
            )
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        else:
            message = state["messages"][-1]
            if getattr(message, "status", None) == "error":
                denial = str(message.content)
            else:
                result, completed = message.content, True
        record = next(
            (
                item
                for item in reversed(session_records(self.security, tool))
                if item.call_id == call_id
            ),
            None,
        )
        return CallOutcome(record is not None, completed, result, denial, error, record)

    def explain(self) -> str:
        """How the flow guard saw the most recent call, if there is a guard."""
        return self.guard.explain(self.last_call_id) if self.guard is not None else ""
