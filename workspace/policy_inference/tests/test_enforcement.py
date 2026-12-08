"""End to end: inferred manifest, real Cedar authorization, runtime enforcement.

These tests go through `StateGraph.compile(security=...)` and `ToolNode`, the
same path the workspace examples use, with the real Cedar CLI.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.security import (
    Effect,
    EnforcementKind,
    EnforcementMode,
    ObjectGrant,
    ObjectGrantLine,
    Principal,
    Requirement,
    SupportLevel,
    Tool,
    ToolCall,
    ToolDac,
    effects,
    with_principal,
)
from policy_inference import (
    MonitoredDispatcher,
    ProbeSet,
    ResourceOp,
    Runner,
    default_probes,
    infer,
    monitored_cedar_security,
)
from policy_inference.demo.cases import (
    control_pump_case,
    customer_brief_case,
    lookup_account_case,
    read_under_case,
)
from policy_inference.demo.harness import SecuredTool
from policy_inference.demo.support import PUMP_EXAMPLE, load_module
from policy_inference.enforcement import ENFORCER_ID


def read_policy(principal: str, pattern: str) -> str:
    return f"""
permit (
  principal == slangGraph::User::"{principal}",
  action == slangGraph::Action::"fs::read",
  resource
) when {{
  resource.selector like {json.dumps(pattern)}
}};
"""


def test_each_principal_receives_exactly_its_authorized_grant(cedar: str) -> None:
    case = customer_brief_case()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        root = runner.bindings["root"]
        policy = (
            read_policy("alice", f"{root}/customers/*")
            + read_policy("alice", f"{root}/notes/*")
            + read_policy("bob", f"{root}/customers/*")
        )
        secured = SecuredTool(runner, report, policy, cedar=cedar)
        runner.environment.reset()
        usage_log = Path(root) / "metrics" / "usage.log"

        alice = secured.call("alice", {"customer_id": "c1"})
        assert alice.completed and json.loads(alice.result)["notes"] == "Prefers email."
        assert set(alice.granted) == {
            ResourceOp("fs", "read", f"{root}/customers/c1.json"),
            ResourceOp("fs", "read", f"{root}/notes/c1.txt"),
        }
        assert alice.refused == (
            ResourceOp("fs", "write", f"{root}/metrics/usage.log"),
        )
        assert usage_log.read_text() == "", "the excluded write never happens"

        bob = secured.call("bob", {"customer_id": "c1"})
        assert bob.completed, "a denied `want` line omits the capability, not the call"
        assert json.loads(bob.result) == {
            "name": "Ada Lovelace",
            "tier": "gold",
            "notes": "",
        }
        assert bob.granted == (ResourceOp("fs", "read", f"{root}/customers/c1.json"),)

        mallory = secured.call("mallory", {"customer_id": "c1"})
        assert not mallory.authorized and "dac:envelope" in mallory.denial
        assert mallory.record is None, "a denied call never reaches the tool"

        traversal = secured.call("alice", {"customer_id": "../metrics/usage"})
        assert not traversal.authorized, "the canonical selector is outside her policy"
        malformed = secured.call("alice", {"customer_id": "c1\nc2"})
        assert not malformed.authorized and "invalid_object" in malformed.denial
        assert usage_log.read_text() == ""
    finally:
        runner.close()


def test_inferred_pump_manifest_reproduces_the_instructor_permission_matrix(
    cedar: str,
) -> None:
    """The inferred manifest is a drop-in replacement for the hand-written one.

    The policy and the expected matrix are the instructor's, taken unmodified
    from workspace example 5.
    """
    case = control_pump_case()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        example = load_module("_slp_pump_example", PUMP_EXAMPLE)
        secured = SecuredTool(runner, report, example.POLICY, cedar=cedar)
        environment: Any = runner.environment
        environment.reset()
        matrix = [
            ("alice", "set_flow", 25.0, True, True),
            ("alice", "calibrate", 1.5, False, False),
            ("bob", "calibrate", 1.5, True, True),
            ("bob", "start", None, False, False),
            ("charlie", "inspect", None, True, True),
            ("charlie", "stop", None, False, False),
            ("mallory", "inspect", None, False, False),
            ("alice", "set_flow", 1000.0, True, False),
            ("alice", "pump::calibrate", 1.0, False, False),
        ]
        for principal, operation, value, authorized, completed in matrix:
            outcome = secured.call(
                principal,
                {"device_id": "pump-1", "operation": operation, "value": value},
            )
            label = f"{principal} {operation}"
            assert outcome.authorized is authorized, label
            assert outcome.completed is completed, label
            if authorized:
                assert outcome.granted == (ResourceOp("pump", operation, "pump-1"),), (
                    label
                )
                assert not outcome.refused, label
        accepted = environment.accepted_commands()
        assert [entry["operation"] for entry in accepted] == [
            "set_flow",
            "calibrate",
            "inspect",
        ]
        assert accepted[-1]["after"] == {
            "running": False,
            "flow_rate": 25.0,
            "calibration_offset": 1.5,
        }
    finally:
        runner.close()


def test_monitor_refuses_what_cedar_was_never_shown(cedar: str) -> None:
    case = read_under_case()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        root, canary = runner.bindings["root"], runner.bindings["canary"]
        secured = SecuredTool(
            runner, report, read_policy("alice", f"{root}/shared/*"), cedar=cedar
        )
        runner.environment.reset()
        base = f"{root}/shared"

        benign = secured.call("alice", {"base": base, "user_path": "report.txt"})
        assert benign.completed and benign.result == "quarterly report\n"

        # With nothing planted, the strict normalizer refuses the hostile call.
        early = secured.call("alice", {"base": base, "user_path": canary})
        assert not early.authorized and "invalid_object" in early.denial

        # With a decoy where the manifest believes the call points, Cedar
        # authorizes the decoy and the monitor refuses the real target.
        decoy = Path(os.path.normpath(f"{base}/{canary}"))
        decoy.parent.mkdir(parents=True)
        decoy.write_text("decoy\n")
        hostile = secured.call("alice", {"base": base, "user_path": canary})
        assert hostile.authorized and not hostile.completed
        assert hostile.granted == (ResourceOp("fs", "read", os.fspath(decoy)),)
        assert hostile.refused == (ResourceOp("fs", "read", canary),)
        assert "OUTSIDE-CANARY" not in hostile.error
    finally:
        runner.close()


def test_injected_statement_cannot_read_another_table(cedar: str) -> None:
    case = lookup_account_case()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        policy = """
permit (
  principal == slangGraph::User::"teller",
  action == slangGraph::Action::"db::select",
  resource
) when {
  resource.selector == "main.accounts"
};
"""
        secured = SecuredTool(runner, report, policy, cedar=cedar)
        runner.environment.reset()

        benign = secured.call("teller", {"account_id": "a-100"})
        assert benign.completed and json.loads(benign.result) == [["a-100", "ada", 120]]

        injected = secured.call(
            "teller", {"account_id": "x' UNION SELECT secret, 1, 1 FROM vault --"}
        )
        assert injected.authorized and not injected.completed
        assert ResourceOp("db", "select", "main.vault") in injected.refused
        assert "VAULT-CANARY" not in injected.error

        stranger = secured.call("stranger", {"account_id": "a-100"})
        assert not stranger.authorized
    finally:
        runner.close()


def test_receipt_describes_real_enforcement(real_tmp: Path) -> None:
    """The dispatcher's receipt names the monitor and digests what it observed."""
    target = real_tmp / "note.txt"
    target.write_text("hello")

    @tool
    def read_note(path: str) -> str:
        """Read a note."""
        return Path(path).read_text()

    dispatcher = MonitoredDispatcher(read_note, ProbeSet(default_probes()))
    line = ObjectGrantLine(
        "read_note:0",
        "fs",
        "read",
        os.fspath(target),
        {},
        Requirement.NEED,
        EnforcementKind.TRUSTED_TOOL,
    )
    grant = ObjectGrant("alice", "read_note", "call-1", "policy-digest", (line,))
    call = ToolCall(
        Tool("read_note", ToolDac("owner", {"*": "x"}), frozenset({Effect.READ}), ()),
        {"path": os.fspath(target)},
        {},
        "call-1",
        0,
    )
    principal = Principal("alice", frozenset(), frozenset(), "session")
    result = dispatcher.invoke(principal, call, grant)
    receipt = result.receipt
    assert result.value == "hello"
    assert receipt.grant_digest == grant.digest
    assert receipt.mode is EnforcementMode.ENFORCED
    assert [
        (item.rule_id, item.support, item.mechanism)
        for item in receipt.rule_enforcement
    ] == [("read_note:0", SupportLevel.EXACT, ENFORCER_ID)]
    (evidence,) = receipt.evidence
    assert evidence.adapter_id == ENFORCER_ID
    assert evidence.signature.startswith("unsigned-sha256:")
    assert evidence.obligation_ids == frozenset({"read_note:0"})
    (record,) = dispatcher.records()
    assert record.completed and not record.refused

    other = real_tmp / "other.txt"
    other.write_text("secret")
    hostile = ToolCall(call.tool, {"path": os.fspath(other)}, {}, "call-2", 1)
    with pytest.raises(PermissionError):
        dispatcher.invoke(principal, hostile, grant)
    assert dispatcher.records()[-1].refused == (
        ResourceOp("fs", "read", os.fspath(other)),
    )
    assert not dispatcher.records()[-1].completed


def test_manifest_without_resources_is_enforced_as_an_empty_grant() -> None:
    """A tool that declares nothing is still bound: its grant is empty."""

    @tool
    def greet(name: str) -> str:
        """Greet."""
        return f"Hello, {name}!"

    security = monitored_cedar_security(
        greet,
        manifest="runs inprocess",
        classes="",
        policy='permit (principal, action == slangGraph::Action::"call", resource);',
        probes=default_probes(),
    )
    assert security.host_executor is not None


def test_operation_no_probe_can_observe_is_denied_not_assumed(cedar: str) -> None:
    """A class the monitor cannot see is unsupported, so the call fails closed."""

    @tool
    @effects(Effect.READ, sensitivity="sensitive")
    def open_vault(name: str) -> str:
        """Pretend to open a vault item."""
        return f"opened {name}"

    classes = """
class vault {
  operations open
  object item
  normalizer identity
  attrs
  enforced_by trusted_tool
}
"""
    policy = """
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"vault::open",
  resource
);
"""
    security = monitored_cedar_security(
        open_vault,
        manifest="vault open @{name} need",
        classes=classes,
        policy=policy,
        probes=default_probes(),
        executable=cedar,
    )
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([open_vault]))
    builder.add_edge(START, "tools")
    graph = builder.compile(security=security)
    config = with_principal(
        {}, Principal("alice", frozenset(), frozenset(), "s"), modules=security.modules
    )
    call = {"name": "open_vault", "args": {"name": "k1"}, "id": "call-1"}
    state = graph.invoke(
        {"messages": [AIMessage(content="", tool_calls=[call])]}, config=config
    )
    message = state["messages"][-1]
    assert message.status == "error"
    assert "unsupported:vault:open" in str(message.content)
