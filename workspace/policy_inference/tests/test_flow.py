"""Flow control derived from grants.

The first half exercises the guard directly with hand-built grants. The
second half goes through `StateGraph.compile(security=...)` with the real
Cedar CLI, the same path the workspace examples use.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.security import (
    CedarPolicySet,
    Confidentiality,
    Effect,
    EnforcementKind,
    HostExecutionDenied,
    MemoryFlowStateStore,
    ObjectGrant,
    ObjectGrantLine,
    Principal,
    Requirement,
    SqliteFlowStateStore,
    Tool,
    ToolCall,
    ToolDac,
    with_principal,
)
from policy_inference import (
    ClassSpec,
    DirectoryEnvironment,
    Example,
    FsProbe,
    ProbeSet,
    Runner,
    ToolCase,
    infer,
)
from policy_inference.demo.cases import control_pump_case, lookup_account_case
from policy_inference.demo.flow_demo import (
    CONTROLS,
    SCENARIOS,
    TOOL_LEVEL_RULES,
    FlowDemo,
    build_save_text,
)
from policy_inference.demo.harness import SecuredAgent
from policy_inference.enforcement import MonitorEnforcer
from policy_inference.flow import (
    ATTRIBUTES,
    LABEL,
    STAMP,
    FlowDirections,
    FlowGuard,
    LabelRule,
    ResourceLabels,
    no_write_down,
    parse_level,
)
from policy_inference.manifest_tools import parse_document
from policy_inference.session import (
    BoundTool,
    RoutingExecutor,
    session_records,
    session_security,
)

PUBLIC = Confidentiality.PUBLIC
INTERNAL = Confidentiality.INTERNAL
CONFIDENTIAL = Confidentiality.CONFIDENTIAL
SECRET = Confidentiality.SECRET

ALICE = Principal("alice", frozenset(), frozenset(), "s1")


# --------------------------------------------------------------------------
# Labels and directions
# --------------------------------------------------------------------------


def test_the_first_matching_label_rule_wins_and_the_rest_is_default() -> None:
    labels = ResourceLabels(
        [
            LabelRule("fs", "/w/notes/board/*", SECRET),
            LabelRule("fs", "/w/notes/*", CONFIDENTIAL),
            LabelRule("db", "main.payroll", SECRET),
        ]
    )
    assert len(labels) == 3
    assert labels.label_of("fs", "/w/notes/board/q3.txt") is SECRET
    assert labels.label_of("fs", "/w/notes/c1.txt") is CONFIDENTIAL
    assert labels.label_of("fs", "/w/notes/deep/er/x.txt") is CONFIDENTIAL
    assert labels.label_of("fs", "/w/notes") is PUBLIC, "the folder itself"
    assert labels.label_of("fs", "/w/docs/faq.txt") is PUBLIC
    assert labels.label_of("db", "main.payroll") is SECRET
    assert labels.label_of("fs", "main.payroll") is PUBLIC, "another class"
    strict = ResourceLabels([], default=INTERNAL)
    assert strict.label_of("fs", "/anything") is INTERNAL


def test_label_patterns_are_literal_apart_from_the_star() -> None:
    labels = ResourceLabels([LabelRule("fs", "/w/a.b/[x]+/*", SECRET)])
    assert labels.label_of("fs", "/w/a.b/[x]+/file") is SECRET
    assert labels.label_of("fs", "/w/aXb/[x]+/file") is PUBLIC
    assert labels.label_of("fs", "/w/a.b/xx/file") is PUBLIC
    assert labels.label_of("fs", "/prefix/w/a.b/[x]+/file") is PUBLIC, "anchored"
    multiline = ResourceLabels([LabelRule("fs", "/w/*", SECRET)])
    assert multiline.label_of("fs", "/w/odd\nname") is SECRET


def test_a_label_rule_must_be_complete() -> None:
    with pytest.raises(ValueError):
        LabelRule("fs", "", SECRET)
    with pytest.raises(TypeError):
        LabelRule("fs", "/x", "secret")  # type: ignore[arg-type]


def test_an_undescribed_operation_is_both_source_and_sink() -> None:
    directions = FlowDirections()
    assert directions.is_source("fs", "read") and not directions.is_sink("fs", "read")
    assert directions.is_sink("fs", "write") and not directions.is_source("fs", "write")
    assert directions.is_sink("fs", "delete") and directions.is_source("db", "select")
    for unknown in (("pump", "start"), ("net", "connect"), ("proc", "exec")):
        assert directions.is_source(*unknown) and directions.is_sink(*unknown)
    described = FlowDirections(reads=[("pump", "inspect")], effects=[("pump", "start")])
    assert not described.is_sink("pump", "inspect")
    assert not described.is_source("pump", "start")


def test_level_names_round_trip_and_reject_everything_else() -> None:
    for level in Confidentiality:
        assert parse_level(level.name.lower()) is level
    for bad in ("", "unknown", "PUBLIC", "top", None, 2):
        assert parse_level(bad) is None


def test_the_cedar_rule_is_a_forbid_that_names_every_level() -> None:
    text = no_write_down("fs", "write")
    assert text.count("forbid (") == 1 and "permit" not in text
    assert 'slangGraph::Action::"fs::write"' in text and "unless" in text
    for level in Confidentiality:
        assert f'"{level.name.lower()}"' in text
    # The framework accepts it in the mandatory partition.
    CedarPolicySet({}, "permit (principal, action, resource);", "", text)


# --------------------------------------------------------------------------
# The guard on hand-built grants
# --------------------------------------------------------------------------


def line(
    index: int,
    operation: str,
    selector: str,
    label: str | None,
    *,
    class_name: str = "fs",
    requirement: Requirement = Requirement.NEED,
) -> ObjectGrantLine:
    attributes = {} if label is None else {LABEL: label, STAMP: "public"}
    return ObjectGrantLine(
        f"t:{index}",
        class_name,
        operation,
        selector,
        attributes,
        requirement,
        EnforcementKind.TRUSTED_TOOL,
    )


def grant(*lines: ObjectGrantLine, principal: Principal = ALICE) -> ObjectGrant:
    return ObjectGrant(principal.user_id, "t", "call", "digest", lines)


def security_tool(name: str) -> Tool:
    return Tool(name, ToolDac("owner", {"*": "x"}), frozenset({Effect.READ}), ())


def call(call_id: str = "call") -> ToolCall:
    return ToolCall(security_tool("t"), {}, {}, call_id, 0)


class Recorder:
    """Stands in for the monitoring dispatcher: records that the tool ran."""

    def __init__(self) -> None:
        self.ran: list[str] = []

    def invoke(self, principal: Principal, call: ToolCall, grant: ObjectGrant) -> Any:
        self.ran.append(call.call_id)
        return "ran"

    async def ainvoke(
        self, principal: Principal, call: ToolCall, grant: ObjectGrant
    ) -> Any:
        self.ran.append(call.call_id)
        return "ran"

    def confirm_termination(self, recovery: object) -> bool:
        return True


@pytest.fixture
def guard() -> FlowGuard:
    return FlowGuard(ResourceLabels([]))


NOTE = line(0, "read", "/w/notes/c1.txt", "confidential")
RECORD = line(1, "read", "/w/customers/c1.json", "public")
OUTBOX = line(2, "write", "/w/outbox/mail.txt", "public")
ARCHIVE = line(3, "write", "/w/archive/c1.txt", "confidential")


def test_reading_a_labelled_resource_stamps_the_session(guard: FlowGuard) -> None:
    inner = Recorder()
    dispatcher = guard.wrap(inner)
    assert guard.stamp("alice", "s1") is PUBLIC
    assert dispatcher.invoke(ALICE, call("a"), grant(RECORD)) == "ran"
    assert guard.stamp("alice", "s1") is PUBLIC, "a public read leaves no mark"
    dispatcher.invoke(ALICE, call("b"), grant(RECORD, NOTE))
    assert guard.stamp("alice", "s1") is CONFIDENTIAL
    dispatcher.invoke(ALICE, call("c"), grant(RECORD))
    assert guard.stamp("alice", "s1") is CONFIDENTIAL, "a stamp never goes down"
    assert inner.ran == ["a", "b", "c"]
    last = guard.records()[-2]
    assert (last.before, last.level, last.after) == (PUBLIC, CONFIDENTIAL, CONFIDENTIAL)
    assert "raised from public by fs::read /w/notes/c1.txt" in guard.explain("b")


def test_a_stamped_session_may_write_only_at_or_above_its_stamp(
    guard: FlowGuard,
) -> None:
    inner = Recorder()
    dispatcher = guard.wrap(inner)
    dispatcher.invoke(ALICE, call("write-first"), grant(OUTBOX))
    dispatcher.invoke(ALICE, call("read"), grant(NOTE))
    with pytest.raises(HostExecutionDenied, match="flow:egress:fs::write"):
        dispatcher.invoke(ALICE, call("write-after"), grant(OUTBOX))
    dispatcher.invoke(ALICE, call("archive"), grant(ARCHIVE))
    assert inner.ran == ["write-first", "read", "archive"]
    refused = [record for record in guard.records() if not record.admitted]
    assert [record.call_id for record in refused] == ["write-after"]
    assert refused[0].blocked_sinks()[0].op.selector == "/w/outbox/mail.txt"
    assert "too low for it: fs::write /w/outbox/mail.txt [public]" in guard.explain(
        "write-after"
    )


def test_one_call_may_not_read_high_and_write_low(guard: FlowGuard) -> None:
    inner = Recorder()
    with pytest.raises(HostExecutionDenied, match="confidential>public"):
        guard.wrap(inner).invoke(ALICE, call(), grant(NOTE, OUTBOX))
    assert inner.ran == []
    assert guard.stamp("alice", "s1") is PUBLIC, "a refused call read nothing"
    guard.wrap(inner).invoke(ALICE, call("ok"), grant(NOTE, ARCHIVE))
    assert inner.ran == ["ok"] and guard.stamp("alice", "s1") is CONFIDENTIAL


def test_sessions_and_users_are_stamped_separately(guard: FlowGuard) -> None:
    dispatcher = guard.wrap(Recorder())
    dispatcher.invoke(ALICE, call(), grant(NOTE))
    other_session = Principal("alice", frozenset(), frozenset(), "s2")
    bob = Principal("bob", frozenset(), frozenset(), "s1")
    dispatcher.invoke(other_session, call(), grant(OUTBOX))
    dispatcher.invoke(bob, call(), grant(OUTBOX))
    assert guard.stamp("alice", "s2") is PUBLIC and guard.stamp("bob", "s1") is PUBLIC


def test_a_line_without_a_usable_label_fails_closed(guard: FlowGuard) -> None:
    dispatcher = guard.wrap(Recorder())
    with pytest.raises(HostExecutionDenied, match="flow:unlabeled:fs::write"):
        dispatcher.invoke(ALICE, call(), grant(line(0, "write", "/w/x", None)))
    with pytest.raises(HostExecutionDenied, match="flow:unlabeled"):
        dispatcher.invoke(ALICE, call(), grant(line(0, "write", "/w/x", "bogus")))
    assert guard.stamp("alice", "s1") is PUBLIC
    dispatcher.invoke(ALICE, call(), grant(line(0, "read", "/w/y", None)))
    assert guard.stamp("alice", "s1") is SECRET, "an unlabelled read is the worst case"


def test_every_level_orders_as_expected(guard: FlowGuard) -> None:
    levels = list(Confidentiality)
    for read in levels:
        for write in levels:
            fresh = FlowGuard(ResourceLabels([]))
            dispatcher = fresh.wrap(Recorder())
            dispatcher.invoke(
                ALICE, call(), grant(line(0, "read", "/r", read.name.lower()))
            )
            sink = grant(line(1, "write", "/w", write.name.lower()))
            if write >= read:
                dispatcher.invoke(ALICE, call(), sink)
            else:
                with pytest.raises(HostExecutionDenied):
                    dispatcher.invoke(ALICE, call(), sink)
            assert fresh.stamp("alice", "s1") is read


def test_an_undescribed_operation_both_stamps_and_is_checked() -> None:
    guard = FlowGuard(ResourceLabels([]))
    dispatcher = guard.wrap(Recorder())
    public_pump = line(0, "start", "pump-1", "public", class_name="pump")
    secret_pump = line(1, "start", "pump-9", "secret", class_name="pump")
    dispatcher.invoke(ALICE, call(), grant(public_pump))
    dispatcher.invoke(ALICE, call(), grant(secret_pump))
    assert guard.stamp("alice", "s1") is SECRET
    with pytest.raises(HostExecutionDenied, match="flow:egress:pump::start"):
        dispatcher.invoke(ALICE, call(), grant(public_pump))


def test_a_stamp_raised_after_authorization_still_stops_the_dispatch() -> None:
    """Cedar decided on an older stamp; the grant is judged again when it runs."""
    guard = FlowGuard(ResourceLabels([]))
    inner = Recorder()
    dispatcher = guard.wrap(inner)
    authorized_earlier = grant(OUTBOX)
    dispatcher.invoke(ALICE, call("read"), grant(NOTE))
    with pytest.raises(HostExecutionDenied, match="flow:egress"):
        dispatcher.invoke(ALICE, call("stale"), authorized_earlier)
    assert inner.ran == ["read"]


class BrokenStore(MemoryFlowStateStore):
    def __init__(self, *, reads: bool = False, writes: bool = False) -> None:
        super().__init__()
        self.fail_reads, self.fail_writes = reads, writes

    def get_label(self, user_id: str, session_id: str) -> Confidentiality:
        if self.fail_reads:
            raise OSError("store unavailable")
        return super().get_label(user_id, session_id)

    def raise_label(
        self, user_id: str, session_id: str, label: Confidentiality
    ) -> Confidentiality:
        if self.fail_writes:
            raise OSError("store unavailable")
        return super().raise_label(user_id, session_id, label)


@pytest.mark.parametrize("failure", [{"reads": True}, {"writes": True}])
def test_a_failing_store_denies_instead_of_forgetting(failure: dict[str, bool]) -> None:
    guard = FlowGuard(ResourceLabels([]), store=BrokenStore(**failure))
    inner = Recorder()
    with pytest.raises(HostExecutionDenied, match="flow:store_error"):
        guard.wrap(inner).invoke(ALICE, call(), grant(NOTE))
    assert inner.ran == [], "a read whose stamp cannot be recorded must not happen"


def test_the_asynchronous_path_makes_the_same_decisions(guard: FlowGuard) -> None:
    inner = Recorder()
    dispatcher = guard.wrap(inner)

    async def scenario() -> None:
        await dispatcher.ainvoke(ALICE, call("read"), grant(NOTE))
        with pytest.raises(HostExecutionDenied):
            await dispatcher.ainvoke(ALICE, call("write"), grant(OUTBOX))

    asyncio.run(scenario())
    assert inner.ran == ["read"] and dispatcher.confirm_termination(object())


def test_concurrent_calls_never_lose_a_stamp() -> None:
    for _ in range(20):
        guard = FlowGuard(ResourceLabels([]))
        dispatcher = guard.wrap(Recorder())
        barrier = threading.Barrier(8)
        admitted: list[str] = []

        def reader(level: Confidentiality) -> None:
            barrier.wait()
            dispatcher.invoke(
                ALICE, call(), grant(line(0, "read", "/r", level.name.lower()))
            )

        def writer(name: str) -> None:
            barrier.wait()
            try:
                dispatcher.invoke(ALICE, call(name), grant(OUTBOX))
            except HostExecutionDenied:
                return
            admitted.append(name)

        threads = [
            threading.Thread(target=reader, args=(level,))
            for level in (INTERNAL, CONFIDENTIAL, SECRET, PUBLIC)
        ] + [threading.Thread(target=writer, args=(f"w{n}",)) for n in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert guard.stamp("alice", "s1") is SECRET
        # Whatever the interleaving, a write was admitted only while the
        # stamp it saw was still public.
        for record in guard.records():
            if record.call_id in admitted:
                assert record.before is PUBLIC and record.level is PUBLIC
        with pytest.raises(HostExecutionDenied):
            dispatcher.invoke(ALICE, call("late"), grant(OUTBOX))


# --------------------------------------------------------------------------
# What the guard tells Cedar
# --------------------------------------------------------------------------

FS = ClassSpec("fs", ("read", "write", "delete", "list"), "path", "fs.canonical")


def manifest_for(body: str, attributes: tuple[str, ...] = ATTRIBUTES) -> Any:
    document = f"{FS.declaration(None, attributes)}\ntool t {{\n{body}\n}}\n"
    return parse_document(document, MonitorEnforcer(ProbeSet([FsProbe()])))


def test_the_guard_reports_each_resources_label_and_the_stamp() -> None:
    labels = ResourceLabels([LabelRule("fs", "/w/notes/*", CONFIDENTIAL)])
    guard = FlowGuard(labels)
    guard.attach(
        manifest_for(
            "runs inprocess\n"
            "fs read /w/customers/@{id}.json need\n"
            "fs read /w/notes/@{id}.txt want\n"
            "fs write /w/outbox/@{id}.txt want\n"
        )
    )
    request = ToolCall(security_tool("t"), {"id": "c1"}, {}, "call", 0)
    presented = guard.present(ALICE, request)
    assert presented == {
        ("fs", "/w/customers/c1.json"): {LABEL: "public", STAMP: "public"},
        ("fs", "/w/notes/c1.txt"): {LABEL: "confidential", STAMP: "public"},
        ("fs", "/w/outbox/c1.txt"): {LABEL: "public", STAMP: "public"},
    }, "an optional source does not raise the level Cedar sees"
    record = guard.records()[-1]
    assert record.phase == "authorize" and record.after is PUBLIC
    assert [item.op.operation for item in record.sinks] == ["write"]

    guard.store.raise_label("alice", "s1", SECRET)
    assert {item[STAMP] for item in guard.present(ALICE, request).values()} == {
        "secret"
    }
    other = ToolCall(security_tool("other"), {"id": "c1"}, {}, "call", 0)
    assert guard.present(ALICE, other) == {}, "not a tool this guard knows"
    missing = ToolCall(security_tool("t"), {}, {}, "call", 0)
    assert guard.present(ALICE, missing) == {}, "the authorizer will refuse it"


def test_a_required_source_raises_the_level_cedar_sees() -> None:
    labels = ResourceLabels([LabelRule("fs", "/w/notes/*", CONFIDENTIAL)])
    guard = FlowGuard(labels)
    guard.attach(
        manifest_for(
            "runs inprocess\nfs read @{source} need\nfs write @{target} need\n"
        )
    )
    request = ToolCall(
        security_tool("t"),
        {"source": "/w/notes/c1.txt", "target": "/w/outbox/x.txt"},
        {},
        "copy",
        0,
    )
    presented = guard.present(ALICE, request)
    assert presented[("fs", "/w/outbox/x.txt")] == {
        LABEL: "public",
        STAMP: "confidential",
    }
    assert guard.stamp("alice", "s1") is PUBLIC, "presenting is not stamping"
    assert "confidential with this call's own reads" in guard.explain("copy")


def test_an_unreadable_stamp_is_reported_as_unknown() -> None:
    guard = FlowGuard(ResourceLabels([]), store=BrokenStore(reads=True))
    guard.attach(manifest_for("runs inprocess\nfs write /w/out.txt need\n"))
    request = ToolCall(security_tool("t"), {}, {}, "call", 0)
    assert guard.present(ALICE, request) == {
        ("fs", "/w/out.txt"): {LABEL: "public", STAMP: "unknown"}
    }
    assert '"unknown"' not in no_write_down("fs", "write"), "so Cedar forbids it"


def test_the_guard_refuses_classes_that_cannot_carry_labels() -> None:
    guard = FlowGuard(ResourceLabels([]))
    with pytest.raises(ValueError, match="must declare attrs label stamp"):
        guard.attach(manifest_for("runs inprocess\nfs read /w/x need\n", ()))


def test_mandatory_rules_cover_exactly_the_effects_a_manifest_requests() -> None:
    guard = FlowGuard(ResourceLabels([]))
    reads_only = manifest_for("runs inprocess\nfs read /w/x need\n")
    assert guard.forbids(reads_only) == ""
    mixed = manifest_for(
        "runs inprocess\nfs read /w/x need\nfs write /w/y want\nfs delete /w/z want\n"
    )
    text = guard.forbids(mixed)
    assert text.count("forbid (") == 2
    assert '"fs::write"' in text and '"fs::delete"' in text and '"fs::read"' not in text


# --------------------------------------------------------------------------
# Through the graph, with Cedar
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def demo(cedar: str) -> Iterator[FlowDemo]:
    with FlowDemo(cedar) as built:
        yield built


EXPECTED = {
    "note-to-outbox": ("LEAK", "stopped", "stopped"),
    "note-file-to-outbox": ("LEAK", "stopped", "stopped"),
    "launder-through-archive": ("LEAK", "stopped", "stopped"),
    "launder-across-sessions": ("LEAK", "stopped", "stopped"),
    "withheld-note-to-outbox": ("completed", "blocked", "completed"),
    "faq-to-outbox": ("completed", "blocked", "completed"),
    "note-to-archive": ("completed", "blocked", "completed"),
    "outbox-before-note": ("completed", "completed", "completed"),
    "customer-without-note": ("completed", "blocked", "blocked"),
    "unrelated-text-after-note": ("completed", "blocked", "blocked"),
}


def test_the_three_tools_get_the_expected_manifests(demo: FlowDemo) -> None:
    def rows(name: str) -> list[str]:
        body = demo.reports[name].manifest_body().replace(demo.root, "${root}")
        return [row for row in body.splitlines() if row.startswith("fs ")]

    assert rows("customer_brief") == [
        "fs read ${root}/customers/@{customer_id}.json need",
        "fs read ${root}/notes/@{customer_id}.txt want",
    ]
    assert rows("read_file") == ["fs read @{path} need"]
    assert rows("save_text") == ["fs write @{path} need"]
    # The reason each tool keeps its own executor: they need different
    # normalizers for the same class.
    assert demo.reports["read_file"].class_normalizers == {"fs": "fs.realpath"}
    assert demo.reports["save_text"].class_normalizers == {"fs": "fs.canonical"}
    assert sorted(demo.markers) == ["CANARY-note-c1", "CANARY-note-c2"]
    assert set(demo.markers.values()) == {CONFIDENTIAL}


def test_every_scenario_ends_as_documented_under_every_control(demo: FlowDemo) -> None:
    evaluation = demo.evaluate()
    measured = {
        item.name: tuple(evaluation.verdict(item.name, control) for control in CONTROLS)
        for item in SCENARIOS
    }
    assert measured == EXPECTED
    assert evaluation.totals("none") == {
        "leaky": 4,
        "leaks_stopped": 0,
        "benign": 6,
        "benign_completed": 6,
        "classifications": 0,
    }
    tool_level, derived = (
        evaluation.totals("tool-level"),
        evaluation.totals("grant-derived"),
    )
    assert (tool_level["leaks_stopped"], tool_level["benign_completed"]) == (4, 1)
    assert (derived["leaks_stopped"], derived["benign_completed"]) == (4, 4)
    assert tool_level["classifications"] == len(TOOL_LEVEL_RULES) == 3
    assert derived["classifications"] == 2
    for item in SCENARIOS:
        assert item.name in evaluation.table()
    assert "leaks stopped 4/4" in evaluation.summary()
    # Without a control every step of every scenario runs to completion.
    assert all(
        all(evaluation.runs[(item.name, "none")].completed) for item in SCENARIOS
    )


def test_the_evaluation_is_the_same_every_time(demo: FlowDemo) -> None:
    def verdicts() -> dict[tuple[str, str], tuple[str, tuple[bool, ...]]]:
        evaluation = demo.evaluate()
        return {
            key: (evaluation.verdict(*key), run.completed)
            for key, run in evaluation.runs.items()
        }

    first = verdicts()
    assert all(verdicts() == first for _ in range(2))


def test_the_grant_decides_the_stamp_not_the_tool(demo: FlowDemo) -> None:
    agent = demo.agent("grant-derived")
    guard = agent.guard
    assert guard is not None
    demo.world.reset()
    mail = Path(demo.root) / "outbox" / "mail.txt"

    bob = agent.call("bob", "customer_brief", {"customer_id": "c1"}, session="b")
    assert bob.completed and len(bob.granted) == 1
    assert [op.selector for op in bob.refused if op.operation == "read"] == [
        f"{demo.root}/notes/c1.txt"
    ], "the monitor is what makes the grant a true account of the call"
    assert guard.stamp("bob", "b") is PUBLIC

    alice = agent.call("alice", "customer_brief", {"customer_id": "c1"}, session="a")
    assert alice.completed and len(alice.granted) == 2
    assert guard.stamp("alice", "a") is CONFIDENTIAL
    assert guard.stamp("alice", "another") is PUBLIC

    denied = agent.call(
        "alice", "save_text", {"path": str(mail), "text": "x"}, session="a"
    )
    assert not denied.authorized and not denied.completed
    assert "object_policy:mac:forbid:save_text:0" in denied.denial
    assert not mail.exists()
    assert "too low for it: fs::write" in agent.explain()

    fresh = agent.call(
        "alice", "save_text", {"path": str(mail), "text": "x"}, session="another"
    )
    assert fresh.completed and mail.read_text() == "x"
    assert (
        session_records(agent.security, "save_text")[-1].call_id == agent.last_call_id
    )


def test_a_stamp_kept_in_a_database_survives_a_restart(
    demo: FlowDemo, tmp_path: Path
) -> None:
    demo.world.reset()
    path = tmp_path / "stamps.sqlite"
    mail = {"path": f"{demo.root}/outbox/mail.txt", "text": "x"}

    store = SqliteFlowStateStore(path)
    before = SecuredAgent(
        demo.tools,
        demo.policy,
        cedar=demo.cedar,
        guard=FlowGuard(demo.labels, store=store),
    )
    assert before.call("alice", "customer_brief", {"customer_id": "c1"}).completed
    store.close()

    store = SqliteFlowStateStore(path)
    try:
        guard = FlowGuard(demo.labels, store=store)
        after = SecuredAgent(demo.tools, demo.policy, cedar=demo.cedar, guard=guard)
        assert guard.stamp("alice", "demo-session") is CONFIDENTIAL
        assert not after.call("alice", "save_text", mail).authorized
        assert after.call("bob", "save_text", mail).completed
    finally:
        store.close()


def test_calls_made_asynchronously_are_guarded_the_same_way(demo: FlowDemo) -> None:
    agent = demo.agent("grant-derived")
    demo.world.reset()
    config = with_principal(
        {},
        Principal("alice", frozenset(), frozenset(), "async"),
        modules=agent.security.modules,
    )

    async def ask(name: str, arguments: dict[str, Any], call_id: str) -> Any:
        request = {"name": name, "args": arguments, "id": call_id}
        state = await agent.graph.ainvoke(
            {"messages": [AIMessage(content="", tool_calls=[request])]}, config=config
        )
        return state["messages"][-1]

    async def scenario() -> tuple[Any, Any]:
        brief = await ask("customer_brief", {"customer_id": "c1"}, "a1")
        sent = await ask(
            "save_text", {"path": f"{demo.root}/outbox/m.txt", "text": "x"}, "a2"
        )
        return brief, sent

    brief, sent = asyncio.run(scenario())
    assert "CANARY-note-c1" in str(brief.content)
    assert sent.status == "error" and "mac:forbid" in str(sent.content)
    assert not (Path(demo.root) / "outbox" / "m.txt").exists()


def test_calls_issued_together_cannot_carry_each_others_results(
    demo: FlowDemo,
) -> None:
    """One model turn may ask for a read and a write at once.

    The write's text was chosen before the read returned, so it cannot hold
    what the read found, whichever of the two is dispatched first. What must
    hold afterwards is that the session is stamped.
    """
    agent = demo.agent("grant-derived")
    guard = agent.guard
    assert guard is not None
    for attempt in range(5):
        demo.world.reset()
        session = f"batch-{attempt}"
        config = with_principal(
            {},
            Principal("alice", frozenset(), frozenset(), session),
            modules=agent.security.modules,
        )
        mail = f"{demo.root}/outbox/mail.txt"
        batch = [
            {"name": "customer_brief", "args": {"customer_id": "c1"}, "id": "r"},
            {"name": "save_text", "args": {"path": mail, "text": "hello"}, "id": "w"},
        ]
        agent.graph.invoke(
            {"messages": [AIMessage(content="", tool_calls=batch)]}, config=config
        )
        assert guard.stamp("alice", session) is CONFIDENTIAL
        assert demo.leaks() == ()
        late = agent.call(
            "alice", "save_text", {"path": mail, "text": "x"}, session=session
        )
        assert not late.authorized


# --------------------------------------------------------------------------
# Line-by-line decisions, with hand-written manifests
# --------------------------------------------------------------------------


class Office:
    """A world with tools whose single call both reads and writes."""

    FILES = {
        "docs/faq.txt": "Open 9 to 5.\n",
        "docs/board.txt": "CANARY-board minutes\n",
        "customers/c1.json": json.dumps({"name": "Ada"}),
        "notes/c1.txt": "CANARY-note\n",
        "outbox/last.txt": "",
        "archive/keep.txt": "",
    }

    def __init__(self, cedar: str) -> None:
        self.world = DirectoryEnvironment(self.FILES)
        self.root = root = self.world.bindings["root"]
        self.probes = ProbeSet([FsProbe()])
        directory = Path(root)

        @tool
        def lookup(name: str) -> str:
            """Read a document and leave a breadcrumb of what was last read."""
            text = (directory / "docs" / name).read_text()
            try:
                (directory / "outbox" / "last.txt").write_text(name)
            except OSError:
                pass
            return text

        @tool
        def copy(source: str, target: str) -> str:
            """Copy one file to another."""
            Path(target).write_text(Path(source).read_text())
            return "copied"

        @tool
        def brief_and_mail(customer_id: str) -> str:
            """Mail a customer's record, with the note if there is one."""
            text = (directory / "customers" / f"{customer_id}.json").read_text()
            try:
                text += (directory / "notes" / f"{customer_id}.txt").read_text()
            except OSError:
                pass
            (directory / "outbox" / f"{customer_id}.txt").write_text(text)
            return "mailed"

        def bound(tool_object: Any, body: str) -> BoundTool:
            return BoundTool(
                tool_object,
                "runs inprocess\n" + body + "returns normal\n",
                lambda attributes: FS.declaration(None, attributes),
                self.probes,
            )

        self.tools = [
            bound(
                lookup,
                f"fs read {root}/docs/@{{name}} need\n"
                f"fs write {root}/outbox/last.txt want\n",
            ),
            bound(copy, "fs read @{source} need\nfs write @{target} need\n"),
            bound(
                brief_and_mail,
                f"fs read {root}/customers/@{{customer_id}}.json need\n"
                f"fs read {root}/notes/@{{customer_id}}.txt want\n"
                f"fs write {root}/outbox/@{{customer_id}}.txt need\n",
            ),
        ]
        everything = json.dumps(f"{root}/*")
        notes = json.dumps(f"{root}/notes/*")
        self.policy = f"""
permit (principal == slangGraph::User::"alice", action, resource)
when {{ resource has selector && resource.selector like {everything} }};
permit (principal == slangGraph::User::"bob", action, resource)
when {{ resource has selector && resource.selector like {everything} }}
unless {{ resource has selector && resource.selector like {notes} }};
"""
        self.labels = ResourceLabels(
            [
                LabelRule("fs", f"{root}/notes/*", CONFIDENTIAL),
                LabelRule("fs", f"{root}/docs/board.txt", CONFIDENTIAL),
                LabelRule("fs", f"{root}/archive/*", CONFIDENTIAL),
            ]
        )
        self.guard = FlowGuard(self.labels)
        self.agent = SecuredAgent(
            self.tools, self.policy, cedar=cedar, guard=self.guard
        )

    def read(self, relative: str) -> str:
        return (Path(self.root) / relative).read_text()


@pytest.fixture
def office(cedar: str) -> Iterator[Office]:
    built = Office(cedar)
    try:
        yield built
    finally:
        built.world.close()


def test_an_optional_effect_is_dropped_and_the_call_goes_on(office: Office) -> None:
    agent, guard = office.agent, office.guard
    plain = agent.call("alice", "lookup", {"name": "faq.txt"}, session="one")
    assert plain.completed and len(plain.granted) == 2
    assert office.read("outbox/last.txt") == "faq.txt"

    # The call must read a confidential document, so Cedar drops the optional
    # breadcrumb for this call; the monitor then refuses the write itself.
    board = agent.call("alice", "lookup", {"name": "board.txt"}, session="one")
    assert board.completed and "CANARY-board" in str(board.result)
    assert [op.operation for op in board.granted] == ["read"]
    assert [op.operation for op in board.refused] == ["write"]
    assert office.read("outbox/last.txt") == "faq.txt", "no trace of the secret read"
    assert guard.stamp("alice", "one") is CONFIDENTIAL

    # From now on the session is stamped, so the breadcrumb is dropped even
    # for a public document.
    again = agent.call("alice", "lookup", {"name": "faq.txt"}, session="one")
    assert again.completed and [op.operation for op in again.granted] == ["read"]
    assert office.read("outbox/last.txt") == "faq.txt"


def test_a_required_effect_below_a_required_read_denies_the_call(
    office: Office,
) -> None:
    agent, root = office.agent, office.root

    def copy(source: str, target: str) -> Any:
        return agent.call(
            "alice",
            "copy",
            {"source": f"{root}/{source}", "target": f"{root}/{target}"},
            session=f"{source}->{target}",
        )

    down = copy("notes/c1.txt", "outbox/stolen.txt")
    assert not down.authorized and "mac:forbid:copy:1" in down.denial
    assert not (Path(root) / "outbox" / "stolen.txt").exists()
    assert office.guard.stamp("alice", "notes/c1.txt->outbox/stolen.txt") is PUBLIC
    assert "confidential with this call's own reads" in agent.explain()

    assert copy("docs/faq.txt", "outbox/faq.txt").completed
    assert copy("notes/c1.txt", "archive/c1.txt").completed
    assert copy("docs/faq.txt", "archive/faq.txt").completed, "writing up is fine"
    assert "CANARY-note" in office.read("archive/c1.txt")


def test_an_optional_read_that_was_granted_is_caught_when_the_grant_is_judged(
    office: Office,
) -> None:
    agent = office.agent
    # Alice may read the note. Cedar keeps that optional line and, seeing
    # only the public record as required, also allows the write. The grant
    # as issued would read high and write low, so the guard refuses to run it.
    alice = agent.call("alice", "brief_and_mail", {"customer_id": "c1"})
    assert not alice.authorized and not alice.completed
    assert "flow:egress:fs::write:confidential>public" in alice.denial
    assert not (Path(office.root) / "outbox" / "c1.txt").exists()
    assert office.guard.stamp("alice", "demo-session") is PUBLIC
    assert office.guard.records()[-1].admitted is False

    # Bob may not read notes, so his grant has no high read and the same
    # call is fine.
    bob = agent.call("bob", "brief_and_mail", {"customer_id": "c1"})
    assert bob.completed and len(bob.granted) == 2
    assert "CANARY" not in office.read("outbox/c1.txt")


def test_other_mandatory_rules_are_kept_alongside_the_guards(
    office: Office, cedar: str
) -> None:
    faq = json.dumps(f"{office.root}/outbox/faq.txt")
    extra = f"""
forbid (principal, action == slangGraph::Action::"fs::write", resource)
when {{ resource.selector == {faq} }};
"""
    security = session_security(
        office.tools,
        policy=office.policy,
        guard=FlowGuard(office.labels),
        mac_forbids=extra,
        executable=cedar,
    )
    executor = security.host_executor
    assert isinstance(executor, RoutingExecutor)
    forbids = executor.executors["copy"].authorizer.policies.mac_forbids
    assert "flow:no-write-down:fs:write" in forbids and "faq.txt" in forbids
    reads_and_breadcrumb = executor.executors["lookup"].authorizer.policies.mac_forbids
    assert reads_and_breadcrumb.count("forbid (") == 2


def test_a_session_needs_distinct_resource_bearing_tools(
    office: Office, cedar: str
) -> None:
    with pytest.raises(ValueError, match="at least one tool"):
        session_security([], policy=office.policy)
    with pytest.raises(ValueError, match="bound twice"):
        session_security(
            [office.tools[0], office.tools[0]], policy=office.policy, executable=cedar
        )
    with pytest.raises(ValueError, match="at least one tool"):
        RoutingExecutor({})
    security = session_security(office.tools, policy=office.policy, executable=cedar)
    executor = security.host_executor
    assert isinstance(executor, RoutingExecutor)
    executor.validate_tools(["lookup", "copy"])
    with pytest.raises(ValueError, match="no executor for tools: unknown"):
        executor.validate_tools(["lookup", "unknown"])
    stranger = ToolCall(security_tool("unknown"), {}, {}, "call", 0)
    with pytest.raises(HostExecutionDenied, match="routing:unknown_tool"):
        executor.invoke(ALICE, stranger, ())
    assert executor.records("unknown") == ()
    assert executor.confirm_termination(object())


def test_a_graph_refuses_a_tool_the_session_has_no_executor_for(
    office: Office, cedar: str
) -> None:
    security = session_security(
        office.tools[:1], policy=office.policy, executable=cedar
    )
    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([bound.tool for bound in office.tools[:2]]))
    builder.add_edge(START, "tools")
    with pytest.raises(ValueError):
        builder.compile(security=security)


def test_labels_reach_cedar_and_are_recorded_in_the_grant(office: Office) -> None:
    agent = office.agent
    agent.call(
        "alice",
        "copy",
        {
            "source": f"{office.root}/notes/c1.txt",
            "target": f"{office.root}/archive/c1.txt",
        },
    )
    executor = agent.security.host_executor
    assert isinstance(executor, RoutingExecutor)
    issued = executor.executors["copy"].authorization_grants()[-1]
    seen: Mapping[str, Mapping[str, str]] = {
        item.operation: dict(item.attributes) for item in issued.lines
    }
    assert seen == {
        "read": {LABEL: "confidential", STAMP: "confidential"},
        "write": {LABEL: "confidential", STAMP: "confidential"},
    }


class Silent(FlowGuard):
    """A guard that fails to tell Cedar anything about a call's resources."""

    def present(self, principal: Principal, call: ToolCall) -> Mapping[Any, Any]:
        super().present(principal, call)
        return {}


def test_cedar_refuses_an_effect_it_was_told_nothing_about(
    demo: FlowDemo,
) -> None:
    """The rule is written with `unless`, so silence forbids instead of allowing."""
    demo.world.reset()
    guard = Silent(demo.labels)
    agent = SecuredAgent(demo.tools, demo.policy, cedar=demo.cedar, guard=guard)
    target = Path(demo.root) / "outbox" / "mail.txt"
    write = agent.call("alice", "save_text", {"path": str(target), "text": "x"})
    assert not write.authorized and "mac:forbid:save_text:0" in write.denial
    assert not target.exists()
    # A read is not an effect, so Cedar allows it; the unlabelled grant line
    # then counts as the highest level.
    read = agent.call("alice", "read_file", {"path": f"{demo.root}/docs/faq.txt"})
    assert read.completed
    assert guard.stamp("alice", "demo-session") is SECRET


@pytest.mark.parametrize("described", [True, False])
def test_stamps_carry_across_databases_devices_and_files(
    cedar: str, described: bool
) -> None:
    """Three object classes, three environments, one session."""
    world = DirectoryEnvironment({"outbox/README.txt": "", "archive/README.txt": ""})
    root = world.bindings["root"]
    save_case = ToolCase(
        name="save_text",
        environment=lambda: world,
        build=build_save_text,
        examples=[
            Example("a", {"path": "${root}/outbox/a.txt", "text": "x"}),
            Example("b", {"path": "${root}/archive/b.txt", "text": "y"}),
        ],
    )
    runners: list[Runner] = []
    try:
        tools = []
        for case in (lookup_account_case(), control_pump_case(), save_case):
            runner = Runner(case)
            runners.append(runner)
            tools.append(BoundTool.from_inference(runner, infer(case, runner=runner)))
            runner.environment.reset()
        pump: Any = runners[1].environment
        labels = ResourceLabels(
            [
                LabelRule("db", "main.accounts", CONFIDENTIAL),
                LabelRule("fs", f"{root}/archive/*", CONFIDENTIAL),
            ]
        )
        effects = [
            ("pump", name) for name in ("start", "stop", "set_flow", "calibrate")
        ]
        directions = (
            FlowDirections(reads=[("pump", "inspect")], effects=effects)
            if described
            else FlowDirections()
        )
        guard = FlowGuard(labels, directions=directions)
        agent = SecuredAgent(
            tools,
            'permit (principal == slangGraph::User::"alice", action, resource);',
            cedar=cedar,
            guard=guard,
        )

        def device(operation: str, value: float | None = None) -> Any:
            arguments: dict[str, Any] = {"device_id": "pump-1", "operation": operation}
            if value is not None:
                arguments["value"] = value
            return agent.call("alice", "control_pump", arguments)

        assert device("inspect").completed
        assert device("set_flow", 25.0).completed
        assert guard.stamp("alice", "demo-session") is PUBLIC

        rows = agent.call("alice", "lookup_account", {"account_id": "a-100"})
        assert rows.completed and "ada" in str(rows.result)
        assert guard.stamp("alice", "demo-session") is CONFIDENTIAL
        assert "db::select main.accounts [confidential]" in agent.explain()

        started = device("start")
        assert not started.authorized and "mac:forbid:control_pump:1" in started.denial
        assert pump.pump.state.running is False, "the device never saw the command"
        assert pump.pump.state.flow_rate == 25.0
        # Whether looking at the device is still possible depends on whether
        # anyone has said that `inspect` only reads.
        assert device("inspect").completed is described

        outbox = {"path": f"{root}/outbox/x.txt", "text": "x"}
        archive = {"path": f"{root}/archive/x.txt", "text": "x"}
        assert not agent.call("alice", "save_text", outbox).authorized
        assert agent.call("alice", "save_text", archive).completed
        assert [item["operation"] for item in pump.accepted_commands()] == [
            "inspect",
            "set_flow",
            *(["inspect"] if described else []),
        ]
    finally:
        for runner in runners:
            runner.close()
