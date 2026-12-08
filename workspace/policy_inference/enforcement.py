"""Runtime grant enforcement for trusted in-process tools.

The framework's built-in dispatcher for `enforced_by trusted_tool` runs the
tool and then reports every grant line as exactly enforced, on the stated
assumption that a reviewed tool honors its grant. Nothing checks that
assumption while the tool runs.

`MonitoredDispatcher` replaces that assumption with a check. It is installed
through the framework's public `ObjectGrantDispatcher` extension point, so
Cedar authorization, grant construction, and receipt verification are all
unchanged. The only difference is what happens between "grant issued" and
"receipt returned": the tool body runs under the audit-hook monitor in
`ENFORCE` mode, every operation outside the grant is refused before it takes
effect, and what was attempted is retained for audit.

Given a `SandboxPolicy`, the dispatcher runs the tool in a child process that
the kernel confines to the same grant (`sandbox.py`), with the monitor inside
it. The monitor still decides every operation it sees; the kernel bounds what
it cannot see.
"""

from __future__ import annotations

import asyncio
import builtins
import hashlib
import json
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from langchain_core.tools import BaseTool
from langgraph.prebuilt.security import (
    ActivationEvidence,
    ActivationReceipt,
    CedarObjectAuthorizer,
    CedarPolicySet,
    DacOverrides,
    EnforcementKind,
    EnforcementMode,
    HostExecutionResult,
    ObjectClass,
    ObjectGrant,
    ObjectGrantDispatcher,
    ObjectGrantLine,
    ObjectPolicyHostExecutor,
    Principal,
    RuleEnforcement,
    SecurityConfig,
    SecurityManifest,
    SupportLevel,
    ToolCall,
    ToolDac,
)

from .manifest_tools import VARIABLE, owner_policy, parse_document
from .model import ObservedEvent, ResourceOp, Role
from .monitor import GrantViolation, Mode, MonitorSession, activate
from .probes import Probe, ProbeSet
from .runner import scoped_invoke
from .sandbox import (
    SandboxError,
    SandboxPolicy,
    confinement_for,
    run_confined,
    support,
)

ENFORCER_ID = "audit-hook-grant-monitor"


class MonitorEnforcer:
    """Tells the framework which grant lines the monitor can actually enforce.

    A class counts as enforceable only when a probe recognizes that exact
    operation. Anything else is reported unsupported, which the framework
    turns into a denial instead of a silent pass.
    """

    enforcer_id = ENFORCER_ID

    def __init__(self, probes: ProbeSet) -> None:
        self._probes = probes

    def supports(self, object_class: ObjectClass, line: ObjectGrantLine) -> bool:
        return object_class.enforced_by is EnforcementKind.TRUSTED_TOOL and (
            self._probes.supports(line.class_name, line.operation)
        )


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    """What one authorized call was allowed to do and what it attempted."""

    call_id: str
    principal: str
    tool: str
    granted: tuple[ResourceOp, ...]
    attempted: tuple[ObservedEvent, ...]
    notes: tuple[str, ...]
    completed: bool
    error: str = ""
    layer: str = ""
    """Kernel mechanisms that confined the call; empty when it ran in process."""

    @property
    def refused(self) -> tuple[ResourceOp, ...]:
        """Operations the tool attempted that the grant did not cover."""
        return tuple(event.op for event in self.attempted if not event.permitted)


def _json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha256(value: object) -> str:
    return hashlib.sha256(_json(value).encode()).hexdigest()


class ToolFailure(RuntimeError):
    """A confined tool raised an exception that cannot be rebuilt by name."""


@dataclass(frozen=True, slots=True)
class _Observed:
    """What a confined child reported about its own run.

    This is a report, not a measurement by the parent: it describes what the
    monitor inside the child saw. The kernel layer does not depend on it.
    """

    events: tuple[ObservedEvent, ...]
    notes: tuple[str, ...]
    layer: str = ""


def _report(session: MonitorSession) -> dict[str, object]:
    return {
        "events": [
            [
                event.op.class_name,
                event.op.operation,
                event.op.selector,
                event.role.value,
                event.permitted,
                event.detail,
                event.carried_class,
            ]
            for event in session.events
        ],
        "notes": list(session.notes),
    }


def _observed(reply: Mapping[str, object]) -> _Observed:
    events = []
    for item in reply.get("events") or ():  # type: ignore[attr-defined]
        class_name, operation, selector, role, permitted, detail, carried = item
        events.append(
            ObservedEvent(
                ResourceOp(str(class_name), str(operation), str(selector)),
                Role(role),
                bool(permitted),
                str(detail),
                str(carried),
            )
        )
    notes = tuple(str(note) for note in reply.get("notes") or ())  # type: ignore[attr-defined]
    return _Observed(tuple(events), notes, str(reply.get("layer", "")))


def _rebuilt(reply: Mapping[str, object]) -> Exception:
    """The exception a confined tool raised, rebuilt from its description.

    Only the name of a built-in exception class is honored. Nothing sent by
    the child is executed or unpickled.
    """
    name, message = str(reply.get("type", "")), str(reply.get("message", ""))
    kind = getattr(builtins, name, None)
    if isinstance(kind, type) and issubclass(kind, Exception):
        number = reply.get("errno")
        if issubclass(kind, OSError) and isinstance(number, int):
            text = str(reply.get("strerror") or message)
            filename = reply.get("filename")
            if isinstance(filename, str):
                return kind(number, text, filename)
            return kind(number, text)
        try:
            return kind(message)
        except Exception:
            pass
    return ToolFailure(f"{name}: {message}")


class MonitoredDispatcher:
    """Execute one trusted tool strictly within its authorized grant."""

    enforcer_id = ENFORCER_ID

    def __init__(
        self, tool: BaseTool, probes: ProbeSet, sandbox: SandboxPolicy | None = None
    ) -> None:
        if sandbox is not None and not support().available:
            # Asked to confine and unable to: refuse to exist, never downgrade.
            raise SandboxError(support().describe())
        self.tool = tool
        self.probes = probes
        self.sandbox = sandbox
        self._records: deque[ExecutionRecord] = deque(maxlen=1024)
        self._lock = RLock()

    def records(self) -> tuple[ExecutionRecord, ...]:
        """Return a bounded snapshot of per-call enforcement records."""
        with self._lock:
            return tuple(self._records)

    def invoke(
        self, principal: Principal, call: ToolCall, grant: ObjectGrant
    ) -> HostExecutionResult:
        allowed = frozenset(
            ResourceOp(line.class_name, line.operation, line.selector)
            for line in grant.lines
        )
        # Descriptor-normalized arguments replace their raw forms, exactly as
        # the framework's own trusted dispatcher does.
        arguments = {
            name: call.normalized.get(name, value) for name, value in call.args.items()
        }
        started = time.time()
        if self.sandbox is not None:
            return self._invoke_confined(principal, call, grant, allowed, arguments)
        session = MonitorSession(self.probes, mode=Mode.ENFORCE, allowed=allowed)
        try:
            value = scoped_invoke(self.tool, arguments, lambda: activate(session))
        except BaseException as exc:
            self._remember(principal, call, allowed, session, False, type(exc).__name__)
            raise
        self._remember(principal, call, allowed, session, True, "")
        receipt = self._receipt(principal, call, grant, allowed, session, started)
        return HostExecutionResult(value, receipt)

    def _invoke_confined(
        self,
        principal: Principal,
        call: ToolCall,
        grant: ObjectGrant,
        allowed: frozenset[ResourceOp],
        arguments: Mapping[str, object],
    ) -> HostExecutionResult:
        """Run the tool in a child that the kernel confines to the grant."""
        assert self.sandbox is not None
        started = time.time()
        confinement = confinement_for(allowed, self.probes)

        def body() -> dict[str, object]:
            session = MonitorSession(
                self.probes,
                mode=Mode.ENFORCE,
                allowed=allowed,
                allow_spawn=confinement.spawn,
                kernel_confined=True,
            )
            reply: dict[str, object]
            try:
                value = scoped_invoke(self.tool, arguments, lambda: activate(session))
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    reply = {
                        "status": "error",
                        "type": "ToolFailure",
                        "message": "the tool returned a value that is not JSON data",
                    }
                else:
                    reply = {"status": "ok", "value": value}
            except GrantViolation as exc:
                reply = {
                    "status": "refused",
                    "op": [exc.op.class_name, exc.op.operation, exc.op.selector],
                }
            except BaseException as exc:
                reply = {
                    "status": "error",
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "errno": getattr(exc, "errno", None),
                    "strerror": getattr(exc, "strerror", None),
                    "filename": getattr(exc, "filename", None),
                }
            reply.update(_report(session))
            return reply

        reply = run_confined(body, confinement, self.sandbox)
        observed = _observed(reply)
        status = reply.get("status")
        if status == "ok":
            self._remember(principal, call, allowed, observed, True, "")
            receipt = self._receipt(principal, call, grant, allowed, observed, started)
            return HostExecutionResult(reply.get("value"), receipt)
        if status == "refused":
            class_name, operation, selector = reply["op"]  # type: ignore[misc]
            self._remember(principal, call, allowed, observed, False, "GrantViolation")
            raise GrantViolation(ResourceOp(class_name, operation, selector))
        if status != "error":
            raise SandboxError("the confined process sent no usable reply")
        self._remember(
            principal, call, allowed, observed, False, str(reply.get("type"))
        )
        raise _rebuilt(reply)

    async def ainvoke(
        self, principal: Principal, call: ToolCall, grant: ObjectGrant
    ) -> HostExecutionResult:
        # The session is activated inside the worker thread, so starting that
        # thread is not itself judged against the tool's grant.
        return await asyncio.to_thread(self.invoke, principal, call, grant)

    def confirm_termination(self, recovery: object) -> bool:
        return True

    def _remember(
        self,
        principal: Principal,
        call: ToolCall,
        allowed: frozenset[ResourceOp],
        session: MonitorSession | _Observed,
        completed: bool,
        error: str,
    ) -> None:
        record = ExecutionRecord(
            call.call_id,
            principal.user_id,
            self.tool.name,
            tuple(sorted(allowed)),
            tuple(session.events),
            tuple(session.notes),
            completed,
            error,
            getattr(session, "layer", ""),
        )
        with self._lock:
            self._records.append(record)

    def _receipt(
        self,
        principal: Principal,
        call: ToolCall,
        grant: ObjectGrant,
        allowed: frozenset[ResourceOp],
        session: MonitorSession | _Observed,
        started: float,
    ) -> ActivationReceipt:
        context = _sha256(
            {
                "call": call.call_id,
                "principal": principal.user_id,
                "tool": self.tool.name,
            }
        )
        plan = _sha256(
            {
                "allowed": sorted(str(op) for op in allowed),
                "grant": grant.digest,
                "mechanism": ENFORCER_ID,
            }
        )
        observed = _sha256(
            sorted(
                [str(event.op), event.role.value, event.permitted]
                for event in session.events
            )
        )
        line_ids = frozenset(line.line_id for line in grant.lines)
        now = max(time.time(), started + 1e-6)
        evidence = ActivationEvidence(
            adapter_id=ENFORCER_ID,
            native_plan_digest=plan,
            context_digest=context,
            nonce=call.call_id,
            obligation_ids=line_ids,
            activated_at=started,
            expires_at=now + 60,
            # A digest of the observed operations, not a cryptographic
            # attestation: an in-process monitor holds no separate key.
            signature="unsigned-sha256:" + observed,
        )
        return ActivationReceipt(
            grant_digest=grant.digest,
            plan_digest=plan,
            host_digest=ENFORCER_ID,
            context_digest=context,
            nonce=call.call_id,
            mode=EnforcementMode.ENFORCED,
            evidence=(evidence,),
            activated_obligations=line_ids,
            valid_until=now + 60,
            rule_enforcement=tuple(
                RuleEnforcement(line.line_id, SupportLevel.EXACT, ENFORCER_ID)
                for line in grant.lines
            ),
        )


Labels = Callable[[Principal, ToolCall], Mapping[tuple[str, str], Mapping[str, str]]]
"""The framework's hook for attaching trusted attributes to a call's resources."""


def monitored_executor(
    tool: BaseTool,
    *,
    manifest: str,
    classes: str,
    policy: str,
    probes: Sequence[Probe] | ProbeSet,
    owner_ceiling: str | None = None,
    mac_forbids: str | Callable[[SecurityManifest], str] = "",
    owner: str = "application",
    executable: str | Path = "cedar",
    labels: Labels | None = None,
    wrap: Callable[[ObjectGrantDispatcher], ObjectGrantDispatcher] | None = None,
    sandbox: SandboxPolicy | None = None,
) -> ObjectPolicyHostExecutor:
    """Build the host executor that authorizes and monitors one tool.

    With `sandbox`, every call also runs in a child process that the kernel
    confines to its grant.

    `mac_forbids` may be a function of the parsed manifest, for mandatory
    rules that depend on which operations the tool requests. `wrap` receives
    the monitoring dispatcher and returns the one to install, which lets
    another check run between "grant issued" and "tool started".
    """
    if not isinstance(tool, BaseTool):
        raise TypeError("monitored_cedar_security requires a @tool-decorated BaseTool")
    probe_set = probes if isinstance(probes, ProbeSet) else ProbeSet(probes)
    name = tool.name
    document = f"{classes}\ntool {name} {{\n{manifest}\n}}\n"
    parsed = parse_document(document, MonitorEnforcer(probe_set))
    tool_manifest = parsed.tools[name]
    if tool_manifest.runs != "inprocess":
        raise ValueError("the audit-hook monitor enforces only `runs inprocess` tools")
    if owner_ceiling is None:
        operations: dict[tuple[str, str], list[str] | None] = {}
        for rule in tool_manifest.rules:
            key = (rule.class_name, rule.operation)
            if VARIABLE.search(rule.pattern) or operations.get(key, []) is None:
                operations[key] = None
                continue
            try:
                selector = parsed.registry.normalize(
                    rule.class_name, rule.pattern
                ).selector
            except ValueError:
                operations[key] = None
                continue
            pinned = operations.setdefault(key, [])
            assert pinned is not None
            pinned.append(selector)
        owner_ceiling = owner_policy(name, operations)
    forbids = mac_forbids if isinstance(mac_forbids, str) else mac_forbids(parsed)
    policies = CedarPolicySet({name: owner_ceiling}, policy, "", forbids)
    authorizer = CedarObjectAuthorizer(parsed, policies, executable=executable)
    monitored = MonitoredDispatcher(tool, probe_set, sandbox)
    return ObjectPolicyHostExecutor(
        authorizer,
        monitored if wrap is None else wrap(monitored),
        tool_owners={name: owner},
        labels=labels,
    )


def monitored_cedar_security(
    tool: BaseTool,
    *,
    manifest: str,
    classes: str,
    policy: str,
    probes: Sequence[Probe] | ProbeSet,
    owner_ceiling: str | None = None,
    mac_forbids: str = "",
    owner: str = "application",
    executable: str | Path = "cedar",
    labels: Labels | None = None,
    sandbox: SandboxPolicy | None = None,
) -> SecurityConfig:
    """Bind a manifest and Cedar policy to one tool, enforced at runtime.

    This mirrors `cedar_security` for resource-bearing manifests. `manifest`
    is an unnamed tool body, `classes` holds the class declarations it uses,
    and `policy` is the caller-facing Cedar permit policy. The difference is
    the dispatcher: each surviving grant line is enforced by the audit-hook
    monitor while the tool runs, not assumed.
    """
    executor = monitored_executor(
        tool,
        manifest=manifest,
        classes=classes,
        policy=policy,
        probes=probes,
        owner_ceiling=owner_ceiling,
        mac_forbids=mac_forbids,
        owner=owner,
        executable=executable,
        labels=labels,
        sandbox=sandbox,
    )
    return SecurityConfig(
        host_executor=executor,
        dac_overrides=DacOverrides({tool.name: ToolDac("__cedar__", {"*": "x"})}),
    )


def monitoring_dispatcher(dispatcher: object) -> MonitoredDispatcher | None:
    """Find the monitoring dispatcher behind any wrappers placed around it."""
    seen = 0
    while dispatcher is not None and seen < 8:
        if isinstance(dispatcher, MonitoredDispatcher):
            return dispatcher
        dispatcher = getattr(dispatcher, "inner", None)
        seen += 1
    return None


def execution_records(security: SecurityConfig) -> tuple[ExecutionRecord, ...]:
    """Return enforcement records from a config built by this module."""
    dispatcher = monitoring_dispatcher(
        getattr(security.host_executor, "dispatcher", None)
    )
    return dispatcher.records() if dispatcher is not None else ()
