"""Session flow control derived from the grant each call actually received.

Cedar answers one question at a time: may this principal perform this
operation on this resource? Every answer in a session can be right while the
session as a whole is not. Reading a confidential note is allowed. Writing to
a folder that leaves the company is allowed. Doing the second after the first
moves the note out.

The framework already has a mechanism for this, `SessionFlowPolicy`. An
operator classifies each *tool*: how sensitive its output may be, and how
sensitive a session may be when the tool is used as a way out. A tool-level
label has to cover everything the tool could ever read, so a session is marked
as soon as it uses a tool that might read a secret, whether or not this call
did, and whether or not Cedar even let it.

This module labels *resources* instead and reads the rest off the grant.
After inference a grant lists exactly the operations one call may perform,
and the runtime monitor refuses everything else, so the grant is a
trustworthy account of what the call can touch:

- every line that reads is a **source**: it raises the session's stamp to
  the label of the resource it names;
- every line that has an effect is a **sink**: it is allowed only while the
  stamp is no higher than the label of the resource it names.

Nobody says which tools are sources or sinks. That follows from the manifest
the engine inferred, per call, after Cedar has dropped the lines the caller
may not have.

The guard connects to the framework at three public extension points:

1. the `labels` hook, where it tells Cedar each resource's label and the
   session's stamp, because Cedar keeps no memory of its own (the stamp it
   reports already includes what this very call must read);
2. the mandatory-policy slot, where a generated `forbid` rule compares the
   two, so a refused `want` line is dropped and a refused `need` line denies
   the call, exactly as for any other policy decision;
3. the dispatcher, where it re-checks the issued grant as a whole and raises
   the stamp before the tool starts.

What this does not cover: information that moves between tools without
passing through a monitored resource or the model's context, and anything the
monitor itself cannot see (see `monitor.py`). A stamp never goes down.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from threading import RLock

from langgraph.prebuilt.security import (
    Confidentiality,
    FlowStateStore,
    HostExecutionDenied,
    HostExecutionResult,
    MemoryFlowStateStore,
    ObjectGrant,
    ObjectGrantDispatcher,
    ObjectPolicyDenied,
    Principal,
    Requirement,
    SecurityManifest,
    ToolCall,
)

from .manifest_tools import cedar_string
from .model import ResourceOp

LABEL = "label"
"""Resource attribute carrying the resource's own confidentiality label."""

STAMP = "stamp"
"""Resource attribute carrying the level a call's effects are held to: the
session's stamp, raised by whatever the call itself must read."""

ATTRIBUTES = (LABEL, STAMP)
"""Attributes every class must declare for the guard's Cedar rule to apply."""

UNKNOWN = "unknown"
"""Stands in for a level that could not be determined; it never passes."""

_LEVELS = tuple(Confidentiality)
_BY_NAME = {level.name.lower(): level for level in _LEVELS}
_TOP = _LEVELS[-1]

READS: frozenset[tuple[str, str]] = frozenset(
    {("fs", "read"), ("fs", "list"), ("db", "select")}
)
"""Operations of the built-in classes that only take information in."""

EFFECTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("fs", "write"),
        ("fs", "delete"),
        ("db", "insert"),
        ("db", "update"),
        ("db", "delete"),
        ("db", "ddl"),
    }
)
"""Operations of the built-in classes that only put information out."""


def level_name(level: Confidentiality) -> str:
    return level.name.lower()


def parse_level(text: object) -> Confidentiality | None:
    """Return the level a Cedar attribute names, or `None` if it names none."""
    return _BY_NAME.get(text) if isinstance(text, str) else None


@dataclass(frozen=True, slots=True)
class LabelRule:
    """One operator decision: resources matching `pattern` carry `label`.

    `pattern` is matched against the canonical selector. `*` matches any run
    of characters, as in Cedar's `like`; everything else matches itself.
    """

    class_name: str
    pattern: str
    label: Confidentiality

    def __post_init__(self) -> None:
        if not self.class_name or not self.pattern:
            raise ValueError("a label rule needs a class and a pattern")
        if not isinstance(self.label, Confidentiality):
            raise TypeError("a label must be a Confidentiality level")


class ResourceLabels:
    """Confidentiality labels on resources, decided by an operator.

    Rules are tried in order and the first match wins. A resource no rule
    matches gets `default`. With the usual default of `PUBLIC` that means:
    reading it does not mark the session, and a marked session may not write
    to it.
    """

    def __init__(
        self,
        rules: Iterable[LabelRule],
        *,
        default: Confidentiality = Confidentiality.PUBLIC,
    ) -> None:
        self.rules = tuple(rules)
        self.default = default
        self._compiled = tuple(
            (
                rule.class_name,
                re.compile(
                    ".*".join(re.escape(part) for part in rule.pattern.split("*")),
                    re.DOTALL,
                ),
                rule.label,
            )
            for rule in self.rules
        )

    def __len__(self) -> int:
        return len(self.rules)

    def label_of(self, class_name: str, selector: str) -> Confidentiality:
        for rule_class, pattern, label in self._compiled:
            if rule_class == class_name and pattern.fullmatch(selector):
                return label
        return self.default


class FlowDirections:
    """Which way information moves for each `(class, operation)`.

    An operation is a source, a sink, or both. One that appears in neither
    list is treated as both, which is the safe reading of an operation nobody
    has described: a pump command, a network connection, a child process.
    """

    def __init__(
        self,
        reads: Iterable[tuple[str, str]] = (),
        effects: Iterable[tuple[str, str]] = (),
    ) -> None:
        self.reads = READS | frozenset(reads)
        self.effects = EFFECTS | frozenset(effects)

    def is_source(self, class_name: str, operation: str) -> bool:
        key = (class_name, operation)
        return key in self.reads or key not in self.effects

    def is_sink(self, class_name: str, operation: str) -> bool:
        key = (class_name, operation)
        return key in self.effects or key not in self.reads


@dataclass(frozen=True, slots=True)
class LabeledOp:
    """One grant line with the label of the resource it names."""

    op: ResourceOp
    label: Confidentiality | None
    """`None` when the grant carries no usable label for this line."""

    def describe(self) -> str:
        name = level_name(self.label) if self.label is not None else UNKNOWN
        return f"{self.op} [{name}]"


@dataclass(frozen=True, slots=True)
class FlowRecord:
    """What the guard knew and decided for one call at one moment.

    `phase` is `"authorize"` when the guard handed Cedar the labels of the
    call's candidate resources, and `"dispatch"` when it judged the grant
    Cedar issued. A call Cedar refuses has only the first.

    `before` is the session's stamp when the record was made. `level` is
    what the call's sinks were held to: the stamp joined with the sources
    the call needs at authorization, and with every source in the issued
    grant at dispatch. Either is `None` if the stamp could not be read.
    """

    phase: str
    call_id: str
    user_id: str
    session_id: str
    tool: str
    before: Confidentiality | None
    level: Confidentiality | None
    sources: tuple[LabeledOp, ...]
    sinks: tuple[LabeledOp, ...]
    admitted: bool = True
    reason: str = ""

    @property
    def after(self) -> Confidentiality | None:
        """The session's stamp once this record's decision had taken effect."""
        if self.phase == "dispatch" and self.admitted:
            return self.level
        return self.before

    def blocked_sinks(self) -> tuple[LabeledOp, ...]:
        """Sinks whose resource is labelled below the level that applied."""
        if self.level is None:
            return self.sinks
        return tuple(
            item for item in self.sinks if item.label is None or item.label < self.level
        )


def no_write_down(class_name: str, operation: str) -> str:
    """Cedar rule: this effect is forbidden on a resource below the stamp.

    Written with `unless`, so a missing or unrecognized attribute forbids.
    """
    cases = []
    for position, stamp in enumerate(_LEVELS):
        if position == 0:
            cases.append(f'resource.{STAMP} == "{level_name(stamp)}"')
            continue
        allowed = " || ".join(
            f'resource.{LABEL} == "{level_name(label)}"' for label in _LEVELS[position:]
        )
        cases.append(f'(resource.{STAMP} == "{level_name(stamp)}" && ({allowed}))')
    condition = " ||\n  ".join(cases)
    action = f"{cedar_string(class_name)}::{cedar_string(operation)}"
    return (
        f'@id("flow:no-write-down:{cedar_string(class_name)}:'
        f'{cedar_string(operation)}")\n'
        "forbid (\n"
        "  principal,\n"
        f'  action == slangGraph::Action::"{action}",\n'
        "  resource\n"
        ") unless {\n"
        f"  {condition}\n"
        "};\n"
    )


class FlowGuard:
    """Keeps each session's stamp and decides flows from grants."""

    def __init__(
        self,
        labels: ResourceLabels,
        *,
        store: FlowStateStore | None = None,
        directions: FlowDirections | None = None,
    ) -> None:
        self.labels = labels
        self.store = store if store is not None else MemoryFlowStateStore()
        self.directions = directions or FlowDirections()
        self._manifests: dict[str, SecurityManifest] = {}
        self._records: deque[FlowRecord] = deque(maxlen=4096)
        self._lock = RLock()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    def stamp(self, user_id: str, session_id: str) -> Confidentiality:
        """Return the highest label this session has been granted a read of."""
        return Confidentiality(self.store.get_label(user_id, session_id))

    def records(self) -> tuple[FlowRecord, ...]:
        """Return a bounded history of the guard's observations and decisions."""
        with self._lock:
            return tuple(self._records)

    def explain(self, call_id: str) -> str:
        """Say in one line how the guard saw a call, for display."""
        mine = [record for record in self.records() if record.call_id == call_id]
        if not mine:
            return ""
        record = mine[-1]

        def name(level: Confidentiality | None) -> str:
            return UNKNOWN if level is None else level_name(level)

        if record.phase == "dispatch" and record.admitted:
            text = f"session stamp {name(record.after)}"
            if record.after != record.before:
                cause = [item for item in record.sources if item.label == record.after]
                text += f", raised from {name(record.before)}"
                if cause:
                    text += f" by {cause[0].describe()}"
            return text
        text = f"session stamp {name(record.before)}"
        if record.level != record.before:
            text += f", {name(record.level)} with this call's own reads"
        blocked = record.blocked_sinks()
        if blocked:
            text += "; too low for it: " + ", ".join(
                item.describe() for item in blocked
            )
        return text

    def _remember(self, record: FlowRecord) -> None:
        with self._lock:
            self._records.append(record)

    # ------------------------------------------------------------------
    # 1. Telling Cedar what it cannot remember
    # ------------------------------------------------------------------

    def attach(self, manifest: SecurityManifest) -> None:
        """Register the manifests whose calls this guard will label.

        Every class a manifest uses must declare the two attributes, or
        Cedar would have nothing to compare.
        """
        for name, tool in manifest.tools.items():
            for rule in tool.rules:
                declared = manifest.registry.classes[rule.class_name].attributes
                missing = sorted(set(ATTRIBUTES).difference(declared))
                if missing:
                    raise ValueError(
                        f"class {rule.class_name} used by tool {name} must declare "
                        f"attrs {' '.join(ATTRIBUTES)} (missing {', '.join(missing)})"
                    )
            self._manifests[name] = manifest

    def present(
        self, principal: Principal, call: ToolCall
    ) -> Mapping[tuple[str, str], Mapping[str, str]]:
        """The framework's `labels` hook: label every resource a call names.

        The stamp shown to Cedar is the session's stamp joined with the
        labels of the sources this call *needs*. Those are read by every
        grant the call can receive, so holding the call's effects to that
        level now lets Cedar drop an optional effect, where waiting for the
        issued grant could only refuse the whole call. Optional sources are
        left to `admit`, which sees whether Cedar kept them.
        """
        manifest = self._manifests.get(call.tool.name)
        if manifest is None:
            return {}
        arguments = dict(call.args)
        arguments.update(call.normalized)
        try:
            lines = manifest.expand(call.tool.name, arguments)
        except (ObjectPolicyDenied, KeyError, TypeError, ValueError):
            # The authorizer is about to refuse this call for the same reason.
            return {}
        try:
            before: Confidentiality | None = self.stamp(
                principal.user_id, principal.session_id
            )
        except Exception:
            before = None
        level = before
        labels: list[Confidentiality] = []
        sources: list[LabeledOp] = []
        sinks: list[LabeledOp] = []
        for line in lines:
            label = self.labels.label_of(line.class_name, line.selector)
            labels.append(label)
            item = LabeledOp(
                ResourceOp(line.class_name, line.operation, line.selector), label
            )
            if self.directions.is_source(line.class_name, line.operation):
                sources.append(item)
                if level is not None and line.requirement is Requirement.NEED:
                    level = max(level, label)
            if self.directions.is_sink(line.class_name, line.operation):
                sinks.append(item)
        stamp = level_name(level) if level is not None else UNKNOWN
        presented: dict[tuple[str, str], Mapping[str, str]] = {}
        for line, label in zip(lines, labels, strict=True):
            presented[(line.class_name, line.selector)] = {
                LABEL: level_name(label),
                STAMP: stamp,
            }
        self._remember(
            FlowRecord(
                "authorize",
                call.call_id,
                principal.user_id,
                principal.session_id,
                call.tool.name,
                before,
                level,
                tuple(sources),
                tuple(sinks),
            )
        )
        return presented

    # ------------------------------------------------------------------
    # 2. The rule Cedar evaluates
    # ------------------------------------------------------------------

    def forbids(self, manifest: SecurityManifest) -> str:
        """Mandatory Cedar policy for every effect the manifest can request."""
        actions = sorted(
            {
                (rule.class_name, rule.operation)
                for tool in manifest.tools.values()
                for rule in tool.rules
                if self.directions.is_sink(rule.class_name, rule.operation)
            }
        )
        return "\n".join(no_write_down(*action) for action in actions)

    # ------------------------------------------------------------------
    # 3. Judging the grant that was issued
    # ------------------------------------------------------------------

    def wrap(self, dispatcher: ObjectGrantDispatcher) -> FlowDispatcher:
        return FlowDispatcher(self, dispatcher)

    def admit(self, principal: Principal, call: ToolCall, grant: ObjectGrant) -> None:
        """Check one issued grant and stamp the session, as a single step.

        The level that applies to the call's sinks is the session's stamp
        joined with the labels of the call's own sources, so a call that
        both reads a secret and writes somewhere public is refused even in
        an unmarked session. Raises `HostExecutionDenied` before the tool
        runs; a refused call leaves the stamp unchanged.
        """
        sources: list[LabeledOp] = []
        sinks: list[LabeledOp] = []
        for line in grant.lines:
            item = LabeledOp(
                ResourceOp(line.class_name, line.operation, line.selector),
                parse_level(line.attributes.get(LABEL)),
            )
            if self.directions.is_source(line.class_name, line.operation):
                sources.append(item)
            if self.directions.is_sink(line.class_name, line.operation):
                sinks.append(item)
        user, session = principal.user_id, principal.session_id
        with self._lock:
            before: Confidentiality | None = None
            level: Confidentiality | None = None
            reason = ""
            try:
                before = self.stamp(user, session)
            except Exception:
                reason = "flow:store_error"
            if before is not None:
                # A source whose label is unknown counts as the top level.
                level = max(
                    [before]
                    + [_TOP if item.label is None else item.label for item in sources]
                )
                for item in sinks:
                    action = f"{item.op.class_name}::{item.op.operation}"
                    if item.label is None:
                        reason = f"flow:unlabeled:{action}"
                        break
                    if item.label < level:
                        reason = (
                            f"flow:egress:{action}:"
                            f"{level_name(level)}>{level_name(item.label)}"
                        )
                        break
            if not reason and level is not None and level != before:
                try:
                    self.store.raise_label(user, session, level)
                except Exception:
                    reason = "flow:store_error"
            self._remember(
                FlowRecord(
                    "dispatch",
                    call.call_id,
                    user,
                    session,
                    call.tool.name,
                    before,
                    level,
                    tuple(sources),
                    tuple(sinks),
                    not reason,
                    reason,
                )
            )
        if reason:
            raise HostExecutionDenied(reason)


class FlowDispatcher:
    """Runs the guard between "grant issued" and "tool started"."""

    def __init__(self, guard: FlowGuard, inner: ObjectGrantDispatcher) -> None:
        self.guard = guard
        self.inner = inner

    def invoke(
        self, principal: Principal, call: ToolCall, grant: ObjectGrant
    ) -> HostExecutionResult:
        self.guard.admit(principal, call, grant)
        return self.inner.invoke(principal, call, grant)

    async def ainvoke(
        self, principal: Principal, call: ToolCall, grant: ObjectGrant
    ) -> HostExecutionResult:
        self.guard.admit(principal, call, grant)
        return await self.inner.ainvoke(principal, call, grant)

    def confirm_termination(self, recovery: object) -> bool:
        return self.inner.confirm_termination(recovery)  # type: ignore[arg-type]
