"""Shared data model for the policy inference engine.

The engine reasons about *resource operations*: a class such as `fs`, an
operation such as `read`, and a canonical selector such as an absolute path.
Everything else in this module records what happened when a tool was executed
under observation or under a deliberate denial.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from string import Template
from types import MappingProxyType
from typing import Any

_TEMPLATE_VARIABLE = re.compile(r"@\{([A-Za-z_][A-Za-z0-9_]*)\}")


class Role(str, Enum):
    """Why an observed operation happened."""

    TOOL = "tool"
    """The tool's own behavior; a candidate manifest line."""

    TRANSPORT = "transport"
    """A channel that only carries operations of a higher-level class."""

    BASELINE = "baseline"
    """Interpreter housekeeping such as imports; visible but never ablated."""


class Necessity(str, Enum):
    """Outcome of denying one operation and re-running the same call."""

    NECESSARY = "necessary"
    OPTIONAL = "optional"
    INCIDENTAL = "incidental"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, slots=True, order=True)
class ResourceOp:
    """One concrete operation on one canonical resource identity."""

    class_name: str
    operation: str
    selector: str

    def __str__(self) -> str:
        return f"{self.class_name}::{self.operation} {self.selector}"

    @property
    def resource(self) -> tuple[str, str]:
        """Return the `(class, selector)` pair naming the touched resource."""
        return (self.class_name, self.selector)


@dataclass(frozen=True, slots=True)
class ObservedEvent:
    """One operation attempt recorded by the runtime monitor."""

    op: ResourceOp
    role: Role
    permitted: bool
    detail: str = ""
    carried_class: str = ""


@dataclass(frozen=True, slots=True)
class Example:
    """One invocation of the tool used as evidence.

    String argument values may contain `${name}` placeholders, which are
    replaced by environment bindings such as `${root}` before the call.
    """

    name: str
    args: Mapping[str, Any]
    synthesized: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))

    def bound(self, bindings: Mapping[str, str]) -> dict[str, Any]:
        """Return concrete arguments for one environment."""
        return {
            name: Template(value).safe_substitute(bindings)
            if isinstance(value, str)
            else value
            for name, value in self.args.items()
        }


ResourceKey = tuple[str, str]
"""`(class, selector)` key used by environment snapshots."""


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Everything observable about one execution of the tool."""

    status: str
    value_digest: str
    value_type: str
    error: str
    state: Mapping[ResourceKey, str]
    events: tuple[ObservedEvent, ...]
    notes: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def ops(self) -> frozenset[ResourceOp]:
        """Operations the tool attempted, whether or not they were permitted."""
        return frozenset(event.op for event in self.events if event.role is Role.TOOL)

    @property
    def transports(self) -> frozenset[ResourceOp]:
        return frozenset(
            event.op for event in self.events if event.role is Role.TRANSPORT
        )

    @property
    def baseline_ops(self) -> frozenset[ResourceOp]:
        return frozenset(
            event.op for event in self.events if event.role is Role.BASELINE
        )

    @property
    def violations(self) -> frozenset[ResourceOp]:
        return frozenset(event.op for event in self.events if not event.permitted)


def digest_value(value: Any) -> str:
    """Return a stable digest of a tool result without retaining its content.

    Tool results can be sensitive, so evidence stores only this digest.
    """
    try:
        text = json.dumps(value, sort_keys=True, default=repr, ensure_ascii=True)
    except (TypeError, ValueError):
        text = repr(value)
    return hashlib.sha256(text.encode()).hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class AblationRecord:
    """Result of denying exactly one operation in one example."""

    example: str
    op: ResourceOp
    necessity: Necessity
    reason: str
    revealed: tuple[ResourceOp, ...] = ()
    joint: bool = False


@dataclass(frozen=True, slots=True)
class StaticSite:
    """One statically reachable resource operation in the tool's source."""

    class_name: str
    operation: str
    symbol: str
    location: str
    arg_sources: tuple[str, ...] = ()
    guards: tuple[str, ...] = ()
    tolerated: bool = False
    literal: str | None = None
    heuristic: bool = False
    prefix: str | None = None


@dataclass(frozen=True, slots=True)
class FidelityCase:
    """One adversarial variant compared against the manifest's prediction."""

    line: str
    argument: str
    mutation: str
    verdict: str
    detail: str = ""
    escaped: tuple[ResourceOp, ...] = ()
    contained: bool | None = None


@dataclass(slots=True)
class LineEvidence:
    """Evidence ladder for one abstract manifest line."""

    declared: bool = False
    static_sites: list[StaticSite] = field(default_factory=list)
    observed_in: list[str] = field(default_factory=list)
    necessary_in: list[str] = field(default_factory=list)
    optional_in: list[str] = field(default_factory=list)
    incidental_in: list[str] = field(default_factory=list)
    inconclusive_in: list[str] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)
    attribution: str = "literal"
    fidelity: list[FidelityCase] = field(default_factory=list)
    synthesized_only: bool = False

    @property
    def level(self) -> str:
        """Highest rung reached: necessary > observed > static > declared."""
        if self.necessary_in or self.optional_in:
            return "necessary" if self.necessary_in else "optional"
        if self.observed_in:
            return "observed"
        if self.static_sites:
            return "static"
        return "declared" if self.declared else "none"


@dataclass(slots=True)
class InferredLine:
    """One candidate manifest rule together with its evidence."""

    class_name: str
    operation: str
    template: str
    requirement: str
    selector_arg: str | None = None
    selector_value: str | None = None
    evidence: LineEvidence = field(default_factory=LineEvidence)
    confidence: str = "low"
    confidence_reason: str = ""

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.class_name, self.operation, self.template)

    @property
    def variables(self) -> tuple[str, ...]:
        return tuple(_TEMPLATE_VARIABLE.findall(self.template))

    def describe(self) -> str:
        prefix = (
            f"map {self.selector_arg}={self.selector_value} "
            if self.selector_arg is not None
            else ""
        )
        return (
            f"{prefix}{self.class_name} {self.operation} "
            f"{self.template} {self.requirement}"
        )


@dataclass(frozen=True, slots=True)
class Finding:
    """A review item: something a human should look at before deployment."""

    kind: str
    severity: str
    message: str


@dataclass(frozen=True, slots=True)
class Need:
    """One thing a granted operation requires the kernel to permit.

    `kind` is `file` (rights among read, write, exec), `tree` (rights among
    list, read, write, create, remove, applying to what a directory
    contains), `tcp` (target is a port), or `unix` (target is a socket path).
    A probe states the needs of its class; the sandbox turns them into rules.
    """

    kind: str
    target: str
    rights: frozenset[str] = frozenset()
