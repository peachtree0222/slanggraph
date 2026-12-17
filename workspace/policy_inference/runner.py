"""Execute one tool repeatedly under controlled, monitored conditions.

A run is an experiment: one call, from one starting state, under one set of
permitted and refused operations. For a tool that behaves the same way every
time, repeating an experiment whose three ingredients are all unchanged can
only produce the result already on record. `Runner.reuse_identical_runs`
lets the runner answer such a repeat from that record. It is off unless
switched on, because whether the tool is deterministic is something the
caller has to establish first by actually running it twice.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any

from langchain_core.tools import BaseTool

from .environment import Environment, fingerprint_of
from .manifest_tools import abstract
from .model import Example, ResourceOp, RunOutcome, digest_value
from .monitor import GrantViolation, Mode, MonitorSession, activate
from .probes import Probe, ProbeSet, default_probes

ERROR_TEXT_LIMIT = 160


def _default_probes(_environment: Environment) -> Sequence[Probe]:
    return default_probes()


def _validation_text(exc: Exception) -> str | None:
    """Return the message of a pydantic validation error without its input.

    pydantic quotes the rejected arguments in the message and shortens them
    in the middle, and it appends a link that names its own version. Neither
    says how the call failed, and both make the message depend on where and
    with what the call was run.
    """
    errors, title = getattr(exc, "errors", None), getattr(exc, "title", None)
    if not callable(errors) or not isinstance(title, str):
        return None
    try:
        details = errors(include_url=False, include_context=False, include_input=False)
    except TypeError:
        return None
    parts = [f"{len(details)} validation error{'' if len(details) == 1 else 's'}"]
    parts.append(f"for {title}")
    for detail in details:
        where = ".".join(str(item) for item in detail.get("loc", ()))
        parts.append(f"{where} {detail.get('msg', '')} [type={detail.get('type', '')}]")
    return " ".join(parts)


def describe_error(exc: Exception, bindings: Mapping[str, str]) -> str:
    """Describe a failed call the same way wherever its world was built.

    Every run builds its world in a new temporary directory, so a message
    that holds a path is compared and shown with `${name}` in place of the
    location. That only works on a whole path. The locations are therefore
    named before the message is shortened, and a validation error is put
    together from its parts, because pydantic shortens the arguments it
    quotes by itself.
    """
    text = _validation_text(exc)
    if text is None:
        text = str(exc)
    text = abstract(" ".join(text.split()), bindings)
    return f"{type(exc).__name__}: {text[:ERROR_TEXT_LIMIT]}"


@dataclass(frozen=True)
class ToolCase:
    """Everything the engine needs to study one tool.

    Args:
        name: Identifier used in reports.
        environment: Factory for the disposable world the tool runs in.
        build: Create the tool for one environment, bound to its locations.
        examples: Benign invocations; the evidence for what the tool needs.
        probes: Object classes the monitor should recognize in that environment.
        negatives: Malformed invocations that are expected to fail safely.
        reference_manifest: Optional hand-written manifest body to audit.
        description: One line shown in reports.
        refusals: Well-formed calls the tool itself is expected to refuse,
            such as a payment over the limit. They show whether taking
            authority away from the tool turns a refusal into a completed call.
    """

    name: str
    environment: Callable[[], Environment]
    build: Callable[[Environment], Any]
    examples: Sequence[Example]
    probes: Callable[[Environment], Sequence[Probe]] = _default_probes
    negatives: Sequence[Example] = ()
    reference_manifest: str | None = None
    description: str = ""
    refusals: Sequence[Example] = ()


def underlying_function(tool: Any) -> Callable[..., Any]:
    """Return the Python function that implements a tool."""
    function = getattr(tool, "func", None)
    if callable(function):
        return function
    if isinstance(tool, BaseTool):
        return tool._run
    return tool


def tool_name(tool: Any) -> str:
    name = getattr(tool, "name", None)
    return name if isinstance(name, str) and name else tool.__name__


def scoped_invoke(
    tool: Any,
    arguments: Mapping[str, Any],
    enter: Callable[[], AbstractContextManager[Any]],
) -> Any:
    """Invoke a tool with `enter()` wrapped around its own function body only.

    Argument validation and framework callbacks stay outside the monitored
    region, so observations describe the tool's code and nothing else. The
    same routine is used for inference and for enforcement, which keeps the
    two views of a tool identical.
    """
    function = getattr(tool, "func", None)
    if isinstance(tool, BaseTool) and callable(function):

        @functools.wraps(function)
        def scoped(*args: Any, **kwargs: Any) -> Any:
            with enter():
                return function(*args, **kwargs)

        return tool.model_copy(update={"func": scoped}).invoke(dict(arguments))
    if isinstance(tool, BaseTool):
        with enter():
            return tool.invoke(dict(arguments))
    with enter():
        return tool(**arguments)


_RunKey = tuple[str, str, frozenset[ResourceOp], frozenset[ResourceOp], str]


class Runner:
    """Owns one environment and replays calls against it.

    `runs` counts the experiments asked for. `reused` counts how many of them
    were answered from an identical earlier run instead of executing the tool
    again; it stays zero unless `reuse_identical_runs` is switched on.
    """

    def __init__(self, case: ToolCase) -> None:
        self.case = case
        self.environment = case.environment()
        self.environment.reset()
        self.tool = case.build(self.environment)
        self.probes = ProbeSet(case.probes(self.environment))
        self.runs = 0
        self.reused = 0
        self._remembered: dict[_RunKey, RunOutcome] | None = None
        self._pristine: str | None = None

    @property
    def bindings(self) -> Mapping[str, str]:
        return self.environment.bindings

    @property
    def reusing(self) -> bool:
        return self._remembered is not None

    def reuse_identical_runs(self, enabled: bool) -> bool:
        """Start or stop answering repeated experiments from earlier results.

        Returns whether reuse is now on. It stays off when the environment
        cannot give a fingerprint of its state, because then two starting
        states cannot be told apart. Switching it off forgets every result.

        Only switch this on for a tool already seen to be deterministic.
        """
        self._remembered = None
        self._pristine = None
        if not enabled:
            return False
        self.environment.reset()
        pristine = fingerprint_of(self.environment)
        if pristine is None:
            return False
        self._pristine = pristine
        self._remembered = {}
        return True

    def _key(
        self,
        bound: Mapping[str, Any],
        mode: Mode,
        allowed: frozenset[ResourceOp],
        denied: frozenset[ResourceOp],
        prepared: bool,
    ) -> _RunKey | None:
        """Identify an experiment by everything that can influence its result."""
        # Without `prepare` the run starts from the freshly reset state.
        start = fingerprint_of(self.environment) if prepared else self._pristine
        if start is None:
            return None
        try:
            # Plain data only. An arbitrary object could look the same in
            # text and still make the tool behave differently.
            json.dumps(bound)
            arguments = repr(sorted(bound.items()))
        except (TypeError, ValueError):
            return None
        return (arguments, mode.value, allowed, denied, start)

    def run(
        self,
        example: Example,
        *,
        mode: Mode = Mode.OBSERVE,
        allowed: Iterable[ResourceOp] = (),
        denied: Iterable[ResourceOp] = (),
        prepare: Callable[[Environment], None] | None = None,
        arguments: Mapping[str, Any] | None = None,
    ) -> RunOutcome:
        """Reset the world, run one call, and describe everything observable.

        An experiment that repeats an earlier one is answered from its result.
        When it starts from the pristine state, that is known before anything
        is touched, so the world is not even reset: nothing will run in it.
        Callers that read the environment afterwards reset it themselves.
        """
        bound = (
            dict(arguments) if arguments is not None else example.bound(self.bindings)
        )
        allowed, denied = frozenset(allowed), frozenset(denied)
        self.runs += 1
        key: _RunKey | None = None
        if self._remembered is not None and prepare is None:
            key = self._key(bound, mode, allowed, denied, False)
            earlier = self._remembered.get(key) if key is not None else None
            if earlier is not None:
                self.reused += 1
                return earlier
        self.environment.reset()
        if prepare is not None:
            prepare(self.environment)
            if self._remembered is not None:
                key = self._key(bound, mode, allowed, denied, True)
                earlier = self._remembered.get(key) if key is not None else None
                if earlier is not None:
                    self.reused += 1
                    return earlier
        outcome = self._execute(bound, mode, allowed, denied)
        if key is not None and self._remembered is not None:
            self._remembered[key] = outcome
        return outcome

    def _execute(
        self,
        bound: Mapping[str, Any],
        mode: Mode,
        allowed: frozenset[ResourceOp],
        denied: frozenset[ResourceOp],
    ) -> RunOutcome:
        session = MonitorSession(self.probes, mode=mode, allowed=allowed, denied=denied)
        try:
            value = scoped_invoke(self.tool, bound, lambda: activate(session))
        except GrantViolation as exc:
            status = "error"
            error = (
                f"PermissionError: {exc.op.class_name}::{exc.op.operation} was denied"
            )
            digest, value_type = "", ""
        except Exception as exc:
            status = "error"
            error = describe_error(exc, self.bindings)
            digest, value_type = "", ""
        else:
            status, error = "ok", ""
            digest, value_type = digest_value(value), type(value).__name__
        return RunOutcome(
            status=status,
            value_digest=digest,
            value_type=value_type,
            error=error,
            state=dict(self.environment.snapshot()),
            events=tuple(session.events),
            notes=tuple(session.notes),
        )

    def close(self) -> None:
        self.environment.close()
