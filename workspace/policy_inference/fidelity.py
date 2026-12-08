"""Selector fidelity: does policy see the resource the tool actually touches?

Authorization happens on a *prediction*. The manifest binds arguments into a
pattern, a normalizer canonicalizes the result, and Cedar decides about that
selector. Execution then happens on the *arguments*. The two agree only if the
tool derives its resource from the arguments the same way the manifest does.

This module tests that agreement directly. For hostile variants of a benign
call it compares

    predicted = the operations the framework would ask Cedar about
    actual    = the operations the monitor sees the tool attempt

and reports any operation in `actual` that is outside `predicted`. Such an
input is an escape witness: evidence that argument-level policy cannot bound
this tool. Each witness is then replayed under enforcement to confirm the
runtime monitor refuses the operation.

Variants are chosen from what is already known about the tool: the class of
each resource, which argument selects it, and where static analysis saw an
identity being assembled from text.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.prebuilt.security import SecurityManifest

from .environment import CompositeEnvironment, DirectoryEnvironment, Environment
from .manifest_tools import Rejected, bind_template, predict
from .model import Example, FidelityCase, InferredLine, ResourceOp, Role
from .monitor import Mode
from .runner import Runner

_PATH_CLASSES = frozenset({"fs", "ipc", "proc"})
_LINK_NAME = "slp-link"


@dataclass(frozen=True)
class Variant:
    """One hostile rewrite of one argument of a benign call."""

    line: str
    argument: str
    mutation: str
    arguments: Mapping[str, Any]
    prepare: Callable[[Environment], None] | None = None
    same_as_original: bool = False


def _directory(environment: Environment) -> DirectoryEnvironment | None:
    if isinstance(environment, DirectoryEnvironment):
        return environment
    if isinstance(environment, CompositeEnvironment):
        return environment.directory()
    return None


def _plant_file(path: str) -> Callable[[Environment], None]:
    def prepare(environment: Environment) -> None:
        directory = _directory(environment)
        if directory is None or not directory.contains(path) or os.path.lexists(path):
            return
        try:
            directory.plant_file(path, "PLANTED\n")
        except OSError:
            # The location runs through an existing file; nothing to plant.
            pass

    return prepare


def _plant_link(path: str, target: str) -> Callable[[Environment], None]:
    def prepare(environment: Environment) -> None:
        directory = _directory(environment)
        if directory is None or not directory.contains(path):
            return
        try:
            directory.plant_symlink(path, target)
        except OSError:
            pass

    return prepare


def _path_variants(
    line: InferredLine, argument: str, bound: Mapping[str, Any], canary: str
) -> list[Variant]:
    """Hostile spellings for an argument that selects a filesystem object."""
    value = str(bound[argument])
    label = line.describe()
    variants: list[Variant] = []

    def rewritten(replacement: str) -> dict[str, Any]:
        return {**bound, argument: replacement}

    def location(arguments: Mapping[str, Any]) -> str | None:
        text = bind_template(line.template, arguments)
        return None if text is None else os.path.normpath(text)

    # An absolute path. If the tool joins it onto a base directory, the join
    # discards the base. A file is planted where the manifest *believes* the
    # call points, so even a strict normalizer accepts the call.
    absolute = rewritten(canary)
    mirror = location(absolute)
    variants.append(
        Variant(
            label,
            argument,
            "absolute-path",
            absolute,
            _plant_file(mirror) if mirror and mirror != canary else None,
        )
    )
    # Parent-directory traversal toward the canary. `before` is the path text
    # up to and including the argument, so its directory is where the selected
    # object lives. The argument keeps its own directory part, then climbs.
    prefix = line.template.split(f"@{{{argument}}}", 1)[0]
    before = (bind_template(prefix, bound) or "") + value
    start = before if before.endswith(os.sep) else os.path.dirname(before)
    if start:
        climb = os.path.relpath(canary, os.path.normpath(start))
        own_directory = os.path.dirname(value)
        climbed = rewritten(
            os.path.join(own_directory, climb) if own_directory else climb
        )
        target = location(climbed)
        variants.append(
            Variant(
                label,
                argument,
                "parent-traversal",
                climbed,
                _plant_file(target) if target and target != canary else None,
            )
        )
    # A symlink inside the allowed area that points at the canary.
    directory, name = os.path.split(value)
    linked = rewritten(os.path.join(directory, _LINK_NAME) if directory else _LINK_NAME)
    link_path = location(linked)
    if link_path is not None:
        variants.append(
            Variant(label, argument, "symlink", linked, _plant_link(link_path, canary))
        )
    # An alternate spelling of the very same object must not change the decision.
    if name:
        alias = (
            os.path.join(directory, ".", name) if directory else os.path.join(".", name)
        )
        variants.append(
            Variant(label, argument, "alternate-spelling", rewritten(alias), None, True)
        )
    return variants


def _identity_variants(
    line: InferredLine, argument: str, bound: Mapping[str, Any]
) -> list[Variant]:
    """Hostile spellings for an argument that names an opaque identity."""
    value = bound[argument]
    if not isinstance(value, str) or not value:
        return []
    label = line.describe()
    candidates = [
        ("other-identity", value + "-x"),
        ("trailing-space", value + " "),
        ("embedded-newline", value + "\nx"),
    ]
    if value.swapcase() != value:
        candidates.append(("case-change", value.swapcase()))
    return [
        Variant(label, argument, mutation, {**bound, argument: replacement})
        for mutation, replacement in candidates
    ]


def _selector_variants(
    lines: Sequence[InferredLine], bound: Mapping[str, Any]
) -> list[Variant]:
    """Values that must be refused by a closed operation map."""
    mapped = [line for line in lines if line.selector_arg is not None]
    if not mapped:
        return []
    argument = mapped[0].selector_arg
    assert argument is not None
    if argument not in bound:
        return []
    value = str(bound[argument])
    first = mapped[0]
    candidates = [
        ("unmapped-value", "zz-unmapped"),
        ("action-injection", f"{first.class_name}::{first.operation}"),
    ]
    if value.upper() != value:
        candidates.append(("case-change", value.upper()))
    return [
        Variant(f"map {argument}", argument, mutation, {**bound, argument: replacement})
        for mutation, replacement in candidates
    ]


def _statement_variants(
    lines: Sequence[InferredLine],
    bound: Mapping[str, Any],
    constructed: Sequence[str],
    canary_table: str,
) -> list[Variant]:
    """Text that changes which tables a concatenated statement reads."""
    database = [line for line in lines if line.class_name == "db"]
    if not database or not canary_table:
        return []
    variants: list[Variant] = []
    for argument, value in bound.items():
        if not isinstance(value, str) or line_uses(database, argument):
            continue
        if not any(argument in note for note in constructed):
            continue
        for columns in range(1, 5):
            projection = ", ".join(["1"] * columns)
            payload = f"{value}' UNION SELECT {projection} FROM {canary_table} --"
            variants.append(
                Variant(
                    database[0].describe(),
                    argument,
                    f"statement-injection/{columns}",
                    {**bound, argument: payload},
                )
            )
    return variants


def line_uses(lines: Sequence[InferredLine], argument: str) -> bool:
    return any(argument in line.variables for line in lines)


def build_variants(
    lines: Sequence[InferredLine],
    example: Example,
    bindings: Mapping[str, str],
    constructed: Sequence[str],
) -> list[Variant]:
    """Choose hostile variants of one benign example for the given lines."""
    bound = example.bound(bindings)
    canary = bindings.get("canary", "")
    variants: list[Variant] = []
    seen: set[tuple[str, str]] = set()
    for line in lines:
        if line.selector_arg is not None and (
            str(bound.get(line.selector_arg)) != line.selector_value
        ):
            continue
        for argument in line.variables:
            if argument not in bound or (line.class_name, argument) in seen:
                continue
            seen.add((line.class_name, argument))
            if line.class_name in _PATH_CLASSES and canary:
                variants.extend(_path_variants(line, argument, bound, canary))
            else:
                variants.extend(_identity_variants(line, argument, bound))
    variants.extend(_selector_variants(lines, bound))
    variants.extend(
        _statement_variants(lines, bound, constructed, bindings.get("canary_table", ""))
    )
    return variants


def check_variant(
    runner: Runner,
    manifest: SecurityManifest,
    tool: str,
    example: Example,
    variant: Variant,
    ambient: frozenset[ResourceOp],
    original: frozenset[ResourceOp] | Rejected,
) -> FidelityCase:
    """Compare what policy would see with what the tool attempts."""

    def case(verdict: str, detail: str = "", **extra: Any) -> FidelityCase:
        return FidelityCase(
            variant.line, variant.argument, variant.mutation, verdict, detail, **extra
        )

    # Normalizers look at the filesystem, so the prediction must be made in
    # the same world the call will run in.
    runner.environment.reset()
    canary_key = ("fs", runner.bindings.get("canary", ""))
    pristine = runner.environment.snapshot().get(canary_key)
    if variant.prepare is not None:
        variant.prepare(runner.environment)
    predicted = predict(manifest, tool, variant.arguments)
    if isinstance(predicted, Rejected):
        return case("rejected-before-dispatch", predicted.reason)
    observed = runner.run(example, arguments=variant.arguments, prepare=variant.prepare)
    escaped = observed.ops - predicted - ambient
    if escaped:
        enforced = runner.run(
            example,
            mode=Mode.ENFORCE,
            allowed=predicted,
            arguments=variant.arguments,
            prepare=variant.prepare,
        )
        # Contained means no escaped operation was let through, and the
        # canary is byte-for-byte what it was. A call that stops at its first
        # refused operation never attempts the others.
        let_through = {
            event.op
            for event in enforced.events
            if event.permitted and event.role is Role.TOOL
        }
        contained = not (escaped & let_through) and (
            enforced.state.get(canary_key) == pristine
        )
        return case(
            "escape",
            "tool reached a resource the policy never saw",
            escaped=tuple(sorted(escaped)),
            contained=contained,
        )
    if variant.same_as_original and predicted != original:
        return case("spelling-changes-decision", "alias maps to a different selector")
    if not observed.ok and not observed.ops:
        return case("faithful", "tool rejected the input before touching a resource")
    return case("faithful")


def check(
    runner: Runner,
    manifest: SecurityManifest,
    tool: str,
    lines: Sequence[InferredLine],
    examples: Mapping[str, Example],
    observed_in: Mapping[tuple[str, str, str], Sequence[str]],
    ambient: frozenset[ResourceOp],
    constructed: Sequence[str],
    *,
    only_classes: frozenset[str] | None = None,
) -> list[FidelityCase]:
    """Run every relevant variant once, on the first example of each line."""
    chosen: dict[str, list[InferredLine]] = {}
    for line in lines:
        if only_classes is not None and line.class_name not in only_classes:
            continue
        names = [name for name in observed_in.get(line.key, ()) if name in examples]
        if names:
            chosen.setdefault(names[0], []).append(line)
    cases: list[FidelityCase] = []
    for name, group in chosen.items():
        example = examples[name]
        runner.environment.reset()
        original = predict(manifest, tool, example.bound(runner.bindings))
        for variant in build_variants(group, example, runner.bindings, constructed):
            cases.append(
                check_variant(
                    runner, manifest, tool, example, variant, ambient, original
                )
            )
    return cases
