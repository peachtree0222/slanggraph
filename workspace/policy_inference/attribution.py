"""Which arguments determine which resource identities.

A manifest line such as `fs read @{path}` claims that the `path` argument
names the file the tool reads. The engine establishes that claim by
experiment instead of by reading names.

1. **Canary runs.** One argument at a time is marked with a string that occurs
   nowhere else. If a resource identity moves and now contains the marker, that
   argument determines that identity, and the marker's position shows where.
   Audit events fire before an operation is attempted, so the attempt is
   visible even when the marked resource does not exist.
2. **Fallbacks**, used only when a marked call is rejected before it reaches
   the resource: an identity that equals a normalized argument, or identities
   that differ across examples exactly where an argument differs.
3. Anything left is a fixed, ambient resource and becomes a literal.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .manifest_tools import NormalizerBench, bind_template
from .model import Example, ResourceOp, RunOutcome
from .runner import Runner

CANARY = "zqcanaryqz"
NUMERIC_CANARY = "70107"


@dataclass(frozen=True, slots=True)
class Attribution:
    """How one concrete resource identity is derived from the arguments."""

    template: str
    method: str

    @property
    def is_literal(self) -> bool:
        return self.method == "literal"


AttributionMap = dict[tuple[str, ResourceOp], Attribution]


def _mark(value: Any) -> tuple[Any, str] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value:
        return value + CANARY, CANARY
    if isinstance(value, int):
        return int(f"{value}{NUMERIC_CANARY}"), NUMERIC_CANARY
    return None


def _from_spans(selector: str, spans: Sequence[tuple[int, int, str]]) -> str:
    parts: list[str] = []
    cursor = 0
    for start, end, name in sorted(spans):
        if start < cursor:
            continue
        parts.append(selector[cursor:start])
        parts.append(f"@{{{name}}}")
        cursor = end
    parts.append(selector[cursor:])
    return "".join(parts)


def _matches(
    template: str,
    arguments: Mapping[str, Any],
    selector: str,
    bench: NormalizerBench,
    normalizers: Sequence[str],
) -> bool:
    bound = bind_template(template, arguments)
    if bound is None:
        return False
    return bound == selector or any(
        bench.apply(name, bound) == selector for name in normalizers
    )


def _environment_prefix(selector: str, bindings: Mapping[str, str]) -> int:
    """Length of the environment location a selector starts with.

    That part is fixed by the environment, not by any argument, and its
    directory name is random. Searching it for argument text would make
    attribution depend on what the temporary directory happens to be called.
    """
    best = 0
    for value in bindings.values():
        if value.startswith("/") and selector.startswith(value) and len(value) > best:
            best = len(value)
    return best


def _bounded_occurrence(selector: str, text: str, offset: int = 0) -> int | None:
    """Return where `text` occurs exactly once as a whole token after `offset`."""
    if not text:
        return None
    found: list[int] = []
    index = selector.find(text, offset)
    while index >= 0:
        end = index + len(text)
        before = selector[index - 1] if index else ""
        after = selector[end] if end < len(selector) else ""
        if not (before.isalnum() or after.isalnum()):
            found.append(index)
        index = selector.find(text, index + 1)
    return found[0] if len(found) == 1 else None


def attribute(
    runner: Runner,
    examples: Sequence[Example],
    baselines: Mapping[str, RunOutcome],
    bench: NormalizerBench,
    candidates: Callable[[str], Sequence[str]],
) -> AttributionMap:
    """Derive a template for every operation of every successful example."""
    result: AttributionMap = {}
    constant: dict[tuple[str, ResourceOp], set[str]] = {}
    bound_arguments: dict[str, dict[str, Any]] = {}
    for example in examples:
        base = baselines[example.name]
        if not base.ok:
            continue
        bound = example.bound(runner.bindings)
        bound_arguments[example.name] = bound
        spans: dict[ResourceOp, list[tuple[int, int, str]]] = {}
        whole: dict[ResourceOp, str] = {}
        for name, value in bound.items():
            marked = _mark(value)
            if marked is None:
                continue
            marked_value, token = marked
            variant = runner.run(example, arguments={**bound, name: marked_value})
            text = str(value)
            for op in sorted(base.ops):
                if variant.ok and op in variant.ops:
                    constant.setdefault((example.name, op), set()).add(name)
                for normalizer in candidates(op.class_name):
                    if bench.apply(normalizer, text) != op.selector:
                        continue
                    moved = bench.apply(normalizer, str(marked_value))
                    if moved is not None and (
                        ResourceOp(op.class_name, op.operation, moved) in variant.ops
                    ):
                        whole[op] = name
            for seen in sorted(variant.ops):
                position = seen.selector.lower().find(
                    token, _environment_prefix(seen.selector, runner.bindings)
                )
                if position < 0:
                    continue
                original = (
                    seen.selector[:position] + seen.selector[position + len(token) :]
                )
                candidate = ResourceOp(seen.class_name, seen.operation, original)
                start = position - len(text)
                if (
                    candidate in base.ops
                    and start >= 0
                    and seen.selector[start:position].lower() == text.lower()
                ):
                    spans.setdefault(candidate, []).append((start, position, name))
        for op in sorted(base.ops):
            if op in whole:
                result[(example.name, op)] = Attribution(f"@{{{whole[op]}}}", "canary")
            elif op in spans:
                template = _from_spans(op.selector, spans[op])
                if _matches(
                    template, bound, op.selector, bench, candidates(op.class_name)
                ):
                    result[(example.name, op)] = Attribution(template, "canary")

    pending = [
        (example.name, op)
        for example in examples
        if baselines[example.name].ok
        for op in sorted(baselines[example.name].ops)
        if (example.name, op) not in result
    ]
    # A template proven on one example explains the same operation elsewhere.
    known: dict[tuple[str, str], list[Attribution]] = {}
    for (_, op), attribution in result.items():
        bucket = known.setdefault((op.class_name, op.operation), [])
        if attribution not in bucket:
            bucket.append(attribution)
    for key in list(pending):
        name, op = key
        for attribution in known.get((op.class_name, op.operation), ()):
            if _matches(
                attribution.template,
                bound_arguments[name],
                op.selector,
                bench,
                candidates(op.class_name),
            ):
                result[key] = attribution
                pending.remove(key)
                break
    # The identity equals a normalized argument, but marking it was rejected.
    for key in list(pending):
        name, op = key
        for argument, value in bound_arguments[name].items():
            if argument in constant.get(key, ()) or _mark(value) is None:
                continue
            if any(
                bench.apply(normalizer, str(value)) == op.selector
                for normalizer in candidates(op.class_name)
            ):
                result[key] = Attribution(f"@{{{argument}}}", "argument")
                pending.remove(key)
                break
    # Identities differ across examples exactly where an argument differs.
    proposals: dict[tuple[str, str, str], list[tuple[tuple[str, ResourceOp], str]]] = {}
    for key in pending:
        name, op = key
        for argument, value in bound_arguments[name].items():
            if argument in constant.get(key, ()) or _mark(value) is None:
                continue
            text = str(value)
            start = _bounded_occurrence(
                op.selector, text, _environment_prefix(op.selector, runner.bindings)
            )
            if start is None:
                continue
            template = (
                op.selector[:start]
                + f"@{{{argument}}}"
                + op.selector[start + len(text) :]
            )
            proposals.setdefault((op.class_name, op.operation, template), []).append(
                (key, text)
            )
    for (_, _, template), supporters in proposals.items():
        if len({text for _, text in supporters}) < 2:
            continue
        for key, _ in supporters:
            if key in pending:
                result[key] = Attribution(template, "alignment")
                pending.remove(key)
    for name, op in pending:
        result[(name, op)] = Attribution(op.selector, "literal")
    return result
