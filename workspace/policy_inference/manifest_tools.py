"""Bridge to the framework's manifest language.

Inference never re-implements what the framework already decides. Templates
are bound and normalized by the framework's own registry, candidate manifests
are parsed by the framework's own parser, and the resources a call would be
authorized for are computed by the framework's own `expand`. What the engine
predicts is therefore exactly what Cedar would later be asked about.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from langgraph.prebuilt.security import (
    EnforcementKind,
    ObjectClass,
    ObjectClassEnforcer,
    ObjectClassRegistry,
    ObjectPolicyDenied,
    SecurityManifest,
    parse_security_manifest,
)

from .model import InferredLine, ResourceOp
from .probes import EXTRA_NORMALIZERS, ClassSpec

VARIABLE = re.compile(r"@\{([A-Za-z_][A-Za-z0-9_]*)\}")
_UNSAFE_PATTERN = re.compile(r"[\s#;{}\x00-\x1f\x7f]")
_UNSAFE_VALUE = re.compile(r"[\s#;{}\x00-\x1f\x7f]")
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*\Z")
_PRINTABLE_ASCII = re.compile(r"[\x20-\x7e]*\Z")


class NormalizerBench:
    """Run any registered normalizer exactly as the framework would."""

    def __init__(self, names: Iterable[str]) -> None:
        self._registry = ObjectClassRegistry(normalizers=EXTRA_NORMALIZERS)
        self._classes: dict[str, str] = {}
        for index, name in enumerate(dict.fromkeys(names)):
            class_name = f"bench{index}"
            self._registry.register(
                ObjectClass(
                    class_name,
                    frozenset({"probe"}),
                    f"kind{index}",
                    name,
                    frozenset(),
                    EnforcementKind.TRUSTED_TOOL,
                )
            )
            self._classes[name] = class_name

    def apply(self, normalizer: str, value: str) -> str | None:
        """Return the canonical selector, or `None` when the value is rejected."""
        try:
            return self._registry.normalize(self._classes[normalizer], value).selector
        except (KeyError, TypeError, ValueError):
            return None


def bind_template(template: str, arguments: Mapping[str, Any]) -> str | None:
    """Substitute `@{name}` variables the way the framework does."""
    missing = False

    def replace(match: re.Match[str]) -> str:
        nonlocal missing
        name = match.group(1)
        if name not in arguments:
            missing = True
            return ""
        return str(arguments[name])

    result = VARIABLE.sub(replace, template)
    return None if missing else result


def pattern_problem(template: str) -> str | None:
    """Explain why a template cannot be written as one manifest token."""
    literal = VARIABLE.sub("", template)
    if not template:
        return "empty object pattern"
    if _UNSAFE_PATTERN.search(literal):
        return "pattern contains whitespace or manifest syntax characters"
    return None


def selector_value_problem(value: str) -> str | None:
    if not value or _UNSAFE_VALUE.search(value):
        return "selector value contains whitespace or manifest syntax characters"
    return None


def render_body(lines: Sequence[InferredLine], returns: str) -> str:
    """Render the unnamed manifest body accepted by `cedar_security`."""
    rows = ["runs inprocess"]
    rows.extend(line.describe() for line in lines)
    rows.append(f"returns {returns}")
    return "\n".join(rows) + "\n"


def render_document(
    tool_name: str,
    body: str,
    specs: Iterable[ClassSpec],
    normalizers: Mapping[str, str],
) -> str:
    """Render a standalone document: class blocks followed by one tool block."""
    if not _IDENTIFIER.fullmatch(tool_name):
        raise ValueError(f"tool name is not a manifest identifier: {tool_name!r}")
    blocks = [spec.declaration(normalizers.get(spec.name)) for spec in specs]
    indented = "\n".join(f"  {row}" for row in body.strip().splitlines())
    blocks.append(f"tool {tool_name} {{\n{indented}\n}}\n")
    return "\n".join(blocks)


def parse_document(document: str, enforcer: ObjectClassEnforcer) -> SecurityManifest:
    """Parse with the framework's parser, registering this project's hooks."""
    return parse_security_manifest(
        document,
        source="<inferred manifest>",
        normalizers=EXTRA_NORMALIZERS,
        enforcers={EnforcementKind.TRUSTED_TOOL: enforcer},
    )


@dataclass(frozen=True, slots=True)
class Rejected:
    """The framework refused to construct a grant for this call."""

    reason: str


def predict(
    manifest: SecurityManifest, tool_name: str, arguments: Mapping[str, Any]
) -> frozenset[ResourceOp] | Rejected:
    """Return the operations Cedar would be asked to authorize for one call."""
    try:
        lines = manifest.expand(tool_name, arguments)
    except ObjectPolicyDenied as exc:
        return Rejected(str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        return Rejected(f"{type(exc).__name__}: {exc}")
    return frozenset(
        ResourceOp(line.class_name, line.operation, line.selector) for line in lines
    )


def cedar_string(value: str) -> str:
    """Escape text for a Cedar string literal."""
    return json.dumps(value, ensure_ascii=True)[1:-1]


def owner_policy(
    tool_name: str, operations: Mapping[tuple[str, str], Sequence[str] | None]
) -> str:
    """Generate the tool-owner ceiling.

    `operations` maps each `(class, operation)` the tool may request to the
    exact selectors it may request it on, or to `None` when the resource is
    chosen by an argument. The framework's generated ceiling permits every
    operation on any resource; pinning fixed resources here means a later
    policy edit cannot widen what the tool can ever be granted.
    """
    tool = cedar_string(tool_name)
    policies = [
        '@id("bound-tool:call")\n'
        "permit (\n"
        "  principal,\n"
        '  action == slangGraph::Action::"call",\n'
        f'  resource == slangGraph::Tool::"{tool}"\n'
        ");\n"
    ]
    for (class_name, operation), selectors in sorted(operations.items()):
        condition = f'context.tool == slangGraph::Tool::"{tool}"'
        if selectors and all(_PRINTABLE_ASCII.fullmatch(item) for item in selectors):
            alternatives = " ||\n   ".join(
                f'resource.selector == "{cedar_string(item)}"'
                for item in sorted(set(selectors))
            )
            condition += f" &&\n  ({alternatives})"
        policies.append(
            f'@id("bound-tool:{cedar_string(class_name)}:{cedar_string(operation)}")\n'
            "permit (\n"
            "  principal,\n"
            f'  action == slangGraph::Action::"{cedar_string(class_name)}::'
            f'{cedar_string(operation)}",\n'
            "  resource\n"
            ") when {\n"
            f"  {condition}\n"
            "};\n"
        )
    return "\n".join(policies)


def suggested_principal_policy(
    lines: Sequence[InferredLine],
    observed: Mapping[tuple[str, str, str], Sequence[str]],
) -> str:
    """Draft a caller policy from the selectors seen in examples.

    Who may hold an authority is an organizational decision that code cannot
    reveal. This text is a starting point for a reviewer and is never used by
    the engine itself.
    """
    rows = [
        "// SUGGESTION ONLY. Not inferred from code: who may receive each",
        "// capability is an organizational decision. Replace the principal and",
        "// review every selector before using this policy.",
        "",
    ]
    for line in lines:
        selectors = sorted(set(observed.get(line.key, ())))
        if not selectors or not all(
            _PRINTABLE_ASCII.fullmatch(item) for item in selectors
        ):
            continue
        alternatives = " ||\n  ".join(
            f'resource.selector == "{cedar_string(item)}"' for item in selectors
        )
        rows.append(
            "permit (\n"
            '  principal == slangGraph::User::"REPLACE_ME",\n'
            f'  action == slangGraph::Action::"{cedar_string(line.class_name)}::'
            f'{cedar_string(line.operation)}",\n'
            "  resource\n"
            ") when {\n"
            f"  {alternatives}\n"
            "};\n"
        )
    return "\n".join(rows)


def abstract(text: str, bindings: Mapping[str, str]) -> str:
    """Replace environment locations with `${name}` for display."""
    result = text
    for name, value in sorted(bindings.items(), key=lambda item: -len(item[1])):
        if value.startswith("/"):
            result = result.replace(value, "${" + name + "}")
    return result


def rebase(text: str, source: Mapping[str, str], target: Mapping[str, str]) -> str:
    """Move a template from the inference environment to a deployment."""
    result = text
    for name, value in sorted(source.items(), key=lambda item: -len(item[1])):
        if value and name in target:
            result = result.replace(value, target[name])
    return result
