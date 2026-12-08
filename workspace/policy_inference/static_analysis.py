"""Static candidates: every resource operation the tool's source could perform.

Dynamic evidence says what a tool did on the inputs it was given. Static
analysis supplies the other bound: what the code could do on inputs nobody
tried. The engine uses that for three things only.

- A reachable operation that was never observed is reported as a coverage gap.
- String literals an argument is compared against, such as the operation names
  of a dispatch table, are used to synthesize inputs for unvisited branches.
- Whether an argument flows into a resource's identity corroborates the
  dynamic attribution of that resource to that argument.

The analysis is *reflective*: it starts from the live function object, so
closure variables, module globals, and instance attributes resolve to the real
objects instead of to guesses based on names. It never calls the code under
analysis, apart from a short list of pure helpers used to fold constants.
"""

from __future__ import annotations

import ast
import inspect
import os
import pathlib
import re
import socket
import sqlite3
import sysconfig
import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .model import StaticSite
from .probes import ProbeSet

_UNKNOWN: Any = object()
_MAX_DEPTH = 6
_MAX_FUNCTIONS = 80
_TOLERATED_EXCEPTIONS = frozenset(
    {
        "BaseException",
        "EnvironmentError",
        "Exception",
        "FileNotFoundError",
        "IOError",
        "OSError",
        "PermissionError",
    }
)
_SQL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "insert",
        re.compile(r"\bINSERT\s+(?:OR\s+\w+\s+)?INTO\s+([A-Za-z_][\w.]*)", re.I),
    ),
    (
        "update",
        re.compile(r"\bUPDATE\s+(?:OR\s+\w+\s+)?([A-Za-z_][\w.]*)\s+SET\b", re.I),
    ),
    ("delete", re.compile(r"\bDELETE\s+FROM\s+([A-Za-z_][\w.]*)", re.I)),
    (
        "ddl",
        re.compile(
            r"\b(?:CREATE|DROP|ALTER)\s+TABLE\s+(?:IF\s+(?:NOT\s+)?EXISTS\s+)?"
            r"([A-Za-z_][\w.]*)",
            re.I,
        ),
    ),
    ("select", re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_][\w.]*)", re.I)),
)
_FOLDABLE: frozenset[Any] = frozenset(
    {str, os.fspath, os.path.join, pathlib.Path, pathlib.PurePath}
)
_DYNAMIC_NAMES = frozenset({"eval", "exec", "compile", "__import__"})


@dataclass(frozen=True)
class _Value:
    """Abstract value of one expression."""

    deps: frozenset[str] = frozenset()
    obj: Any = _UNKNOWN
    kind: Any = None
    alias: str | None = None
    family: str = ""
    prefix: str = ""

    @property
    def known(self) -> bool:
        return self.obj is not _UNKNOWN


@dataclass(frozen=True)
class StaticReport:
    """What the source can do, and what the analysis could not see."""

    sites: tuple[StaticSite, ...]
    literals: Mapping[str, tuple[str, ...]]
    dynamic_features: tuple[str, ...]
    notes: tuple[str, ...]
    functions: tuple[str, ...]
    parameters: tuple[str, ...]
    defaults: Mapping[str, Any]
    constructed_identities: tuple[str, ...] = ()

    def sites_for(self, class_name: str, operation: str) -> tuple[StaticSite, ...]:
        return tuple(
            site
            for site in self.sites
            if site.class_name == class_name and site.operation in {operation, "*"}
        )


@dataclass
class _Payload:
    carrier: str
    deps: frozenset[str]
    location: str
    guards: tuple[str, ...]
    tolerated: bool


@dataclass
class _State:
    probes: ProbeSet
    sites: list[StaticSite] = field(default_factory=list)
    literals: dict[str, set[str]] = field(default_factory=dict)
    dynamic: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    payloads: list[_Payload] = field(default_factory=list)
    constructed: list[str] = field(default_factory=list)
    active: set[Any] = field(default_factory=set)


def analyze(function: Callable[..., Any], probes: ProbeSet) -> StaticReport:
    """Analyze one tool function and everything of the user's code it calls."""
    state = _State(probes)
    target = inspect.unwrap(function)
    parameters: tuple[str, ...] = ()
    defaults: dict[str, Any] = {}
    try:
        signature = inspect.signature(target)
        parameters = tuple(signature.parameters)
        defaults = {
            name: parameter.default
            for name, parameter in signature.parameters.items()
            if parameter.default is not inspect.Parameter.empty
        }
    except (TypeError, ValueError) as exc:
        state.notes.append(f"signature unavailable: {exc}")
    bound = {name: _Value(frozenset({name}), alias=name) for name in parameters}
    _FunctionAnalysis(state, target, bound, (), False, 0).run()
    for payload in state.payloads:
        _expand_payload(state, payload)
    unique: dict[tuple[Any, ...], StaticSite] = {}
    for site in state.sites:
        unique.setdefault(
            (site.class_name, site.operation, site.location, site.literal), site
        )
    return StaticReport(
        sites=tuple(unique.values()),
        literals={
            name: tuple(sorted(values)) for name, values in state.literals.items()
        },
        dynamic_features=tuple(dict.fromkeys(state.dynamic)),
        notes=tuple(dict.fromkeys(state.notes)),
        functions=tuple(dict.fromkeys(state.functions)),
        parameters=parameters,
        defaults=defaults,
        constructed_identities=tuple(dict.fromkeys(state.constructed)),
    )


def _expand_payload(state: _State, payload: _Payload) -> None:
    """Turn "bytes sent on a device transport" into candidate device operations."""
    spec = state.probes.specs[payload.carrier]
    candidates: list[tuple[str, str]] = []
    for parameter in sorted(payload.deps):
        for literal in sorted(state.literals.get(parameter, ())):
            if literal in spec.operations:
                candidates.append((parameter, literal))
    if not candidates:
        state.sites.append(
            StaticSite(
                payload.carrier,
                "*",
                "socket.sendall",
                payload.location,
                tuple(sorted(payload.deps)),
                payload.guards,
                payload.tolerated,
            )
        )
        return
    for parameter, literal in candidates:
        state.sites.append(
            StaticSite(
                payload.carrier,
                literal,
                "socket.sendall",
                payload.location,
                tuple(sorted(payload.deps)),
                (f"{parameter} == {literal!r}", *payload.guards),
                payload.tolerated,
            )
        )


def _is_user_code(function: Any) -> bool:
    try:
        file = inspect.getsourcefile(function)
    except TypeError:
        return False
    if not file or not os.path.isfile(file):
        return False
    paths = sysconfig.get_paths()
    for key in ("stdlib", "platstdlib", "purelib", "platlib"):
        root = paths.get(key)
        if root and os.path.commonpath(
            [os.path.realpath(file), os.path.realpath(root)]
        ) == (os.path.realpath(root)):
            return False
    return True


def _qualified(target: Any) -> str:
    module = getattr(target, "__module__", None) or ""
    name = getattr(target, "__qualname__", None) or getattr(target, "__name__", "")
    if isinstance(target, type) and issubclass(target, pathlib.PurePath):
        return "pathlib.Path"
    owner = getattr(target, "__self__", None)
    if owner is not None and not inspect.ismodule(owner):
        owner_type = owner if isinstance(owner, type) else type(owner)
        return f"{_kind_name(owner_type)}.{getattr(target, '__name__', name)}"
    if module in {"posixpath", "ntpath", "genericpath"}:
        module = "os.path"
    if module in {"_io", "io"} and name == "open":
        return "builtins.open"
    if module in {"posix", "nt"}:
        module = "os"
    return f"{module}.{name}" if module else name


def _kind_name(kind: Any) -> str:
    if isinstance(kind, type):
        if issubclass(kind, pathlib.PurePath):
            return "pathlib.Path"
        if issubclass(kind, socket.socket):
            return "socket.socket"
        if issubclass(kind, sqlite3.Connection | sqlite3.Cursor):
            return "sqlite3.Connection"
        return f"{kind.__module__}.{kind.__qualname__}"
    return str(kind)


def _short(text: str, limit: int = 70) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class _FunctionAnalysis:
    """Abstract interpretation of one function body."""

    def __init__(
        self,
        state: _State,
        function: Any,
        bound: Mapping[str, _Value],
        guards: tuple[str, ...],
        tolerated: bool,
        depth: int,
        receiver: _Value | None = None,
    ) -> None:
        self.state = state
        self.function = function
        self.locals: dict[str, _Value] = dict(bound)
        self.guards = list(guards)
        self.tolerated = tolerated
        self.depth = depth
        self.receiver = receiver
        self.scope: dict[str, Any] = {}
        self.file = "<unknown>"
        self.first_line = 1
        self.carrier: str = ""
        self.sources: dict[str, ast.expr] = {}

    # ------------------------------------------------------------------

    def run(self) -> None:
        function = self.function
        key = (getattr(function, "__code__", function), self.receiver is not None)
        if (
            key in self.state.active
            or self.depth > _MAX_DEPTH
            or len(self.state.functions) >= _MAX_FUNCTIONS
        ):
            return
        try:
            lines, self.first_line = inspect.getsourcelines(function)
            tree = ast.parse(textwrap.dedent("".join(lines)))
            node = next(
                item
                for item in ast.walk(tree)
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
            )
            file = inspect.getsourcefile(function) or "<unknown>"
            relative = os.path.relpath(file) if os.path.isabs(file) else file
            self.file = file if relative.startswith("..") else relative
            closure = inspect.getclosurevars(function)
            self.scope = {**closure.builtins, **closure.globals, **closure.nonlocals}
        except (OSError, TypeError, ValueError, SyntaxError, StopIteration) as exc:
            name = getattr(function, "__qualname__", repr(function))
            self.state.notes.append(
                f"source unavailable for {name}: {type(exc).__name__}"
            )
            return
        self.state.functions.append(
            f"{getattr(function, '__qualname__', '?')} ({self.file}:{self.first_line})"
        )
        arguments = node.args
        names = [
            item.arg
            for item in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        ]
        if self.receiver is not None and names:
            self.locals[names[0]] = self.receiver
        for name in names:
            self.locals.setdefault(name, _Value())
        self.state.active.add(key)
        try:
            self._block(node.body)
        except RecursionError:
            self.state.notes.append(
                f"analysis of {node.name} exceeded the recursion limit"
            )
        finally:
            self.state.active.discard(key)

    def _location(self, node: ast.AST) -> str:
        return f"{self.file}:{self.first_line + getattr(node, 'lineno', 1) - 1}"

    # ------------------------------------------------------------------
    # Statements
    # ------------------------------------------------------------------

    def _block(self, statements: list[ast.stmt]) -> None:
        pushed = 0
        for statement in statements:
            self._statement(statement)
            if (
                isinstance(statement, ast.If)
                and not statement.orelse
                and statement.body
                and isinstance(statement.body[-1], ast.Raise | ast.Return)
            ):
                # Validation style: the code below runs only when the test fails.
                self.guards.append(f"not ({_short(ast.unparse(statement.test))})")
                pushed += 1
        del self.guards[len(self.guards) - pushed :]

    def _statement(self, node: ast.stmt) -> None:
        if isinstance(node, ast.Assign):
            value = self._eval(node.value)
            for target in node.targets:
                self._bind(target, value)
                if isinstance(target, ast.Name):
                    self.sources[target.id] = node.value
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                self._bind(node.target, self._eval(node.value))
        elif isinstance(node, ast.AugAssign):
            current = self._eval(node.target)
            value = self._eval(node.value)
            self._bind(node.target, _Value(current.deps | value.deps))
        elif isinstance(node, ast.If):
            test = _short(ast.unparse(node.test))
            self._eval(node.test)
            self._guarded(node.body, test)
            self._guarded(node.orelse, f"not ({test})")
        elif isinstance(node, ast.For | ast.AsyncFor):
            iterable = self._eval(node.iter)
            self._bind(node.target, _Value(iterable.deps))
            self._block(node.body)
            self._block(node.orelse)
        elif isinstance(node, ast.While):
            self._eval(node.test)
            self._block(node.body)
            self._block(node.orelse)
        elif isinstance(node, ast.With | ast.AsyncWith):
            for item in node.items:
                value = self._eval(item.context_expr)
                if item.optional_vars is not None:
                    self._bind(item.optional_vars, value)
            self._block(node.body)
        elif isinstance(node, ast.Try):
            previous = self.tolerated
            self.tolerated = previous or self._tolerates(node.handlers)
            self._block(node.body)
            self.tolerated = previous
            for handler in node.handlers:
                self._block(handler.body)
            self._block(node.orelse)
            self._block(node.finalbody)
        elif isinstance(node, ast.Match):
            subject = self._eval(node.subject)
            text = _short(ast.unparse(node.subject))
            for case in node.cases:
                literals = _pattern_literals(case.pattern)
                if subject.alias and literals:
                    self.state.literals.setdefault(subject.alias, set()).update(
                        literals
                    )
                label = " | ".join(repr(item) for item in literals) or "..."
                self._guarded(case.body, f"{text} matches {label}")
        elif isinstance(node, ast.Return | ast.Expr):
            if node.value is not None:
                self._eval(node.value)
        elif isinstance(node, ast.Raise):
            if node.exc is not None:
                self._eval(node.exc)
        elif isinstance(node, ast.Assert):
            self._eval(node.test)

    def _guarded(self, statements: list[ast.stmt], guard: str) -> None:
        if not statements:
            return
        self.guards.append(guard)
        try:
            self._block(statements)
        finally:
            self.guards.pop()

    @staticmethod
    def _tolerates(handlers: list[ast.ExceptHandler]) -> bool:
        for handler in handlers:
            if handler.body and isinstance(handler.body[-1], ast.Raise):
                continue
            if handler.type is None:
                return True
            names = (
                handler.type.elts
                if isinstance(handler.type, ast.Tuple)
                else [handler.type]
            )
            for name in names:
                text = ast.unparse(name).rsplit(".", 1)[-1]
                if text in _TOLERATED_EXCEPTIONS:
                    return True
        return False

    def _bind(self, target: ast.expr, value: _Value) -> None:
        if isinstance(target, ast.Name):
            self.locals[target.id] = value
        elif isinstance(target, ast.Tuple | ast.List):
            for element in target.elts:
                self._bind(element, _Value(value.deps))
        elif isinstance(target, ast.Starred):
            self._bind(target.value, _Value(value.deps))

    # ------------------------------------------------------------------
    # Expressions
    # ------------------------------------------------------------------

    def _eval(self, node: ast.expr | None) -> _Value:
        if node is None:
            return _Value()
        if isinstance(node, ast.Name):
            if node.id in self.locals:
                return self.locals[node.id]
            if node.id in self.scope:
                return _Value(obj=self.scope[node.id])
            return _Value()
        if isinstance(node, ast.Constant):
            return _Value(obj=node.value)
        if isinstance(node, ast.Attribute):
            base = self._eval(node.value)
            return _Value(base.deps, _attribute(base, node.attr))
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.BinOp):
            left, right = self._eval(node.left), self._eval(node.right)
            deps = left.deps | right.deps
            is_path = _is_path(left) or _is_path(right)
            if isinstance(node.op, ast.Div) and is_path:
                folded = _fold_path(left, right)
                prefix = ""
                if folded is _UNKNOWN:
                    prefix = left.prefix or (
                        os.path.join(os.fspath(left.obj), "")
                        if _is_constant_path(left)
                        else ""
                    )
                return _Value(deps, folded, pathlib.Path, prefix=prefix)
            if isinstance(node.op, ast.Add) and _is_text(left) and _is_text(right):
                return _Value(deps, left.obj + right.obj)
            if isinstance(node.op, ast.Add):
                return _Value(deps, prefix=left.obj if _is_text(left) else left.prefix)
            return _Value(deps, kind=pathlib.Path if is_path else None)
        if isinstance(node, ast.JoinedStr):
            parts = [self._eval(value) for value in node.values]
            deps = (
                frozenset().union(*(part.deps for part in parts))
                if parts
                else frozenset()
            )
            if all(_is_text(part) for part in parts):
                return _Value(deps, "".join(part.obj for part in parts))
            leading = []
            for part in parts:
                if not _is_text(part):
                    break
                leading.append(part.obj)
            return _Value(deps, prefix="".join(leading))
        if isinstance(node, ast.FormattedValue):
            inner = self._eval(node.value)
            return _Value(inner.deps, str(inner.obj) if _is_text(inner) else _UNKNOWN)
        if isinstance(node, ast.Compare):
            left = self._eval(node.left)
            deps = left.deps
            previous = left
            for operator, comparator in zip(node.ops, node.comparators, strict=True):
                current = self._eval(comparator)
                deps |= current.deps
                if isinstance(operator, ast.Eq | ast.NotEq | ast.In | ast.NotIn):
                    self._note_literals(previous, current)
                    self._note_literals(current, previous)
                previous = current
            return _Value(deps)
        if isinstance(node, ast.Subscript):
            base, index = self._eval(node.value), self._eval(node.slice)
            deps = base.deps | index.deps
            if isinstance(base.obj, dict) and base.known:
                self._note_literals(index, base)
            if base.known and index.known and isinstance(base.obj, dict | list | tuple):
                try:
                    return _Value(deps, base.obj[index.obj])
                except (KeyError, IndexError, TypeError):
                    return _Value(deps)
            return _Value(deps)
        if isinstance(node, ast.Dict | ast.List | ast.Tuple | ast.Set):
            elements = (
                [*node.keys, *node.values] if isinstance(node, ast.Dict) else node.elts
            )
            values = [self._eval(item) for item in elements if item is not None]
            deps = (
                frozenset().union(*(value.deps for value in values))
                if values
                else frozenset()
            )
            if not isinstance(node, ast.Dict) and all(
                _is_text(value) for value in values
            ):
                return _Value(deps, tuple(value.obj for value in values))
            return _Value(deps)
        if isinstance(node, ast.IfExp):
            parts = [
                self._eval(node.test),
                self._eval(node.body),
                self._eval(node.orelse),
            ]
            return _Value(frozenset().union(*(part.deps for part in parts)))
        if isinstance(node, ast.BoolOp):
            parts = [self._eval(value) for value in node.values]
            return _Value(frozenset().union(*(part.deps for part in parts)))
        if isinstance(node, ast.UnaryOp):
            return _Value(self._eval(node.operand).deps)
        if isinstance(node, ast.Await | ast.Starred):
            return self._eval(node.value)
        if isinstance(node, ast.NamedExpr):
            value = self._eval(node.value)
            self._bind(node.target, value)
            return value
        if isinstance(
            node, ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp
        ):
            deps = frozenset()
            for generator in node.generators:
                iterable = self._eval(generator.iter)
                deps |= iterable.deps
                self._bind(generator.target, _Value(iterable.deps))
                for condition in generator.ifs:
                    deps |= self._eval(condition).deps
            results = (
                [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            )
            for result in results:
                deps |= self._eval(result).deps
            return _Value(deps)
        deps: frozenset[str] = frozenset()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                deps |= self._eval(child).deps
        return _Value(deps)

    def _note_literals(self, subject: _Value, other: _Value) -> None:
        if subject.alias is None or not other.known:
            return
        value = other.obj
        literals: set[str] = set()
        if isinstance(value, str):
            literals.add(value)
        elif isinstance(value, set | frozenset | tuple | list | dict):
            literals.update(item for item in value if isinstance(item, str))
        if literals:
            self.state.literals.setdefault(subject.alias, set()).update(literals)

    # ------------------------------------------------------------------
    # Calls
    # ------------------------------------------------------------------

    def _call(self, node: ast.Call) -> _Value:
        arguments = [self._eval(item) for item in node.args]
        keywords = {
            item.arg: self._eval(item.value)
            for item in node.keywords
            if item.arg is not None
        }
        for item in node.keywords:
            if item.arg is None:
                self._eval(item.value)
        receiver: _Value | None = None
        target: Any = _UNKNOWN
        attribute = ""
        if isinstance(node.func, ast.Attribute):
            receiver = self._eval(node.func.value)
            attribute = node.func.attr
            target = _attribute(receiver, attribute)
            if target is _UNKNOWN and receiver.kind is not None:
                name = f"{_kind_name(receiver.kind)}.{attribute}"
            elif target is not _UNKNOWN:
                name = _qualified(target)
            else:
                name = f"?.{attribute}"
        else:
            callee = self._eval(node.func)
            target = callee.obj
            name = _qualified(target) if callee.known else f"?{ast.unparse(node.func)}"
        deps = frozenset().union(
            *(value.deps for value in arguments),
            *(value.deps for value in keywords.values()),
            receiver.deps if receiver is not None else frozenset(),
        )
        self._dynamic_feature(node, name, target, arguments)
        result = self._sink(node, name, receiver, arguments, keywords, deps)
        if result is not None:
            return result
        if target is not _UNKNOWN:
            folded = _fold(target, arguments)
            if folded is not _UNKNOWN:
                kind = pathlib.Path if isinstance(folded, pathlib.PurePath) else None
                return _Value(deps, folded, kind)
            if name == "os.path.join" and arguments:
                leading = []
                for value in arguments:
                    if not _is_constant_path(value):
                        break
                    leading.append(os.fspath(value.obj))
                if leading:
                    return _Value(deps, prefix=os.path.join(*leading, ""))
            if isinstance(target, type):
                family = ""
                if (
                    issubclass(target, socket.socket)
                    and arguments
                    and arguments[0].known
                ):
                    family = "unix" if arguments[0].obj == socket.AF_UNIX else "inet"
                return _Value(deps, kind=target, family=family)
            function = getattr(target, "__func__", target)
            if inspect.isfunction(function) and _is_user_code(function):
                self._descend(node, target, function, receiver, arguments, keywords)
        elif receiver is not None and isinstance(receiver.kind, type):
            method = inspect.getattr_static(receiver.kind, attribute, None)
            method = getattr(method, "__func__", method)
            if inspect.isfunction(method) and _is_user_code(method):
                self._descend(
                    node, method, method, receiver, arguments, keywords, bind_self=True
                )
        if receiver is not None and _is_path(receiver):
            return _Value(deps, kind=pathlib.Path)
        return _Value(deps)

    def _descend(
        self,
        node: ast.Call,
        target: Any,
        function: Any,
        receiver: _Value | None,
        arguments: list[_Value],
        keywords: Mapping[str, _Value],
        *,
        bind_self: bool = False,
    ) -> None:
        try:
            parameters = list(inspect.signature(function).parameters)
        except (TypeError, ValueError):
            return
        is_bound = inspect.ismethod(target) or bind_self
        self_value = None
        if is_bound and parameters:
            owner = getattr(target, "__self__", _UNKNOWN)
            self_value = (
                _Value(obj=owner)
                if owner is not _UNKNOWN and not isinstance(owner, type)
                else (receiver or _Value())
            )
            parameters = parameters[1:]
        bound: dict[str, _Value] = {}
        for name, value in zip(parameters, arguments, strict=False):
            bound[name] = value
        for name, value in keywords.items():
            if name in parameters:
                bound[name] = value
        _FunctionAnalysis(
            self.state,
            function,
            bound,
            tuple(self.guards),
            self.tolerated,
            self.depth + 1,
            receiver=self_value,
        ).run()

    def _dynamic_feature(
        self, node: ast.Call, name: str, target: Any, arguments: list[_Value]
    ) -> None:
        short = name.rsplit(".", 1)[-1].lstrip("?")
        dynamic = short in _DYNAMIC_NAMES or name in {
            "importlib.import_module",
            "runpy.run_path",
            "runpy.run_module",
        }
        if short == "getattr" and len(arguments) > 1 and not arguments[1].known:
            dynamic = True
        if name.startswith(("ctypes.", "cffi.")):
            dynamic = True
        if dynamic:
            self.state.dynamic.append(f"{short} at {self._location(node)}")

    def _site(
        self,
        node: ast.Call,
        class_name: str,
        operation: str,
        symbol: str,
        identity: _Value,
        *,
        heuristic: bool = False,
    ) -> None:
        literal = None
        if identity.known and isinstance(identity.obj, str | os.PathLike):
            literal = os.fspath(identity.obj)
        self.state.sites.append(
            StaticSite(
                class_name,
                operation,
                symbol,
                self._location(node),
                tuple(sorted(identity.deps)),
                tuple(self.guards),
                self.tolerated,
                literal,
                heuristic,
                identity.prefix or None,
            )
        )

    def _sink(
        self,
        node: ast.Call,
        name: str,
        receiver: _Value | None,
        arguments: list[_Value],
        keywords: Mapping[str, _Value],
        deps: frozenset[str],
    ) -> _Value | None:
        """Record resource operations performed by one call, if it is a sink."""
        first = arguments[0] if arguments else _Value()
        second = arguments[1] if len(arguments) > 1 else _Value()
        method = name.rsplit(".", 1)[-1]
        unknown_receiver = name.startswith("?.")

        if name in {"builtins.open", "os.open", "codecs.open", "io.open"}:
            mode = keywords.get("mode", second)
            for operation in _mode_operations(mode, name == "os.open"):
                self._site(node, "fs", operation, name, first)
            return _Value(deps)
        if name.startswith("pathlib.Path.") or (
            unknown_receiver and method in _PATH_METHODS
        ):
            identity = receiver or _Value()
            operations = _PATH_METHODS.get(method)
            if method == "open":
                operations = _mode_operations(keywords.get("mode", first), False)
            if operations:
                for operation in operations:
                    self._site(
                        node,
                        "fs",
                        operation,
                        f"pathlib.Path.{method}",
                        identity,
                        heuristic=unknown_receiver,
                    )
                return _Value(deps)
            return None
        if name in _OS_SINKS:
            for operation, index in _OS_SINKS[name]:
                identity = arguments[index] if len(arguments) > index else _Value()
                self._site(node, "fs", operation, name, identity)
            return _Value(deps)
        if name in {"socket.socket.connect", "socket.socket.connect_ex"} or (
            unknown_receiver and method in {"connect", "connect_ex"}
        ):
            class_name = "net"
            family = receiver.family if receiver is not None else ""
            if family == "unix" or (
                not family and first.known and isinstance(first.obj, str | os.PathLike)
            ):
                class_name = "ipc"
            self._site(
                node,
                class_name,
                "connect",
                "socket.connect",
                first,
                heuristic=unknown_receiver,
            )
            if class_name == "ipc" and first.known:
                carrier = self.state.probes.claim(
                    "ipc", os.path.realpath(os.fspath(first.obj))
                )
                self.carrier = carrier.spec.name if carrier is not None else ""
            return _Value(deps)
        if name == "socket.create_connection":
            self._site(node, "net", "connect", name, first)
            return _Value(deps, kind=socket.socket, family="inet")
        if (
            method in {"send", "sendall"}
            and self.carrier
            and (name.startswith("socket.socket.") or unknown_receiver)
        ):
            self.state.payloads.append(
                _Payload(
                    self.carrier,
                    first.deps,
                    self._location(node),
                    tuple(self.guards),
                    self.tolerated,
                )
            )
            return _Value(deps)
        if name in _PROCESS_SINKS:
            self._site(node, "proc", "exec", name, first)
            return _Value(deps)
        if name in {"sqlite3.connect", "_sqlite3.connect"}:
            self._site(node, "fs", "write", name, first)
            return _Value(deps, kind=sqlite3.Connection)
        if method in {"execute", "executemany", "executescript"} and (
            name.startswith("sqlite3.Connection.") or unknown_receiver
        ):
            statement = node.args[0] if node.args else None
            for _ in range(3):
                if isinstance(statement, ast.Name) and statement.id in self.sources:
                    statement = self.sources[statement.id]
            found = False
            for operation, table in _sql_tables(statement):
                found = True
                self.state.sites.append(
                    StaticSite(
                        "db",
                        operation,
                        f"sqlite3.{method}",
                        self._location(node),
                        tuple(sorted(first.deps)),
                        tuple(self.guards),
                        self.tolerated,
                        f"main.{table.lower()}" if "." not in table else table.lower(),
                        unknown_receiver,
                    )
                )
            if found and first.deps:
                self.state.constructed.append(
                    f"SQL text at {self._location(node)} is built from "
                    f"{', '.join(sorted(first.deps))}"
                )
            return _Value(deps) if found else None
        if name in _NETWORK_SINKS or name.startswith(("requests.", "httpx.")):
            self._site(node, "net", "connect", name, first, heuristic=True)
            return _Value(deps)
        if (
            name == "os.path.join"
            and len(arguments) > 1
            and any(value.deps for value in arguments[1:])
        ):
            later = sorted(frozenset().union(*(value.deps for value in arguments[1:])))
            self.state.constructed.append(
                f"path at {self._location(node)} is joined from {', '.join(later)}; "
                "an absolute component replaces everything before it"
            )
        return None


_PATH_METHODS: Mapping[str, tuple[str, ...]] = {
    "read_text": ("read",),
    "read_bytes": ("read",),
    "write_text": ("write",),
    "write_bytes": ("write",),
    "touch": ("write",),
    "mkdir": ("write",),
    "unlink": ("delete",),
    "rmdir": ("delete",),
    "iterdir": ("list",),
    "glob": ("list",),
    "rglob": ("list",),
    "open": ("read",),
}
_OS_SINKS: Mapping[str, tuple[tuple[str, int], ...]] = {
    "os.remove": (("delete", 0),),
    "os.unlink": (("delete", 0),),
    "os.rmdir": (("delete", 0),),
    "os.listdir": (("list", 0),),
    "os.scandir": (("list", 0),),
    "os.walk": (("list", 0),),
    "os.mkdir": (("write", 0),),
    "os.makedirs": (("write", 0),),
    "os.rename": (("delete", 0), ("write", 1)),
    "os.replace": (("delete", 0), ("write", 1)),
    "shutil.copy": (("read", 0), ("write", 1)),
    "shutil.copy2": (("read", 0), ("write", 1)),
    "shutil.copyfile": (("read", 0), ("write", 1)),
    "shutil.move": (("delete", 0), ("write", 1)),
    "shutil.rmtree": (("delete", 0),),
    "shutil.copytree": (("list", 0), ("write", 1)),
}
_PROCESS_SINKS = frozenset(
    {
        "os.system",
        "os.popen",
        "os.execv",
        "os.execve",
        "os.posix_spawn",
        "subprocess.Popen",
        "subprocess.run",
        "subprocess.call",
        "subprocess.check_call",
        "subprocess.check_output",
        "subprocess.getoutput",
        "subprocess.getstatusoutput",
    }
)
_NETWORK_SINKS = frozenset({"urllib.request.urlopen", "http.client.HTTPConnection"})


def _mode_operations(mode: _Value, low_level: bool) -> tuple[str, ...]:
    if low_level:
        return ("read", "write")
    if not mode.known or not isinstance(mode.obj, str):
        return ("read",) if not mode.known and not mode.deps else ("read", "write")
    text = mode.obj
    writes = any(letter in text for letter in "wax+")
    reads = "r" in text or "+" in text or not writes
    return tuple(name for name, used in (("read", reads), ("write", writes)) if used)


def _attribute(base: _Value, name: str) -> Any:
    """Resolve `base.name` without triggering properties or descriptors."""
    if not base.known:
        return _UNKNOWN
    owner = base.obj
    static = inspect.getattr_static(owner, name, _UNKNOWN)
    if static is _UNKNOWN:
        return _UNKNOWN
    if isinstance(static, property):
        return _UNKNOWN
    if (
        inspect.isfunction(static)
        or inspect.isbuiltin(static)
        or inspect.ismethoddescriptor(static)
        or isinstance(static, staticmethod | classmethod)
    ):
        try:
            return getattr(owner, name)
        except Exception:
            return _UNKNOWN
    if hasattr(type(static), "__set__") and not isinstance(static, type):
        return _UNKNOWN
    return static


def _is_text(value: _Value) -> bool:
    return value.known and isinstance(value.obj, str)


def _is_constant_path(value: _Value) -> bool:
    return value.known and isinstance(value.obj, str | pathlib.PurePath)


def _is_path(value: _Value) -> bool:
    if value.known and isinstance(value.obj, pathlib.PurePath):
        return True
    return isinstance(value.kind, type) and issubclass(value.kind, pathlib.PurePath)


def _fold_path(left: _Value, right: _Value) -> Any:
    if (
        left.known
        and right.known
        and isinstance(left.obj, str | pathlib.PurePath)
        and isinstance(right.obj, str | pathlib.PurePath)
    ):
        try:
            return pathlib.PurePath(left.obj) / right.obj
        except TypeError:
            return _UNKNOWN
    return _UNKNOWN


def _fold(target: Any, arguments: list[_Value]) -> Any:
    """Evaluate a pure helper when every argument is a known constant."""
    try:
        foldable = target in _FOLDABLE
    except TypeError:
        return _UNKNOWN
    if not foldable or not arguments or not all(value.known for value in arguments):
        return _UNKNOWN
    values = [value.obj for value in arguments]
    if not all(isinstance(value, str | bytes | pathlib.PurePath) for value in values):
        return _UNKNOWN
    try:
        if target in {pathlib.Path, pathlib.PurePath}:
            return pathlib.PurePath(*values)
        return target(*values)
    except Exception:
        return _UNKNOWN


def _pattern_literals(pattern: ast.pattern) -> list[str]:
    if isinstance(pattern, ast.MatchValue) and isinstance(pattern.value, ast.Constant):
        return [pattern.value.value] if isinstance(pattern.value.value, str) else []
    if isinstance(pattern, ast.MatchOr):
        return [item for part in pattern.patterns for item in _pattern_literals(part)]
    return []


def _sql_skeleton(node: ast.expr | None) -> str:
    """Return the literal text of a statement, with holes for computed parts."""
    if node is None:
        return ""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            value.value if isinstance(value, ast.Constant) else " ? "
            for value in node.values
        )
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Mod):
        return _sql_skeleton(node.left) + (
            _sql_skeleton(node.right) if isinstance(node.op, ast.Add) else ""
        )
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return _sql_skeleton(node.func.value)
    return " ? "


def _sql_tables(node: ast.expr | None) -> list[tuple[str, str]]:
    text = _sql_skeleton(node)
    found: list[tuple[str, str]] = []
    for operation, pattern in _SQL_PATTERNS:
        for match in pattern.finditer(text):
            table = match.group(1)
            if (operation, table) not in found and not table.startswith("?"):
                found.append((operation, table))
    return found


__all__ = ("StaticReport", "analyze")
