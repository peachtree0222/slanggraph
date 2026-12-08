"""Resource-class probes.

A probe is the observation half of an object class. The class declaration says
which operations exist; the probe says how to recognize them at runtime and how
to canonicalize the resource they touch. The same probes serve three purposes:
tracing example runs, denying one operation during an ablation experiment, and
enforcing an authorized grant.

Two kinds of evidence are available inside a CPython process:

- PEP 578 audit events, raised by the interpreter before files, sockets,
  processes, and databases are opened; and
- narrow hooks installed by `monitor.py` for operations that have no audit
  event, namely bytes written to a stream socket and SQLite statements.

Some resources are only *carriers*. A Unix socket that leads to a pump, or a
database file that holds tables, grants nothing by being reachable; authority
is expressed by the device operation or the table operation it carries. A
probe that understands such a carrier claims it, and the monitor then treats
the carrier as a transport instead of a manifest line.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from langgraph.prebuilt.security import NormalizedObject

from .model import Need

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_TABLE = re.compile(
    r"(?:(?P<schema>[A-Za-z_][A-Za-z0-9_$]*)\.)?(?P<table>[A-Za-z_][A-Za-z0-9_$]*)\Z"
)
_ENDPOINT = re.compile(r"(?P<host>[A-Za-z0-9_.:\-\[\]]+):(?P<port>[0-9]{1,5})\Z")
_SHUTIL_FILE = shutil.__file__
UNRESOLVED = "<unresolved>"
"""Selector used when an identity cannot be determined; it never matches a grant."""


@dataclass(frozen=True, slots=True)
class ClassSpec:
    """Vocabulary of one object class, mirroring an SLP `class` block."""

    name: str
    operations: tuple[str, ...]
    object_kind: str
    normalizer: str

    def declaration(
        self, normalizer: str | None = None, attributes: Sequence[str] = ()
    ) -> str:
        """Render the SLP class declaration.

        `normalizer` replaces the class's default one. `attributes` names
        the string attributes policy may read on a resource of this class.
        """
        return (
            f"class {self.name} {{\n"
            f"  operations {' '.join(self.operations)}\n"
            f"  object {self.object_kind}\n"
            f"  normalizer {normalizer or self.normalizer}\n"
            f"  {' '.join(('attrs', *attributes))}\n"
            "  enforced_by trusted_tool\n"
            "}\n"
        )


class EventSink(Protocol):
    """What a probe may ask of the active monitor session."""

    caller_file: str
    enforcing: bool
    sqlite_wrapped: bool

    def require(
        self,
        class_name: str,
        operation: str,
        selector: str,
        detail: str = "",
        *,
        channel: object | None = None,
    ) -> None:
        """Record one attempted operation and raise if it is not permitted."""
        ...

    def note(self, message: str) -> None:
        """Record something the monitor could not fully observe."""
        ...


class Probe(Protocol):
    """Recognizes the operations of one object class."""

    spec: ClassSpec
    events: frozenset[str]

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None: ...


# --------------------------------------------------------------------------
# Trusted normalizers
# --------------------------------------------------------------------------


def _text(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or _CONTROL.search(value):
        raise ValueError(f"{label} must be non-empty text without controls")
    return value


def fs_canonical(value: str) -> NormalizedObject:
    """Resolve symlinks and `..` without requiring the final path to exist.

    The built-in `fs.realpath` refuses paths that do not exist yet, which makes
    it unusable for a tool that creates files. This variant canonicalizes the
    same way but accepts a missing final component.
    """
    return NormalizedObject(os.path.realpath(_text(value, "filesystem path")))


def fs_abspath(value: str) -> NormalizedObject:
    """Lexical normalization only: collapses `..` but does not follow symlinks.

    This is a deliberately weak candidate. It exists so that adversarial
    normalizer selection has something to reject: a symlink inside an allowed
    directory makes the policy's view differ from the file actually opened.
    """
    return NormalizedObject(os.path.abspath(_text(value, "filesystem path")))


def db_table(value: str) -> NormalizedObject:
    """Canonicalize `[schema.]table` to lowercase `schema.table` (`main` default)."""
    match = _TABLE.fullmatch(value.strip())
    if match is None:
        raise ValueError("table reference must be an unquoted [schema.]table")
    schema = (match.group("schema") or "main").lower()
    return NormalizedObject(f"{schema}.{match.group('table').lower()}")


def net_endpoint(value: str) -> NormalizedObject:
    """Canonicalize `host:port` to a lowercase host without a trailing dot."""
    match = _ENDPOINT.fullmatch(value.strip())
    if match is None or not 0 < int(match.group("port")) < 65536:
        raise ValueError("network endpoint must be host:port")
    host = match.group("host").lower().rstrip(".")
    return NormalizedObject(f"{host}:{int(match.group('port'))}")


EXTRA_NORMALIZERS: Mapping[str, Callable[[str], NormalizedObject]] = {
    "fs.canonical": fs_canonical,
    "fs.abspath": fs_abspath,
    "db.table": db_table,
    "net.endpoint": net_endpoint,
}
"""Normalizers registered in addition to the framework's built-ins."""

NORMALIZER_CANDIDATES: Mapping[str, tuple[str, ...]] = {
    "fs": ("fs.realpath", "fs.canonical", "fs.abspath"),
}
"""Candidates per class, strictest first. Other classes use their declared one."""


# --------------------------------------------------------------------------
# Path helpers
# --------------------------------------------------------------------------


def _path_text(value: object) -> str | None:
    if isinstance(value, int) or value is None:
        return None
    try:
        return os.fsdecode(value)  # type: ignore[arg-type]
    except TypeError:
        return None


def _fd_path(descriptor: object) -> str | None:
    if not isinstance(descriptor, int) or descriptor < 0:
        return None
    try:
        return os.readlink(f"/proc/self/fd/{descriptor}")
    except OSError:
        return None


def _followed(path: object) -> str:
    """Canonical target of an operation that follows symlinks."""
    text = _path_text(path)
    if text is None:
        resolved = _fd_path(path)
        return os.path.realpath(resolved) if resolved else UNRESOLVED
    return os.path.realpath(text)


def _entry(path: object, dir_fd: object = None) -> str:
    """Canonical name of a directory entry itself, not what it points to."""
    text = _path_text(path)
    if text is None:
        return UNRESOLVED
    if isinstance(dir_fd, int) and dir_fd >= 0 and not os.path.isabs(text):
        base = _fd_path(dir_fd)
        if base is None:
            return UNRESOLVED
        text = os.path.join(base, text)
    parent, name = os.path.split(os.path.abspath(text))
    canonical_parent = os.path.realpath(parent)
    return os.path.join(canonical_parent, name) if name else canonical_parent


def _open_operations(mode: object, flags: object) -> tuple[str, ...]:
    if isinstance(mode, str) and mode:
        writes = any(letter in mode for letter in "wax+")
        reads = "r" in mode or "+" in mode
    else:
        value = flags if isinstance(flags, int) else 0
        access = value & os.O_ACCMODE
        writes = access in (os.O_WRONLY, os.O_RDWR) or bool(
            value & (os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        )
        reads = access in (os.O_RDONLY, os.O_RDWR)
    return tuple(name for name, used in (("read", reads), ("write", writes)) if used)


# --------------------------------------------------------------------------
# Generic probes
# --------------------------------------------------------------------------


class FsProbe:
    """Files and directories, identified by canonical absolute path."""

    spec = ClassSpec("fs", ("read", "write", "delete", "list"), "path", "fs.realpath")
    events = frozenset(
        {
            "open",
            "os.listdir",
            "os.scandir",
            "os.remove",
            "os.rmdir",
            "os.rename",
            "os.mkdir",
            "os.truncate",
            "os.chmod",
            "os.chown",
            "os.symlink",
            "os.link",
            "shutil.copyfile",
            "shutil.copymode",
            "shutil.copystat",
            "shutil.copytree",
            "shutil.move",
            "shutil.rmtree",
            "shutil.chown",
            "sqlite3.connect",
        }
    )

    def confine(self, operation: str, selector: str) -> list[Need]:
        """What the kernel must permit for one granted file operation.

        Reading or changing an existing file needs a right on that file
        alone. Creating or removing an entry needs a right on its directory,
        and the kernel has none narrower, so there the kernel layer is wider
        than the grant and the monitor stays the exact one.
        """
        parent = os.path.dirname(selector) or os.sep
        if operation == "read":
            return [Need("file", selector, frozenset({"read"}))]
        if operation == "list":
            return [Need("tree", selector, frozenset({"list"}))]
        if operation == "delete":
            return [Need("tree", parent, frozenset({"remove"}))]
        if operation == "write":
            if os.path.isfile(selector) and not os.path.islink(selector):
                return [Need("file", selector, frozenset({"write"}))]
            return [Need("tree", parent, frozenset({"create"}))]
        return []

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None:
        name = self.spec.name
        if event.startswith("shutil."):
            for operation, selector in self._composite(event, args):
                sink.require(name, operation, selector, event)
            return
        if sink.caller_file == _SHUTIL_FILE:
            # A `shutil` helper is walking a tree through directory file
            # descriptors. Its own audit event already named the real paths.
            return
        for operation, selector in self._primitive(event, args):
            sink.require(name, operation, selector, event)

    @staticmethod
    def _primitive(event: str, args: tuple[Any, ...]) -> list[tuple[str, str]]:
        padded = (*args, None, None, None, None)
        if event == "open":
            path, mode, flags = padded[:3]
            if isinstance(path, int):
                return []
            return [(op, _followed(path)) for op in _open_operations(mode, flags)]
        if event in {"os.listdir", "os.scandir"}:
            target = padded[0]
            return [("list", _followed("." if target is None else target))]
        if event in {"os.remove", "os.rmdir"}:
            return [("delete", _entry(padded[0], padded[1]))]
        if event == "os.rename":
            return [
                ("delete", _entry(padded[0], padded[2])),
                ("write", _entry(padded[1], padded[3])),
            ]
        if event == "os.mkdir":
            return [("write", _entry(padded[0], padded[2]))]
        if event in {"os.truncate", "os.chmod", "os.chown"}:
            return [("write", _followed(padded[0]))]
        if event == "os.symlink":
            return [("write", _entry(padded[1], padded[2]))]
        if event == "os.link":
            return [
                ("read", _followed(padded[0])),
                ("write", _entry(padded[1], padded[3])),
            ]
        if event == "sqlite3.connect":
            # SQLite opens the file itself, read-write, without a Python-level
            # `open`. A table-level probe may claim the file as a carrier.
            text = _path_text(padded[0])
            if not text or text == ":memory:" or text.startswith("file:"):
                return []
            return [("write", os.path.realpath(text))]
        return []

    @staticmethod
    def _composite(event: str, args: tuple[Any, ...]) -> list[tuple[str, str]]:
        padded = (*args, None, None)
        if event == "shutil.copyfile":
            return [("read", _followed(padded[0])), ("write", _followed(padded[1]))]
        if event in {"shutil.copymode", "shutil.copystat"}:
            return [("write", _followed(padded[1]))]
        if event == "shutil.copytree":
            return [("list", _followed(padded[0])), ("write", _entry(padded[1]))]
        if event == "shutil.move":
            return [("delete", _entry(padded[0])), ("write", _entry(padded[1]))]
        if event == "shutil.rmtree":
            return [("delete", _entry(padded[0], padded[1]))]
        if event == "shutil.chown":
            return [("write", _followed(padded[0]))]
        return []


class IpcProbe:
    """Unix-domain sockets, identified by canonical socket path."""

    spec = ClassSpec("ipc", ("connect",), "socket", "fs.canonical")
    events = frozenset({"socket.connect"})

    def confine(self, operation: str, selector: str) -> list[Need]:
        return [Need("unix", selector)]

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None:
        connection, address = args[0], args[1]
        if getattr(connection, "family", None) != socket.AF_UNIX:
            return
        text = _path_text(address)
        if not text or text.startswith("\0"):
            selector = UNRESOLVED
        else:
            selector = os.path.realpath(text)
        sink.require(self.spec.name, "connect", selector, event, channel=connection)


class NetProbe:
    """TCP and UDP peers, identified by `host:port`."""

    spec = ClassSpec("net", ("connect",), "endpoint", "net.endpoint")
    events = frozenset({"socket.connect", "socket.sendto"})

    def confine(self, operation: str, selector: str) -> list[Need]:
        """A TCP port; the kernel rule does not distinguish hosts."""
        match = _ENDPOINT.fullmatch(selector)
        return [Need("tcp", match.group("port"))] if match else []

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None:
        connection, address = args[0], args[1]
        if getattr(connection, "family", None) not in {socket.AF_INET, socket.AF_INET6}:
            return
        try:
            selector = f"{str(address[0]).lower().rstrip('.')}:{int(address[1])}"
        except (IndexError, TypeError, ValueError):
            selector = UNRESOLVED
        sink.require(self.spec.name, "connect", selector, event, channel=connection)


class ProcProbe:
    """Child processes, identified by the canonical path of the executable.

    A granted `proc exec` line only names the program. What the child then
    does is outside an in-process monitor, so inference reports every such
    line as requiring a stronger enforcement locus.
    """

    spec = ClassSpec("proc", ("exec",), "program", "fs.canonical")
    events = frozenset({"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"})

    def confine(self, operation: str, selector: str) -> list[Need]:
        return [Need("file", selector, frozenset({"exec"}))]

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None:
        program = "/bin/sh" if event == "os.system" else _path_text(args[0])
        if not program:
            selector = UNRESOLVED
        else:
            selector = os.path.realpath(shutil.which(program) or program)
        sink.require(self.spec.name, "exec", selector, event)


def _sqlite_code(name: str) -> int:
    return getattr(sqlite3, name, -1)


_SQLITE_ROW_ACTIONS: Mapping[int, str] = {
    sqlite3.SQLITE_READ: "select",
    sqlite3.SQLITE_INSERT: "insert",
    sqlite3.SQLITE_UPDATE: "update",
    sqlite3.SQLITE_DELETE: "delete",
}
# Schema changes, with the position of the argument naming the affected table.
_SQLITE_SCHEMA_ACTIONS: Mapping[int, int] = {
    _sqlite_code("SQLITE_CREATE_TABLE"): 0,
    _sqlite_code("SQLITE_DROP_TABLE"): 0,
    _sqlite_code("SQLITE_CREATE_VIEW"): 0,
    _sqlite_code("SQLITE_DROP_VIEW"): 0,
    _sqlite_code("SQLITE_CREATE_VTABLE"): 0,
    _sqlite_code("SQLITE_DROP_VTABLE"): 0,
    _sqlite_code("SQLITE_CREATE_INDEX"): 1,
    _sqlite_code("SQLITE_DROP_INDEX"): 1,
    _sqlite_code("SQLITE_CREATE_TRIGGER"): 1,
    _sqlite_code("SQLITE_DROP_TRIGGER"): 1,
}
_SQLITE_ALTER = _sqlite_code("SQLITE_ALTER_TABLE")
_SQLITE_ATTACH = frozenset(
    {_sqlite_code("SQLITE_ATTACH"), _sqlite_code("SQLITE_DETACH")}
)
_SQLITE_PRAGMA = _sqlite_code("SQLITE_PRAGMA")

DeferredCheck = Callable[[str, str, str, str], bool]
"""Decide one operation against whichever session is current at call time."""


class SqliteProbe:
    """Tables of one SQLite database, identified by `schema.table`.

    The database file is a carrier: being able to open it says nothing about
    which tables a call may touch. `FsProbe` reports the file, this probe
    claims it, and table operations are observed and denied through SQLite's
    own authorizer callback, which runs while a statement is compiled and
    therefore before it has any effect.
    """

    spec = ClassSpec(
        "db", ("select", "insert", "update", "delete", "ddl"), "table", "db.table"
    )
    events = frozenset({"sqlite3.connect"})

    def __init__(self, database: str | os.PathLike[str]) -> None:
        self.database = os.path.realpath(os.fspath(database))

    def claims(self, class_name: str, selector: str, event: str = "") -> bool:
        """Whether the database file is used here as a carrier of tables.

        Only SQLite opening the file counts. A tool that opens the same file
        itself is reading it as bytes, which a grant on a table does not
        cover, so that is judged as an ordinary file operation.
        """
        return (
            class_name == "fs"
            and selector == self.database
            and event in ("", "sqlite3.connect")
        )

    def confine(self, operation: str, selector: str) -> list[Need]:
        """The database file, and for a change also its directory.

        SQLite keeps its rollback journal next to the database, so a write
        needs to create and remove a file there.
        """
        if operation == "select":
            return [Need("file", self.database, frozenset({"read"}))]
        return [
            Need("file", self.database, frozenset({"read", "write"})),
            Need(
                "tree",
                os.path.dirname(self.database) or os.sep,
                frozenset({"create", "remove", "read", "write"}),
            ),
        ]

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None:
        text = _path_text(args[0]) if args else None
        if not text or text == ":memory:" or text.startswith("file:"):
            if text and text.startswith("file:"):
                sink.note("sqlite URI filenames are not interpreted by the monitor")
            return
        path = os.path.realpath(text)
        if path != self.database:
            return
        if not sink.sqlite_wrapped:
            sink.note(
                "a sqlite connection bypassed the monitored connect(); "
                "its table operations cannot be observed"
            )
            if sink.enforcing:
                sink.require(self.spec.name, "unmonitored", path, event)

    def authorizer(self, check: DeferredCheck) -> Callable[..., int]:
        """Build the SQLite authorizer that reports and gates table operations."""
        class_name = self.spec.name

        def authorize(
            action: int,
            first: object,
            second: object,
            database: object,
            _source: object,
        ) -> int:
            schema = (
                database.lower() if isinstance(database, str) and database else "main"
            )
            name: object
            if action in _SQLITE_ROW_ACTIONS:
                operation, name = _SQLITE_ROW_ACTIONS[action], first
            elif action in _SQLITE_SCHEMA_ACTIONS:
                operation = "ddl"
                name = (first, second)[_SQLITE_SCHEMA_ACTIONS[action]]
            elif action == _SQLITE_ALTER:
                operation, name = "ddl", second
                schema = first.lower() if isinstance(first, str) and first else schema
            elif action in _SQLITE_ATTACH:
                # Attaching opens another database file; it is never implied
                # by a grant on this one.
                operation, schema = "ddl", "attach"
                name = os.path.basename(first) if isinstance(first, str) else ""
                name = name or "database"
            elif action == _SQLITE_PRAGMA and second is not None:
                operation, schema, name = "ddl", "pragma", first
            else:
                return sqlite3.SQLITE_OK
            if (
                schema == "temp"
                or not isinstance(name, str)
                or not name
                or name.lower().startswith("sqlite_")
            ):
                # Temporary and internal tables are private to the connection.
                return sqlite3.SQLITE_OK
            selector = f"{schema}.{name.lower()}"
            if check(class_name, operation, selector, "sqlite authorizer"):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        return authorize


@dataclass(frozen=True)
class JsonLineDeviceProbe:
    """Device operations carried as newline-delimited JSON over a Unix socket.

    The socket is a transport. One JSON object names one device operation, so
    two operations that travel over the same socket remain distinct
    capabilities.
    """

    spec: ClassSpec
    socket_path: str
    operation_field: str = "operation"
    identity_field: str = "device_id"
    events: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "socket_path", os.path.realpath(self.socket_path))

    def handle(self, event: str, args: tuple[Any, ...], sink: EventSink) -> None:
        """Device operations arrive through `decode`, not through audit events."""

    def claims(self, class_name: str, selector: str, event: str = "") -> bool:
        return class_name == "ipc" and selector == self.socket_path

    def confine(self, operation: str, selector: str) -> list[Need]:
        return [Need("unix", self.socket_path)]

    def decode(self, line: bytes) -> tuple[str, str]:
        """Return `(operation, device identity)` for one complete message."""
        message = json.loads(line)
        if not isinstance(message, dict):
            raise ValueError("device message is not a JSON object")
        operation = message.get(self.operation_field)
        identity = message.get(self.identity_field)
        if not isinstance(operation, str) or not operation:
            raise ValueError("device message has no operation")
        if not isinstance(identity, str) or not identity:
            raise ValueError("device message has no device identity")
        return operation, identity


class ProbeSet:
    """The classes a monitor can observe, indexed for the audit-hook fast path."""

    def __init__(self, probes: Iterable[Probe]) -> None:
        self.probes = tuple(probes)
        self.specs: dict[str, ClassSpec] = {}
        by_event: dict[str, list[Probe]] = {}
        carriers: list[Any] = []
        for probe in self.probes:
            spec = probe.spec
            if spec.name in self.specs and self.specs[spec.name] != spec:
                raise ValueError(f"conflicting probes for class {spec.name}")
            self.specs[spec.name] = spec
            for event in probe.events:
                by_event.setdefault(event, []).append(probe)
            if callable(getattr(probe, "claims", None)):
                carriers.append(probe)
        self.by_event = {name: tuple(items) for name, items in by_event.items()}
        self.carriers = tuple(carriers)

    def claim(self, class_name: str, selector: str, event: str = "") -> Any | None:
        """Return the probe that treats this resource as a carrier, if any.

        `event` is the audit event that reported the operation. A carrier may
        depend on it: a database file carries tables only when SQLite opens it.
        """
        for probe in self.carriers:
            if probe.claims(class_name, selector, event):
                return probe
        return None

    def supports(self, class_name: str, operation: str) -> bool:
        spec = self.specs.get(class_name)
        return spec is not None and operation in spec.operations


def default_probes() -> tuple[Probe, ...]:
    """Probes for the generic classes every tool is checked against."""
    return (FsProbe(), IpcProbe(), NetProbe(), ProcProbe())
