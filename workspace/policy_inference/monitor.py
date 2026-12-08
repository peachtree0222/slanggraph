"""In-process reference monitor built on PEP 578 audit hooks.

One mechanism serves both halves of the project:

- **Inference.** In `OBSERVE` mode the monitor records every resource
  operation a tool attempts. Given a `denied` set it also refuses exactly those
  operations, which is how an ablation experiment asks "what happens to this
  call if this one capability is missing?".
- **Enforcement.** In `ENFORCE` mode the monitor permits only the operations in
  an authorized grant and refuses everything else before it takes effect.

Refusal is delivered as `PermissionError`, the same exception the operating
system would raise, so a tool reacts to a missing capability exactly as it
would under kernel enforcement.

Trust boundary. Audit hooks are not a sandbox against hostile code: native
extensions, `ctypes`, and raw file-descriptor writes reach the kernel without
raising an audit event. This monitor targets the threat model of the workspace
examples, a reviewed tool that may be buggy and is driven by adversarial
arguments. A tool that is itself untrusted needs the kernel-backed or broker
enforcement loci.
"""

from __future__ import annotations

import errno
import functools
import importlib.machinery
import linecache
import os
import socket
import sqlite3
import sys
import sysconfig
import threading
import tokenize
import weakref
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .model import ObservedEvent, ResourceOp, Role
from .probes import ProbeSet

_RUNTIME_FILES = frozenset({linecache.__file__, tokenize.__file__})
_SPAWN_EVENTS = frozenset(
    {
        "_thread.start_new_thread",
        "_thread.start_joinable_thread",
        "os.fork",
        "os.forkpty",
    }
)
_UNINSPECTABLE_SENDS = frozenset({"socket.sendmsg"})
_NATIVE_EVENTS = frozenset({"ctypes.dlopen", "ctypes.call_function"})
NATIVE_NOTE = (
    "native code was called through ctypes; what it does is not observed, "
    "so enforce this tool under the sandbox"
)
_CODE_SUFFIXES = (*importlib.machinery.all_suffixes(), ".pyi", ".pth", ".zip", ".egg")
_PYCACHE = f"{os.sep}__pycache__"
_MAX_PENDING_MESSAGE = 1 << 20


class Mode(str, Enum):
    """How the monitor treats an operation that nobody asked it to refuse."""

    OBSERVE = "observe"
    ENFORCE = "enforce"


class GrantViolation(PermissionError):
    """A resource operation was refused before it could take effect."""

    def __init__(self, op: ResourceOp) -> None:
        super().__init__(errno.EACCES, f"operation is outside the active grant: {op}")
        self.op = op


@dataclass(slots=True)
class _Channel:
    carrier: Any
    address: str
    pending: bytearray


_code_roots_cache: tuple[tuple[str, ...], tuple[str, ...]] = ((), ())


def _code_roots() -> tuple[str, ...]:
    """Directories and archives the interpreter loads code from."""
    global _code_roots_cache
    key = tuple(sys.path)
    if _code_roots_cache[0] == key and _code_roots_cache[1]:
        return _code_roots_cache[1]
    candidates = [entry or os.getcwd() for entry in key]
    candidates += [sys.prefix, sys.base_prefix, sys.exec_prefix]
    candidates += list(sysconfig.get_paths().values())
    roots = tuple(dict.fromkeys(os.path.realpath(item) for item in candidates if item))
    _code_roots_cache = (key, roots)
    return roots


def _is_code_access(operation: str, selector: str) -> bool:
    """Whether a file operation is the import system loading or caching code.

    Being called from the import machinery is not enough: a tool can ask that
    machinery to read any path. Only code files in code locations qualify, so
    `linecache.getline("/etc/passwd", 1)` is judged like any other read.
    """
    inside = False
    for root in _code_roots():
        if selector == root:
            return operation in {"read", "list"}
        if selector.startswith(root + os.sep):
            inside = True
            break
    if not inside:
        return False
    if operation == "list":
        return True
    if operation == "read":
        return selector.endswith(_CODE_SUFFIXES)
    return selector.endswith(_PYCACHE) or f"{_PYCACHE}{os.sep}" in selector


class _Sink:
    """Per-event view of a session handed to probes.

    Everything that describes one event lives here, not on the session, so
    two threads sharing a session cannot disturb each other's decisions.
    """

    __slots__ = ("caller_file", "runtime_caller", "session", "sqlite_wrapped")

    def __init__(self, session: MonitorSession, caller_file: str) -> None:
        self.session = session
        self.caller_file = caller_file
        self.runtime_caller = caller_file.startswith(
            ("<frozen importlib", "<frozen zipimport")
        ) or (caller_file in _RUNTIME_FILES)
        self.sqlite_wrapped = _SQLITE_WRAPPED.get()

    @property
    def enforcing(self) -> bool:
        return self.session.enforcing

    def require(
        self,
        class_name: str,
        operation: str,
        selector: str,
        detail: str = "",
        *,
        channel: object | None = None,
    ) -> None:
        if (
            self.runtime_caller
            and class_name == "fs"
            and _is_code_access(operation, selector)
        ):
            self.session.record_baseline(
                ResourceOp(class_name, operation, selector), detail
            )
            return
        self.session.require(class_name, operation, selector, detail, channel=channel)

    def note(self, message: str) -> None:
        self.session.note(message)


class MonitorSession:
    """Decisions and observations for one execution of one tool."""

    def __init__(
        self,
        probes: ProbeSet,
        *,
        mode: Mode = Mode.OBSERVE,
        allowed: Iterable[ResourceOp] = (),
        denied: Iterable[ResourceOp] = (),
        allow_spawn: bool = False,
        kernel_confined: bool = False,
    ) -> None:
        self.probes = probes
        self.mode = mode
        self.allowed = frozenset(allowed)
        self.denied = frozenset(denied)
        self.allow_spawn = allow_spawn
        self.kernel_confined = kernel_confined
        """Whether the process is confined by the kernel as well. Native code
        is then bounded by that layer and need not be refused here."""
        self.events: list[ObservedEvent] = []
        self.notes: list[str] = []
        self._granted_classes = frozenset(op.class_name for op in self.allowed)
        self._seen: set[tuple[ResourceOp, Role, bool]] = set()
        self._channels: weakref.WeakKeyDictionary[Any, _Channel] = (
            weakref.WeakKeyDictionary()
        )

    @property
    def enforcing(self) -> bool:
        return self.mode is Mode.ENFORCE

    @property
    def violations(self) -> tuple[ResourceOp, ...]:
        return tuple(event.op for event in self.events if not event.permitted)

    # ------------------------------------------------------------------
    # Decisions
    # ------------------------------------------------------------------

    def require(
        self,
        class_name: str,
        operation: str,
        selector: str,
        detail: str = "",
        *,
        channel: object | None = None,
    ) -> None:
        """Record one attempted operation and refuse it if it is not permitted."""
        op = ResourceOp(class_name, operation, selector)
        carrier = self.probes.claim(class_name, selector, detail)
        if carrier is None:
            permitted = self._permits(op)
            self._record(op, Role.TOOL, permitted, detail)
        else:
            carried = carrier.spec.name
            permitted = self._permits_transport(op, carried)
            self._record(op, Role.TRANSPORT, permitted, detail, carried)
            if (
                permitted
                and channel is not None
                and callable(getattr(carrier, "decode", None))
            ):
                self._channels[channel] = _Channel(carrier, selector, bytearray())
        if not permitted:
            raise GrantViolation(op)

    def check(
        self, class_name: str, operation: str, selector: str, detail: str = ""
    ) -> bool:
        """Record one attempted operation and report whether it is permitted."""
        op = ResourceOp(class_name, operation, selector)
        permitted = self._permits(op)
        self._record(op, Role.TOOL, permitted, detail)
        return permitted

    def record_baseline(self, op: ResourceOp, detail: str = "") -> None:
        """Record interpreter housekeeping, which is visible but never refused."""
        self._record(op, Role.BASELINE, True, detail)

    def note(self, message: str) -> None:
        if message not in self.notes:
            self.notes.append(message)

    def _permits(self, op: ResourceOp) -> bool:
        if self.enforcing:
            return op in self.allowed
        return op not in self.denied

    def _permits_transport(self, op: ResourceOp, carried: str) -> bool:
        if self.enforcing:
            # A carrier is usable only while the grant holds at least one
            # operation of the class it carries; each message is then checked.
            return carried in self._granted_classes
        return op not in self.denied

    def _record(
        self,
        op: ResourceOp,
        role: Role,
        permitted: bool,
        detail: str,
        carried: str = "",
    ) -> None:
        key = (op, role, permitted)
        if key in self._seen:
            return
        self._seen.add(key)
        self.events.append(ObservedEvent(op, role, permitted, detail, carried))

    # ------------------------------------------------------------------
    # Event entry points
    # ------------------------------------------------------------------

    def handle_audit(self, event: str, args: tuple[Any, ...]) -> None:
        """Translate one audit event; called from the process-wide hook."""
        if getattr(_REENTRANT, "busy", False):
            return
        spawn = event in _SPAWN_EVENTS
        blind_send = event in _UNINSPECTABLE_SENDS
        native = event in _NATIVE_EVENTS
        probes = self.probes.by_event.get(event, ())
        if not probes and not spawn and not blind_send and not native:
            return
        _REENTRANT.busy = True
        try:
            if spawn:
                self.handle_spawn(event)
            elif native:
                self.handle_native(event)
            elif blind_send:
                channel = self._channels.get(args[0]) if args else None
                if channel is not None:
                    self._opaque(channel, f"{event} payload cannot be inspected")
            else:
                sink = _Sink(self, sys._getframe(2).f_code.co_filename)
                for probe in probes:
                    probe.handle(event, args, sink)
        except GrantViolation:
            raise
        except Exception as exc:
            # A translation failure must never become an allow.
            self.note(f"monitor could not interpret {event}: {type(exc).__name__}")
            if self.enforcing:
                op = ResourceOp("monitor", "uninterpreted", event)
                self._record(op, Role.TOOL, False, repr(exc))
                raise GrantViolation(op) from exc
        finally:
            _REENTRANT.busy = False

    def on_send(self, connection: object, data: object) -> None:
        """Inspect bytes about to be written to a claimed stream transport."""
        channel = self._channels.get(connection)
        if channel is None:
            return
        try:
            channel.pending.extend(bytes(data))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            channel.pending.clear()
            self._opaque(channel, "payload is not bytes-like")
            return
        class_name = channel.carrier.spec.name
        while True:
            end = channel.pending.find(b"\n")
            if end < 0:
                break
            line = bytes(channel.pending[:end])
            del channel.pending[: end + 1]
            if not line.strip():
                continue
            try:
                operation, identity = channel.carrier.decode(line)
            except ValueError as exc:
                self._opaque(channel, str(exc))
                continue
            op = ResourceOp(class_name, operation, identity)
            permitted = self._permits(op)
            self._record(op, Role.TOOL, permitted, "device message")
            if not permitted:
                channel.pending.clear()
                raise GrantViolation(op)
        if len(channel.pending) > _MAX_PENDING_MESSAGE:
            channel.pending.clear()
            self._opaque(channel, "message exceeds the inspection limit")

    def attach_sqlite(self, connection: Any, database: object) -> None:
        """Install the table-level authorizer on a freshly opened connection."""
        try:
            text = os.fspath(database)  # type: ignore[arg-type]
        except TypeError:
            return
        if isinstance(text, bytes):
            text = os.fsdecode(text)
        if not text or text == ":memory:" or text.startswith("file:"):
            return
        path = os.path.realpath(text)
        carrier = self.probes.claim("fs", path, "sqlite3.connect")
        build = getattr(carrier, "authorizer", None)
        if not callable(build):
            return
        try:
            connection.set_authorizer(build(check_current))
        except Exception as exc:
            self.note(f"could not attach the table authorizer: {type(exc).__name__}")
            if self.enforcing:
                op = ResourceOp(carrier.spec.name, "unmonitored", path)
                self._record(op, Role.TOOL, False, repr(exc))
                raise GrantViolation(op) from exc

    def _opaque(self, channel: _Channel, reason: str) -> None:
        self.note(f"uninterpretable message on {channel.address}: {reason}")
        if self.enforcing:
            op = ResourceOp(channel.carrier.spec.name, "opaque", channel.address)
            self._record(op, Role.TOOL, False, reason)
            raise GrantViolation(op)

    def handle_spawn(self, event: str) -> None:
        """React to the tool starting a thread or a child process.

        Operations there run outside this session's context, so they cannot
        be attributed to the call. Enforcement refuses the start; observation
        records that part of the tool's work went unseen.
        """
        self.note("a thread or child process was started; work there is not observed")
        if self.enforcing and not self.allow_spawn:
            op = ResourceOp("runtime", "spawn", event)
            self._record(op, Role.TOOL, False, "unobservable execution context")
            raise GrantViolation(op)

    def handle_native(self, event: str) -> None:
        """React to the tool calling native code through `ctypes`.

        Such code issues system calls that raise no audit event, so a grant
        cannot be checked against it from inside the interpreter. Observation
        records that; enforcement refuses the call unless the kernel confines
        the process, in which case that layer bounds what the code can do.
        """
        self.note(NATIVE_NOTE)
        if self.enforcing and not self.kernel_confined:
            op = ResourceOp("runtime", "native", event)
            self._record(op, Role.TOOL, False, "native code is not observed")
            raise GrantViolation(op)


_SESSION: ContextVar[MonitorSession | None] = ContextVar(
    "policy_inference_session", default=None
)
_SQLITE_WRAPPED: ContextVar[bool] = ContextVar(
    "policy_inference_sqlite_wrapped", default=False
)
_REENTRANT = threading.local()
_INSTALL_LOCK = threading.Lock()
_installed = False


def current_session() -> MonitorSession | None:
    """Return the session governing the current execution context, if any."""
    return _SESSION.get()


def check_current(
    class_name: str, operation: str, selector: str, detail: str = ""
) -> bool:
    """Decide one operation against the current session; allow when idle."""
    session = _SESSION.get()
    if session is None:
        return True
    return session.check(class_name, operation, selector, detail)


def _audit_hook(
    event: str,
    args: tuple[Any, ...],
    _get: Any = _SESSION.get,
) -> None:
    session = _get()
    if session is not None:
        session.handle_audit(event, args)


def _patch_stream_sends() -> None:
    """Let a session see bytes written to stream sockets.

    `send` and `sendall` raise no audit event. `socket.socket` is a pure-Python
    subclass, so overriding the two methods there is enough; the wrappers are
    pass-through unless a session is active in the calling context.
    """
    for name in ("send", "sendall"):
        original = getattr(socket.socket, name)

        def wrapper(
            self: socket.socket,
            data: Any,
            *rest: Any,
            _original: Any = original,
            _get: Any = _SESSION.get,
        ) -> Any:
            session = _get()
            if session is not None:
                session.on_send(self, data)
            return _original(self, data, *rest)

        functools.update_wrapper(wrapper, original)
        setattr(socket.socket, name, wrapper)


def _patch_thread_start() -> None:
    """See thread creation on every supported Python version.

    The `_thread.start_new_thread` audit event exists only from Python 3.12.
    Wrapping `Thread.start` gives the same signal on 3.10 and 3.11, where a
    thread would otherwise start unnoticed and work outside the session.
    """
    original = threading.Thread.start

    def start(
        self: threading.Thread,
        *args: Any,
        _original: Any = original,
        _get: Any = _SESSION.get,
        **kwargs: Any,
    ) -> Any:
        session = _get()
        if session is not None:
            session.handle_spawn("threading.Thread.start")
        return _original(self, *args, **kwargs)

    functools.update_wrapper(start, original)
    threading.Thread.start = start  # type: ignore[method-assign]


def _patch_sqlite_connect() -> None:
    """Install a table-level authorizer on connections opened under a session.

    SQLite raises an audit event when a connection is created but none per
    statement, and the connection object is not yet usable inside that event.
    Wrapping `connect` is the earliest point at which the authorizer can be set.
    """
    original = sqlite3.connect

    def connect(*args: Any, **kwargs: Any) -> Any:
        session = _SESSION.get()
        if session is None:
            return original(*args, **kwargs)
        token = _SQLITE_WRAPPED.set(True)
        try:
            connection = original(*args, **kwargs)
        finally:
            _SQLITE_WRAPPED.reset(token)
        try:
            session.attach_sqlite(
                connection, args[0] if args else kwargs.get("database")
            )
        except BaseException:
            connection.close()
            raise
        return connection

    functools.update_wrapper(connect, original)
    sqlite3.connect = connect  # type: ignore[assignment]
    sqlite3.dbapi2.connect = connect  # type: ignore[assignment]


def install() -> None:
    """Install the process-wide hooks once. They are inert without a session."""
    global _installed
    with _INSTALL_LOCK:
        if _installed:
            return
        sys.addaudithook(_audit_hook)
        _patch_stream_sends()
        _patch_thread_start()
        _patch_sqlite_connect()
        _installed = True


@contextmanager
def activate(session: MonitorSession) -> Iterator[MonitorSession]:
    """Make a session govern the enclosed block in the current context."""
    install()
    token = _SESSION.set(session)
    try:
        yield session
    finally:
        _SESSION.reset(token)


@contextmanager
def monitoring(
    probes: ProbeSet,
    *,
    mode: Mode = Mode.OBSERVE,
    allowed: Iterable[ResourceOp] = (),
    denied: Iterable[ResourceOp] = (),
    allow_spawn: bool = False,
    kernel_confined: bool = False,
) -> Iterator[MonitorSession]:
    """Create a session and run the enclosed block under it."""
    session = MonitorSession(
        probes,
        mode=mode,
        allowed=allowed,
        denied=denied,
        allow_spawn=allow_spawn,
        kernel_confined=kernel_confined,
    )
    with activate(session):
        yield session
