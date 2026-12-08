"""Run one tool call in a child process that the kernel confines to its grant.

The audit-hook monitor sees a tool's operations at the level policy speaks,
but it shares the tool's address space. It does not see native code, a
descriptor that was opened before the call, a thread that already exists, or
what a child process goes on to do. This module adds a second layer below it
that does not depend on the interpreter:

1. **A fresh process per call.** The dispatcher forks, so the tool starts
   with the single thread that runs it. Every inherited descriptor except the
   standard streams is closed, so a connection or file that was opened before
   the call confers nothing.
2. **Landlock.** The child restricts itself, irrevocably, to a file and
   network policy derived from the grant: the files and TCP ports the grant
   names, plus the read-only files the interpreter needs. The restriction is
   inherited by threads and by child processes, and it applies to native code
   as it does to Python.
3. **A socket filter.** A seccomp filter refuses the creation of any socket
   the grant gives no reason for, which closes the address families Landlock
   does not mediate on this kernel.

The audit-hook monitor still runs inside the child. It is what gives exact,
per-operation decisions and the same refusals a tool saw during inference;
the kernel layer is the backstop for everything the monitor cannot see. Where
the kernel interface is coarser than a grant (creating a file needs a right on
its directory), the kernel layer is the more permissive of the two, never the
monitor.

The reply travels back as JSON. It is never unpickled: the parent must not
execute anything a confined child sends.

Linux only. `support()` says whether this kernel can do it; a dispatcher that
was asked for a sandbox and cannot build one refuses to run the tool.
"""

from __future__ import annotations

import ctypes
import errno
import functools
import json
import os
import platform
import select
import signal
import stat
import struct
import sys
import sysconfig
import time
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from .model import Need, ResourceOp
from .probes import ProbeSet

# --------------------------------------------------------------------------
# Kernel interface
# --------------------------------------------------------------------------

_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_RULE_NET_PORT = 2

FS_EXECUTE = 1 << 0
FS_WRITE_FILE = 1 << 1
FS_READ_FILE = 1 << 2
FS_READ_DIR = 1 << 3
FS_REMOVE_DIR = 1 << 4
FS_REMOVE_FILE = 1 << 5
FS_MAKE_CHAR = 1 << 6
FS_MAKE_DIR = 1 << 7
FS_MAKE_REG = 1 << 8
FS_MAKE_SOCK = 1 << 9
FS_MAKE_FIFO = 1 << 10
FS_MAKE_BLOCK = 1 << 11
FS_MAKE_SYM = 1 << 12
FS_REFER = 1 << 13  # ABI 2
FS_TRUNCATE = 1 << 14  # ABI 3
NET_BIND_TCP = 1 << 0  # ABI 4
NET_CONNECT_TCP = 1 << 1  # ABI 4
SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0  # ABI 6
SCOPE_SIGNAL = 1 << 1  # ABI 6

_FS_V1 = (1 << 13) - 1
_FILE_RIGHTS = FS_EXECUTE | FS_WRITE_FILE | FS_READ_FILE | FS_TRUNCATE
"""Rights that may be attached to a rule on a regular file."""

_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_SECCOMP_RET_ALLOW = 0x7FFF0000
_SECCOMP_RET_ERRNO = 0x00050000
_SECCOMP_RET_KILL_PROCESS = 0x80000000
_BPF_LD_W_ABS = 0x20
_BPF_JEQ_K = 0x15
_BPF_JGE_K = 0x35
_BPF_AND_K = 0x54
_BPF_RET_K = 0x06
_SOCK_TYPE_MASK = 0xF

# machine -> (audit architecture, socket, io_uring_setup)
_SYSCALLS = {
    "x86_64": (0xC000003E, 41, 425),
    "aarch64": (0xC00000B7, 198, 425),
}

_O_PATH = getattr(os, "O_PATH", 0)


@functools.lru_cache(maxsize=1)
def _libc() -> Any:
    return ctypes.CDLL(None, use_errno=True)


def _syscall(number: int, *arguments: Any) -> int:
    libc = _libc()
    libc.syscall.restype = ctypes.c_long
    result = libc.syscall(ctypes.c_long(number), *arguments)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    return int(result)


def landlock_abi() -> int:
    """The Landlock ABI version of the running kernel, or 0 without Landlock."""
    if not sys.platform.startswith("linux") or not _O_PATH:
        return 0
    try:
        return _syscall(
            _SYS_LANDLOCK_CREATE_RULESET,
            ctypes.c_void_p(0),
            ctypes.c_size_t(0),
            ctypes.c_uint32(_LANDLOCK_CREATE_RULESET_VERSION),
        )
    except OSError:
        return 0


@dataclass(frozen=True, slots=True)
class Support:
    """What the running kernel offers for confinement."""

    landlock: int
    """Landlock ABI version, 0 when unavailable."""

    socket_filter: bool
    """Whether the seccomp socket filter is available for this architecture."""

    @property
    def available(self) -> bool:
        # TCP rules arrive with ABI 4. Without them a confined tool could
        # still connect anywhere, so anything older is treated as no sandbox.
        return self.landlock >= 4 and self.socket_filter

    def describe(self) -> str:
        if self.available:
            return f"landlock-abi{self.landlock}+seccomp"
        if not self.landlock:
            return "unavailable: this kernel has no Landlock"
        if self.landlock < 4:
            return f"unavailable: Landlock ABI {self.landlock} cannot restrict TCP"
        return f"unavailable: no socket filter for {platform.machine()}"


@functools.lru_cache(maxsize=1)
def support() -> Support:
    return Support(landlock_abi(), platform.machine() in _SYSCALLS)


# --------------------------------------------------------------------------
# What a grant needs from the kernel
# --------------------------------------------------------------------------


class Unconfinable(ValueError):
    """A grant holds an operation whose kernel needs nobody can state."""


@dataclass(slots=True)
class Confinement:
    """The kernel policy for one call."""

    files: dict[str, int] = field(default_factory=dict)
    trees: dict[str, int] = field(default_factory=dict)
    tcp_ports: set[int] = field(default_factory=set)
    unix_sockets: set[str] = field(default_factory=set)
    spawn: bool = False
    """Whether the grant lets the tool start a program."""

    def describe(self) -> dict[str, Any]:
        return {
            "files": sorted(self.files),
            "trees": sorted(self.trees),
            "tcp_ports": sorted(self.tcp_ports),
            "unix_sockets": sorted(self.unix_sockets),
            "spawn": self.spawn,
        }


_FILE_BITS = {
    "read": FS_READ_FILE,
    "write": FS_WRITE_FILE | FS_TRUNCATE,
    "exec": FS_EXECUTE | FS_READ_FILE,
}
_TREE_BITS = {
    "list": FS_READ_DIR,
    "read": FS_READ_FILE,
    "write": FS_WRITE_FILE | FS_TRUNCATE,
    "create": FS_MAKE_REG | FS_MAKE_DIR | FS_WRITE_FILE | FS_TRUNCATE,
    "remove": FS_REMOVE_FILE | FS_REMOVE_DIR,
}
_LIBRARY_DIRECTORIES = ("/usr/lib", "/usr/lib64", "/lib", "/lib64", "/usr/libexec")
_SYSTEM_READ = (
    "/usr",
    "/lib",
    "/lib64",
    "/bin",
    "/sbin",
    "/etc/ld.so.cache",
    "/etc/ld.so.conf",
    "/etc/ld.so.conf.d",
    "/etc/localtime",
    "/etc/hosts",
    "/etc/nsswitch.conf",
    "/etc/resolv.conf",
    "/etc/ssl",
    "/etc/ca-certificates",
    "/dev/urandom",
    "/dev/random",
    "/dev/zero",
)
_SYSTEM_WRITE = ("/dev/null",)


def confinement_for(allowed: Iterable[ResourceOp], probes: ProbeSet) -> Confinement:
    """Translate a grant into what the kernel has to permit.

    Every probe states the needs of its own class through `confine`. A class
    whose probe cannot do that makes the grant unconfinable, which stops the
    call: the sandbox never runs a grant it only partly understands.
    """
    by_class = {probe.spec.name: probe for probe in probes.probes}
    result = Confinement()
    for op in sorted(set(allowed)):
        probe = by_class.get(op.class_name)
        confine = getattr(probe, "confine", None)
        if not callable(confine):
            raise Unconfinable(
                f"class {op.class_name!r} does not say what {op.operation!r} "
                "needs from the kernel"
            )
        for need in confine(op.operation, op.selector):
            _add(result, need)
    return result


def _add(result: Confinement, need: Need) -> None:
    if need.kind == "file":
        bits = 0
        for right in need.rights:
            bits |= _FILE_BITS[right]
        result.files[need.target] = result.files.get(need.target, 0) | bits
        result.spawn = result.spawn or "exec" in need.rights
    elif need.kind == "tree":
        bits = 0
        for right in need.rights:
            bits |= _TREE_BITS[right]
        result.trees[need.target] = result.trees.get(need.target, 0) | bits
    elif need.kind == "tcp":
        result.tcp_ports.add(int(need.target))
    elif need.kind == "unix":
        result.unix_sockets.add(need.target)
    else:
        raise Unconfinable(f"unknown kernel need {need.kind!r}")


def runtime_roots(extra: Iterable[str] = ()) -> tuple[str, ...]:
    """Directories the interpreter reads code and data from.

    These are the installation, the standard library, the installed packages,
    and the directory of every package that is already loaded, so that a
    module imported lazily inside the tool is still found. The working
    directory is deliberately not among them.
    """
    return _runtime_roots(len(sys.modules), tuple(extra))


@functools.lru_cache(maxsize=8)
def _runtime_roots(_loaded: int, extra: tuple[str, ...]) -> tuple[str, ...]:
    # Recomputed only when a module has been loaded since the last call.
    candidates = [sys.prefix, sys.base_prefix, sys.exec_prefix]
    candidates += list(sysconfig.get_paths().values())
    seen_packages: set[str] = set()
    for name, module in list(sys.modules.items()):
        location = getattr(module, "__file__", None)
        if not isinstance(location, str) or not os.path.isabs(location):
            continue
        top = name.split(".", 1)[0]
        if top in seen_packages:
            continue
        seen_packages.add(top)
        root = sys.modules.get(top)
        root_file = getattr(root, "__file__", None) or location
        candidates.append(os.path.dirname(os.path.realpath(root_file)))
    candidates += list(extra)
    roots: list[str] = []
    for item in dict.fromkeys(os.path.realpath(path) for path in candidates if path):
        if item in {"/", os.path.expanduser("~")} or not os.path.exists(item):
            continue
        if any(item == root or item.startswith(root + os.sep) for root in roots):
            continue
        roots = [r for r in roots if not r.startswith(item + os.sep)] + [item]
    return tuple(roots)


# --------------------------------------------------------------------------
# Applying it to the current process
# --------------------------------------------------------------------------


def _add_path_rule(ruleset: int, path: str, rights: int, handled: int) -> bool:
    """Allow `rights` beneath `path`; false if the path does not exist."""
    try:
        descriptor = os.open(path, _O_PATH | os.O_CLOEXEC)
    except OSError:
        return False
    try:
        allowed = rights & handled
        if not stat.S_ISDIR(os.fstat(descriptor).st_mode):
            allowed &= _FILE_RIGHTS
        if not allowed:
            return True
        attribute = struct.pack("=Qi", allowed, descriptor)
        _syscall(
            _SYS_LANDLOCK_ADD_RULE,
            ctypes.c_int(ruleset),
            ctypes.c_int(_LANDLOCK_RULE_PATH_BENEATH),
            ctypes.c_char_p(attribute),
            ctypes.c_uint32(0),
        )
        return True
    finally:
        os.close(descriptor)


def _socket_filter(confinement: Confinement) -> bytes:
    """A seccomp program that refuses sockets the grant gives no reason for."""
    architecture, socket_number, io_uring_setup = _SYSCALLS[platform.machine()]
    allow = (_BPF_RET_K, 0, 0, _SECCOMP_RET_ALLOW)
    deny = (_BPF_RET_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EACCES)
    unix = allow if confinement.unix_sockets else deny
    stream = allow if confinement.tcp_ports else deny
    program = [
        (_BPF_LD_W_ABS, 0, 0, 4),  # architecture
        (_BPF_JEQ_K, 1, 0, architecture),
        (_BPF_RET_K, 0, 0, _SECCOMP_RET_KILL_PROCESS),
        (_BPF_LD_W_ABS, 0, 0, 0),  # system call number
        (_BPF_JGE_K, 0, 1, 0x40000000),  # the x32 numbering is not interpreted
        deny,
        (_BPF_JEQ_K, 0, 1, io_uring_setup),
        (_BPF_RET_K, 0, 0, _SECCOMP_RET_ERRNO | errno.EPERM),
        (_BPF_JEQ_K, 1, 0, socket_number),
        allow,
        (_BPF_LD_W_ABS, 0, 0, 16),  # socket(): address family
        (_BPF_JEQ_K, 0, 1, 1),  # AF_UNIX
        unix,
        (_BPF_JEQ_K, 1, 0, 2),  # AF_INET
        (_BPF_JEQ_K, 0, 4, 10),  # AF_INET6
        (_BPF_LD_W_ABS, 0, 0, 24),  # socket(): type
        (_BPF_AND_K, 0, 0, _SOCK_TYPE_MASK),
        (_BPF_JEQ_K, 0, 1, 1),  # SOCK_STREAM
        stream,
        deny,
    ]
    return b"".join(struct.pack("=HBBI", *instruction) for instruction in program)


def _install_socket_filter(confinement: Confinement) -> None:
    program = _socket_filter(confinement)
    buffer = ctypes.create_string_buffer(program, len(program))
    # struct sock_fprog { unsigned short len; struct sock_filter *filter; }
    fprog = struct.pack("@HP", len(program) // 8, ctypes.addressof(buffer))
    holder = ctypes.create_string_buffer(fprog, len(fprog))
    libc = _libc()
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, holder, 0, 0) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))


def confine_self(confinement: Confinement, roots: Iterable[str]) -> str:
    """Confine the calling process for good; returns a description of the layer.

    Call this in a process that will do nothing but run one tool. There is no
    way back, and the restriction is inherited by everything the process
    starts.
    """
    available = support()
    if not available.available:
        raise OSError(errno.ENOSYS, available.describe())
    abi = available.landlock
    handled_fs = _FS_V1 | FS_REFER | FS_TRUNCATE
    handled_net = NET_BIND_TCP | NET_CONNECT_TCP
    scoped = SCOPE_ABSTRACT_UNIX_SOCKET | SCOPE_SIGNAL if abi >= 6 else 0
    attribute = struct.pack("=QQQ", handled_fs, handled_net, scoped)
    size = 24 if abi >= 6 else 16
    ruleset = _syscall(
        _SYS_LANDLOCK_CREATE_RULESET,
        ctypes.c_char_p(attribute[:size]),
        ctypes.c_size_t(size),
        ctypes.c_uint32(0),
    )
    try:
        read_only = FS_READ_FILE | FS_READ_DIR
        for path in (*_SYSTEM_READ, *roots):
            _add_path_rule(ruleset, path, read_only, handled_fs)
        for path in _SYSTEM_WRITE:
            _add_path_rule(ruleset, path, FS_READ_FILE | FS_WRITE_FILE, handled_fs)
        if confinement.spawn:
            for path in _LIBRARY_DIRECTORIES:
                _add_path_rule(ruleset, path, read_only | FS_EXECUTE, handled_fs)
        for path, rights in confinement.files.items():
            _add_path_rule(ruleset, path, rights, handled_fs)
        for path, rights in confinement.trees.items():
            _add_path_rule(ruleset, path, rights, handled_fs)
        for port in sorted(confinement.tcp_ports):
            rule = struct.pack("=QQ", NET_CONNECT_TCP, port)
            _syscall(
                _SYS_LANDLOCK_ADD_RULE,
                ctypes.c_int(ruleset),
                ctypes.c_int(_LANDLOCK_RULE_NET_PORT),
                ctypes.c_char_p(rule),
                ctypes.c_uint32(0),
            )
        libc = _libc()
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        _syscall(_SYS_LANDLOCK_RESTRICT_SELF, ctypes.c_int(ruleset), ctypes.c_uint32(0))
    finally:
        os.close(ruleset)
    _install_socket_filter(confinement)
    return available.describe()


# --------------------------------------------------------------------------
# Running a body in a confined child
# --------------------------------------------------------------------------


class SandboxError(RuntimeError):
    """The confined child did not produce a usable reply."""


@dataclass(frozen=True, slots=True)
class SandboxPolicy:
    """How the dispatcher confines a call."""

    timeout: float = 60.0
    """Seconds after which the child is killed and the call fails."""

    extra_read: tuple[str, ...] = ()
    """Further directories the tool's code is loaded from, read-only."""

    max_reply: int = 16 << 20
    """Largest reply, in bytes, the parent accepts from a child."""


def _close_inherited(keep: set[int]) -> None:
    """Close every descriptor the child inherited, except the ones named.

    A descriptor that was open before the call carries authority nobody
    granted to this call, and Landlock does not restrict descriptors that
    were opened before the restriction.
    """
    try:
        names = os.listdir("/proc/self/fd")
    except OSError:
        os.closerange(3, 4096)
        return
    for name in names:
        try:
            descriptor = int(name)
        except ValueError:
            continue
        if descriptor in keep:
            continue
        try:
            os.close(descriptor)
        except OSError:
            pass


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        view = view[written:]


def run_confined(
    body: Callable[[], Mapping[str, Any]],
    confinement: Confinement,
    policy: SandboxPolicy | None = None,
) -> dict[str, Any]:
    """Run `body` in a confined child and return what it reported.

    `body` runs after the child is confined and must return JSON data. The
    reply has `layer` added, naming the kernel mechanisms in force. A child
    that dies, runs out of time, or sends something that is not a JSON object
    raises `SandboxError`; nothing it sent is trusted beyond being data.
    """
    policy = policy or SandboxPolicy()
    available = support()
    if not available.available:
        raise SandboxError(available.describe())
    roots = runtime_roots(policy.extra_read)
    reader, writer = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    with warnings.catch_warnings():
        # The agent process may hold other threads. The child runs only the
        # tool and leaves through `os._exit`, and a child that hangs on a
        # lock another thread held is ended by the timeout.
        warnings.simplefilter("ignore", DeprecationWarning)
        child = os.fork()
    if child == 0:
        status = 1
        try:
            os.close(reader)
            _close_inherited({0, 1, 2, writer})
            try:
                layer = confine_self(confinement, roots)
                reply = dict(body())
                reply["layer"] = layer
                data = json.dumps(reply).encode()
            except BaseException as exc:
                data = json.dumps(
                    {
                        "status": "sandbox-error",
                        "type": type(exc).__name__,
                        "message": str(exc)[:500],
                    }
                ).encode()
            _write_all(writer, data)
            status = 0
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(status)
    os.close(writer)
    chunks: list[bytes] = []
    received = 0
    deadline = time.monotonic() + policy.timeout
    failure = ""
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                failure = f"no reply within {policy.timeout:g} s"
                break
            ready, _, _ = select.select([reader], [], [], remaining)
            if not ready:
                continue
            chunk = os.read(reader, 1 << 16)
            if not chunk:
                break
            received += len(chunk)
            if received > policy.max_reply:
                failure = "the reply exceeds the size limit"
                break
            chunks.append(chunk)
    finally:
        os.close(reader)
        if failure:
            try:
                os.kill(child, signal.SIGKILL)
            except ProcessLookupError:
                pass
        _, wait_status = os.waitpid(child, 0)
    if failure:
        raise SandboxError(failure)
    if os.WIFSIGNALED(wait_status):
        raise SandboxError(
            f"the confined process was killed by signal {os.WTERMSIG(wait_status)}"
        )
    try:
        reply = json.loads(b"".join(chunks))
    except ValueError as exc:
        raise SandboxError("the confined process sent no usable reply") from exc
    if not isinstance(reply, dict):
        raise SandboxError("the confined process sent no usable reply")
    if reply.get("status") == "sandbox-error":
        raise SandboxError(
            f"confinement failed: {reply.get('type')}: {reply.get('message')}"
        )
    return reply
