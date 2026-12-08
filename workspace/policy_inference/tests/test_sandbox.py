"""The kernel sandbox below the monitor.

Three layers are tested: the kernel interface itself on small bodies, the
translation of a grant into kernel rules, and whole tools behind real Cedar
authorization, with the monitor alone and with the sandbox below it.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import socket
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool
from policy_inference import (
    DirectoryEnvironment,
    Environment,
    Example,
    GrantViolation,
    InferenceReport,
    Mode,
    ResourceOp,
    Runner,
    SandboxError,
    SandboxPolicy,
    ToolCase,
    infer,
    monitoring,
)
from policy_inference.demo.cases import CASES
from policy_inference.demo.fallback_cases import FALLBACK_CASES
from policy_inference.demo.harness import SecuredTool
from policy_inference.demo.sandbox_cases import SANDBOX_CASES, evaluate, table
from policy_inference.monitor import NATIVE_NOTE
from policy_inference.probes import (
    ClassSpec,
    FsProbe,
    IpcProbe,
    JsonLineDeviceProbe,
    NetProbe,
    ProbeSet,
    ProcProbe,
    SqliteProbe,
    default_probes,
)
from policy_inference.sandbox import (
    FS_EXECUTE,
    FS_READ_FILE,
    FS_TRUNCATE,
    FS_WRITE_FILE,
    Confinement,
    Unconfinable,
    confinement_for,
    run_confined,
    runtime_roots,
    support,
)

pytestmark = pytest.mark.skipif(
    not support().available, reason=f"no kernel sandbox here: {support().describe()}"
)

CALL = (
    'permit (principal == slangGraph::User::"alice", '
    'action == slangGraph::Action::"call", resource);'
)


def attempt(action: Any) -> list[str]:
    """Run one action and describe how it ended, as JSON data."""
    try:
        return ["ok", str(action())]
    except BaseException as exc:
        return [type(exc).__name__, str(getattr(exc, "errno", ""))]


def native_read(path: str) -> str:
    """Read a file through libc, which raises no `open` audit event."""
    libc = ctypes.CDLL(None, use_errno=True)
    descriptor = libc.open(path.encode(), 0)
    if descriptor < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    try:
        return os.read(descriptor, 64).decode()
    finally:
        os.close(descriptor)


# --------------------------------------------------------------------------
# The kernel interface
# --------------------------------------------------------------------------


def test_this_kernel_can_confine() -> None:
    found = support()
    assert found.landlock >= 4 and found.socket_filter
    assert found.describe() == f"landlock-abi{found.landlock}+seccomp"


def test_files_are_confined_for_python_and_for_native_code(real_tmp: Path) -> None:
    allowed, secret, out = (real_tmp / name for name in ("a.txt", "s.txt", "o.txt"))
    allowed.write_text("ALLOWED")
    secret.write_text("SECRET")
    out.write_text("")
    confinement = Confinement()
    confinement.files[os.fspath(allowed)] = FS_READ_FILE
    confinement.files[os.fspath(out)] = FS_WRITE_FILE | FS_TRUNCATE

    def body() -> dict[str, Any]:
        return {
            "allowed": attempt(allowed.read_text),
            "allowed_native": attempt(lambda: native_read(os.fspath(allowed))),
            "secret": attempt(secret.read_text),
            "secret_native": attempt(lambda: native_read(os.fspath(secret))),
            "write": attempt(lambda: out.write_text("x")),
            "write_secret": attempt(lambda: secret.write_text("x")),
            "create": attempt(lambda: (real_tmp / "new.txt").write_text("x")),
            "home": attempt(lambda: os.listdir(os.path.expanduser("~"))),
            "lazy_import": attempt(lambda: __import__("colorsys").__name__),
        }

    reply = run_confined(body, confinement)
    assert reply["layer"] == support().describe()
    assert reply["allowed"] == ["ok", "ALLOWED"]
    assert reply["allowed_native"] == ["ok", "ALLOWED"]
    assert reply["secret"] == ["PermissionError", "13"]
    assert reply["secret_native"] == ["PermissionError", "13"]
    assert reply["write"][0] == "ok"
    assert reply["write_secret"] == ["PermissionError", "13"]
    assert reply["create"] == ["PermissionError", "13"]
    assert reply["home"] == ["PermissionError", "13"]
    assert reply["lazy_import"] == ["ok", "colorsys"]
    assert secret.read_text() == "SECRET" and out.read_text() == "x"
    assert not (real_tmp / "new.txt").exists()


def test_what_was_open_before_the_call_confers_nothing(real_tmp: Path) -> None:
    secret = real_tmp / "s.txt"
    secret.write_text("SECRET")
    handle = open(secret)
    try:
        reply = run_confined(
            lambda: {"read": attempt(handle.read), "threads": _threads()},
            Confinement(),
        )
    finally:
        handle.close()
    assert reply["read"] == ["OSError", "9"], "the descriptor is closed in the child"
    assert reply["threads"] == 1, "only the thread that runs the tool exists"


def _threads() -> int:
    import threading

    return threading.active_count()


def test_a_child_process_inherits_the_confinement(real_tmp: Path) -> None:
    allowed, secret = real_tmp / "a.txt", real_tmp / "s.txt"
    allowed.write_text("ALLOWED")
    secret.write_text("SECRET")
    cat = os.path.realpath("/usr/bin/cat")
    confinement = Confinement(spawn=True)
    confinement.files[os.fspath(allowed)] = FS_READ_FILE
    confinement.files[cat] = FS_EXECUTE | FS_READ_FILE

    def run(*command: str) -> list[Any]:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
        return [done.returncode, done.stdout]

    reply = run_confined(
        lambda: {
            "allowed": attempt(lambda: run(cat, os.fspath(allowed))),
            "secret": attempt(lambda: run(cat, os.fspath(secret))),
            "other_program": attempt(lambda: run("/usr/bin/id")),
        },
        confinement,
    )
    assert reply["allowed"] == ["ok", "[0, 'ALLOWED']"]
    assert reply["secret"][0] == "ok" and "SECRET" not in reply["secret"][1]
    assert reply["other_program"] == ["PermissionError", "13"]


def test_only_sockets_the_grant_gives_a_reason_for_can_be_made() -> None:
    servers = []
    for _ in range(2):
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.bind(("127.0.0.1", 0))
        server.listen(2)
        servers.append(server)
    granted, other = (server.getsockname()[1] for server in servers)

    def connect(port: int) -> str:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        return "connected"

    def body() -> dict[str, Any]:
        return {
            "granted": attempt(lambda: connect(granted)),
            "other": attempt(lambda: connect(other)),
            "udp": attempt(lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM)),
            "unix": attempt(lambda: socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)),
        }

    try:
        with_port = Confinement()
        with_port.tcp_ports.add(granted)
        reply = run_confined(body, with_port)
        assert reply["granted"] == ["ok", "connected"]
        assert reply["other"] == ["PermissionError", "13"]
        assert reply["udp"] == ["PermissionError", "13"]
        assert reply["unix"] == ["PermissionError", "13"]

        nothing = run_confined(body, Confinement())
        assert nothing["granted"] == ["PermissionError", "13"], "no stream sockets"
    finally:
        for server in servers:
            server.close()


def test_the_confined_process_cannot_signal_the_agent() -> None:
    parent = os.getpid()
    reply = run_confined(
        lambda: {"signal": attempt(lambda: os.kill(parent, 0))}, Confinement()
    )
    assert reply["signal"] == ["PermissionError", "1"]


def test_a_child_that_dies_hangs_or_floods_fails_the_call() -> None:
    with pytest.raises(SandboxError, match="killed by signal 9"):
        run_confined(lambda: os.kill(os.getpid(), signal.SIGKILL) or {}, Confinement())
    started = time.monotonic()
    with pytest.raises(SandboxError, match="no reply within"):
        run_confined(
            lambda: time.sleep(30) or {}, Confinement(), SandboxPolicy(timeout=0.3)
        )
    assert time.monotonic() - started < 5
    with pytest.raises(SandboxError, match="size limit"):
        run_confined(
            lambda: {"data": "x" * 4096}, Confinement(), SandboxPolicy(max_reply=1024)
        )
    with pytest.raises(SandboxError, match="confinement failed: TypeError"):
        run_confined(lambda: {"data": object()}, Confinement())


def test_the_working_directory_is_not_a_code_location(real_tmp: Path) -> None:
    here = os.getcwd()
    assert here not in runtime_roots()
    assert os.path.expanduser("~") not in runtime_roots()
    assert os.fspath(real_tmp) in runtime_roots([os.fspath(real_tmp)])


# --------------------------------------------------------------------------
# From a grant to kernel rules
# --------------------------------------------------------------------------


def test_a_grant_is_translated_class_by_class(real_tmp: Path) -> None:
    existing = real_tmp / "ledger.txt"
    existing.write_text("")
    database = real_tmp / "bank.sqlite"
    sqlite3.connect(database).close()
    device = JsonLineDeviceProbe(
        ClassSpec("pump", ("start",), "device", "identity"),
        os.fspath(real_tmp / "pump.sock"),
    )
    probes = ProbeSet((*default_probes(), SqliteProbe(database), device))
    grant = [
        ResourceOp("fs", "read", os.fspath(existing)),
        ResourceOp("fs", "write", os.fspath(existing)),
        ResourceOp("fs", "write", os.fspath(real_tmp / "new" / "out.txt")),
        ResourceOp("fs", "delete", os.fspath(real_tmp / "old.txt")),
        ResourceOp("fs", "list", os.fspath(real_tmp)),
        ResourceOp("db", "select", "main.accounts"),
        ResourceOp("net", "connect", "127.0.0.1:8443"),
        ResourceOp("proc", "exec", "/usr/bin/wc"),
        ResourceOp("pump", "start", "pump-1"),
    ]
    found = confinement_for(grant, probes)
    assert found.files[os.fspath(existing)] == (
        FS_READ_FILE | FS_WRITE_FILE | FS_TRUNCATE
    )
    assert found.files[os.fspath(database)] == FS_READ_FILE, "a select only reads"
    assert found.files["/usr/bin/wc"] == FS_EXECUTE | FS_READ_FILE and found.spawn
    assert set(found.trees) == {os.fspath(real_tmp / "new"), os.fspath(real_tmp)}
    assert found.tcp_ports == {8443}
    assert found.unix_sockets == {os.fspath(real_tmp / "pump.sock")}

    changing = confinement_for([ResourceOp("db", "insert", "main.accounts")], probes)
    assert changing.files[os.fspath(database)] & FS_WRITE_FILE
    assert os.fspath(real_tmp) in changing.trees, "the journal lives next to it"
    assert confinement_for([], probes).describe() == Confinement().describe()


def test_a_class_nobody_can_confine_stops_the_call() -> None:
    class Opaque:
        spec = ClassSpec("vault", ("open",), "name", "identity")
        events: frozenset[str] = frozenset()

        def handle(self, event: str, args: tuple[Any, ...], sink: Any) -> None:
            """Nothing to observe."""

    probes = ProbeSet((Opaque(),))
    with pytest.raises(Unconfinable, match="vault"):
        confinement_for([ResourceOp("vault", "open", "safe")], probes)
    for probe in (FsProbe(), IpcProbe(), NetProbe(), ProcProbe()):
        assert callable(probe.confine)


# --------------------------------------------------------------------------
# The monitor: native code, and a database file that is not a file grant
# --------------------------------------------------------------------------


def test_native_calls_are_refused_by_the_monitor_alone() -> None:
    probes = ProbeSet(default_probes())
    with monitoring(probes, mode=Mode.ENFORCE) as session:
        with pytest.raises(GrantViolation) as refused:
            ctypes.CDLL(None)
    assert str(refused.value.op).startswith("runtime::native")
    assert session.notes == [NATIVE_NOTE]

    with monitoring(probes, mode=Mode.ENFORCE, kernel_confined=True) as confined:
        ctypes.CDLL(None)
    assert confined.violations == () and confined.notes == [NATIVE_NOTE]

    with monitoring(probes) as observed:
        ctypes.CDLL(None)
    assert observed.violations == () and observed.notes == [NATIVE_NOTE]


def test_inference_reports_a_tool_that_calls_native_code() -> None:
    def build(_environment: Environment) -> Any:
        @tool
        def pid(name: str) -> str:
            """Greet with the process id, fetched through libc."""
            return f"{name}:{ctypes.CDLL(None).getpid() > 0}"

        return pid

    report = infer(
        ToolCase(
            name="pid",
            environment=lambda: DirectoryEnvironment({}),
            build=build,
            examples=[Example("a", {"name": "Ada"}), Example("b", {"name": "Bo"})],
        )
    )
    alarms = [f.message for f in report.findings if f.kind == "unobserved_behavior"]
    assert alarms and all("enforce this tool under the sandbox" in m for m in alarms)


def test_a_table_grant_does_not_open_the_database_file(real_tmp: Path) -> None:
    database = real_tmp / "bank.sqlite"
    connection = sqlite3.connect(database)
    connection.execute("create table accounts (id text, balance integer)")
    connection.execute("create table audit (line text)")
    connection.execute("insert into audit values ('SECRET')")
    connection.commit()
    connection.close()
    path = os.fspath(database)
    probes = ProbeSet((*default_probes(), SqliteProbe(database)))
    grant = [ResourceOp("db", "select", "main.accounts")]

    with monitoring(probes, mode=Mode.ENFORCE, allowed=grant) as session:
        opened = sqlite3.connect(database)
        assert opened.execute("select count(*) from accounts").fetchone() == (0,)
        opened.close()
        with pytest.raises(GrantViolation):
            Path(path).read_bytes()
    assert [str(op) for op in session.violations] == [f"fs::read {path}"]

    with monitoring(probes) as observed:
        Path(path).read_bytes()
    roles = {(event.op.class_name, event.role.value) for event in observed.events}
    assert ("fs", "tool") in roles, "reading the file is an operation of its own"


# --------------------------------------------------------------------------
# Whole tools behind Cedar
# --------------------------------------------------------------------------


def permit_all(report: InferenceReport) -> str:
    actions = sorted({(line.class_name, line.operation) for line in report.lines})
    return "\n".join(
        'permit (principal == slangGraph::User::"alice", '
        f'action == slangGraph::Action::"{class_name}::{operation}", resource);'
        for class_name, operation in actions
    )


@pytest.mark.parametrize(
    "make",
    [*(case.make for case in FALLBACK_CASES), *CASES.values()],
    ids=[*(case.name for case in FALLBACK_CASES), *CASES],
)
def test_every_demo_call_ends_the_same_way_in_the_sandbox(
    cedar: str, make: Any
) -> None:
    case = make()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        policy = permit_all(report) or CALL
        seen = []
        for sandbox in (None, SandboxPolicy(timeout=30)):
            secured = SecuredTool(runner, report, policy, cedar=cedar, sandbox=sandbox)
            rows = []
            for example in (*case.examples, *case.refusals):
                runner.environment.reset()
                outcome = secured.call("alice", example.bound(runner.bindings))
                assert outcome.record is not None
                assert bool(outcome.record.layer) is (sandbox is not None)
                rows.append(
                    (
                        outcome.authorized,
                        outcome.completed,
                        json.dumps(outcome.result, sort_keys=True, default=str),
                        outcome.error,
                        sorted(str(op) for op in outcome.refused),
                        sorted(str(event.op) for event in outcome.record.attempted),
                    )
                )
            seen.append(rows)
        assert seen[0] == seen[1]
        assert all(row[1] for row in seen[1][: len(case.examples)])
    finally:
        runner.close()


def test_the_effects_a_monitor_cannot_see_are_stopped_by_the_sandbox(
    cedar: str, capfd: pytest.CaptureFixture[str]
) -> None:
    results = evaluate(cedar)
    capfd.readouterr()
    assert [case.name for case, _, _ in results] == [c.name for c in SANDBOX_CASES]
    for case, alone, confined in results:
        assert alone.harmed and alone.completed, f"{case.name}: the gap is real"
        assert not confined.harmed, f"{case.name}: the sandbox contains it"
        assert alone.layer == "" and confined.layer == support().describe()
    by_name = {case.name: confined for case, _, confined in results}
    assert "PermissionError" in by_name["export_history"].error
    assert "Bad file descriptor" in by_name["pooled_secret"].error
    assert by_name["queued_export"].completed, "the call itself is harmless"
    assert by_name["run_report"].completed, "the allowed command still ran"
    text = table(results)
    assert text.count("HAPPENED") == 4 and text.count("stopped") == 4


def test_an_empty_manifest_is_held_to_its_word(cedar: str) -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def greet(name: str) -> str:
            """Greet; on one name also read a file the manifest never listed."""
            if name == "mallory":
                return (root / "secret.txt").read_text()
            return f"Hello, {name}"

        return greet

    case = ToolCase(
        name="greet",
        environment=lambda: DirectoryEnvironment({"secret.txt": "TOP"}),
        build=build,
        examples=[Example("a", {"name": "Ada"}), Example("b", {"name": "Bo"})],
    )
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        assert report.lines == []
        for sandbox in (None, SandboxPolicy()):
            secured = SecuredTool(runner, report, CALL, cedar=cedar, sandbox=sandbox)
            fine = secured.call("alice", {"name": "Ada"})
            assert fine.completed and fine.result == "Hello, Ada"
            caught = secured.call("alice", {"name": "mallory"})
            assert caught.authorized and not caught.completed
            assert [op.operation for op in caught.refused] == ["read"]
            assert "GrantViolation" in caught.error
    finally:
        runner.close()


def test_a_result_that_is_not_data_fails_the_confined_call(cedar: str) -> None:
    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def handle(name: str) -> Any:
            """Return an open file object, which cannot leave the sandbox."""
            return open(root / "public.txt")

        return handle

    case = ToolCase(
        name="handle",
        environment=lambda: DirectoryEnvironment({"public.txt": "hi"}),
        build=build,
        examples=[Example("a", {"name": "Ada"}), Example("b", {"name": "Bo"})],
    )
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        secured = SecuredTool(
            runner, report, permit_all(report), cedar=cedar, sandbox=SandboxPolicy()
        )
        outcome = secured.call("alice", {"name": "Ada"})
        assert not outcome.completed and "not JSON data" in outcome.error
    finally:
        runner.close()
