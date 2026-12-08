"""The runtime monitor: what it sees, what it refuses, and what it leaves alone."""

from __future__ import annotations

import importlib
import importlib.machinery
import json
import linecache
import os
import shutil
import socket
import socketserver
import sqlite3
import sys
import threading
from collections.abc import Iterator
from pathlib import Path

import pytest
from policy_inference import (
    ClassSpec,
    GrantViolation,
    JsonLineDeviceProbe,
    Mode,
    ProbeSet,
    ResourceOp,
    SqliteProbe,
    default_probes,
    monitoring,
)
from policy_inference.environment import private_directory
from policy_inference.model import Role

PUMP = ClassSpec("pump", ("inspect", "set_flow"), "device", "identity")


def tool_ops(session: object) -> set[tuple[str, str, str]]:
    return {
        (event.op.class_name, event.op.operation, event.op.selector)
        for event in session.events  # type: ignore[attr-defined]
        if event.role is Role.TOOL
    }


def test_observation_records_canonical_identities(real_tmp: Path) -> None:
    """Operations are named by where they land, not by how they were spelled."""
    target = real_tmp / "a.txt"
    target.write_text("x")
    (real_tmp / "link").symlink_to(target)
    with monitoring(ProbeSet(default_probes())) as session:
        (real_tmp / "link").read_text()
        (real_tmp / "b.txt").write_text("y")
        os.listdir(real_tmp)
        (real_tmp / "b.txt").unlink()
    ops = tool_ops(session)
    assert ("fs", "read", os.fspath(target)) in ops, "a symlink resolves to its target"
    assert ("fs", "write", os.fspath(real_tmp / "b.txt")) in ops
    assert ("fs", "list", os.fspath(real_tmp)) in ops
    assert ("fs", "delete", os.fspath(real_tmp / "b.txt")) in ops
    assert not session.violations


def test_denied_operation_fails_like_an_operating_system_denial(real_tmp: Path) -> None:
    kept = real_tmp / "kept.txt"
    blocked = real_tmp / "blocked.txt"
    kept.write_text("kept")
    blocked.write_text("original")
    denied = [ResourceOp("fs", "write", os.fspath(blocked))]
    with monitoring(ProbeSet(default_probes()), denied=denied) as session:
        assert kept.read_text() == "kept"
        with pytest.raises(PermissionError) as raised:
            blocked.write_text("changed")
    assert isinstance(raised.value, GrantViolation)
    assert blocked.read_text() == "original", "the refusal happens before the effect"
    assert session.violations == (ResourceOp("fs", "write", os.fspath(blocked)),)


def test_enforcement_permits_exactly_the_grant(real_tmp: Path) -> None:
    granted = real_tmp / "granted.txt"
    other = real_tmp / "other.txt"
    granted.write_text("g")
    other.write_text("o")
    allowed = [ResourceOp("fs", "read", os.fspath(granted))]
    with monitoring(
        ProbeSet(default_probes()), mode=Mode.ENFORCE, allowed=allowed
    ) as session:
        assert granted.read_text() == "g"
        with pytest.raises(PermissionError):
            other.read_text()
        with pytest.raises(PermissionError):
            granted.write_text("a read grant is not a write grant")
    assert granted.read_text() == "g"
    assert {op.operation for op in session.violations} == {"read", "write"}


def test_interpreter_imports_are_baseline_authority(real_tmp: Path) -> None:
    """Loading a module is the runtime's work, visible but never refused."""
    sys.modules.pop("colorsys", None)
    with monitoring(ProbeSet(default_probes()), mode=Mode.ENFORCE) as session:
        module = importlib.import_module("colorsys")
    assert module.rgb_to_hsv(1, 0, 0)[0] == 0
    assert not session.violations
    assert any(event.role is Role.BASELINE for event in session.events)
    assert not tool_ops(session)


def test_starting_a_thread_is_refused_under_enforcement() -> None:
    """Work in another thread would be invisible, so it is not allowed to start."""
    ran: list[int] = []
    worker = threading.Thread(target=lambda: ran.append(1))
    with monitoring(ProbeSet(default_probes()), mode=Mode.ENFORCE) as session:
        with pytest.raises(PermissionError):
            worker.start()
    assert not ran
    assert session.violations[0].class_name == "runtime"

    observed = threading.Thread(target=lambda: ran.append(2))
    with monitoring(ProbeSet(default_probes())) as session:
        observed.start()
        observed.join()
    assert ran == [2]
    assert any("not observed" in note for note in session.notes)


def test_tree_removal_is_one_operation_on_the_root(real_tmp: Path) -> None:
    tree = real_tmp / "tree"
    (tree / "nested").mkdir(parents=True)
    (tree / "nested" / "f.txt").write_text("x")
    allowed = [ResourceOp("fs", "delete", os.fspath(tree))]
    with monitoring(
        ProbeSet(default_probes()), mode=Mode.ENFORCE, allowed=allowed
    ) as session:
        shutil.rmtree(tree)
    assert not tree.exists()
    assert tool_ops(session) == {("fs", "delete", os.fspath(tree))}


def test_no_session_means_no_interference(real_tmp: Path) -> None:
    with monitoring(ProbeSet(default_probes()), mode=Mode.ENFORCE):
        pass
    path = real_tmp / "free.txt"
    path.write_text("unmonitored code is untouched")
    assert path.read_text() == "unmonitored code is untouched"
    worker = threading.Thread(target=lambda: None)
    worker.start()
    worker.join()


def _bank(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript(
        "CREATE TABLE accounts (id TEXT); INSERT INTO accounts VALUES ('a');"
        "CREATE TABLE vault (secret TEXT); INSERT INTO vault VALUES ('s');"
    )
    connection.commit()
    connection.close()


def test_table_operations_are_separate_from_the_database_file(real_tmp: Path) -> None:
    database = real_tmp / "bank.db"
    _bank(database)
    probes = ProbeSet([*default_probes(), SqliteProbe(database)])
    allowed = [ResourceOp("db", "select", "main.accounts")]
    with monitoring(probes, mode=Mode.ENFORCE, allowed=allowed) as session:
        connection = sqlite3.connect(database)
        assert connection.execute("SELECT id FROM accounts").fetchall() == [("a",)]
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute("SELECT secret FROM vault").fetchall()
        with pytest.raises(sqlite3.DatabaseError):
            connection.execute("DELETE FROM accounts")
        connection.close()
    assert ResourceOp("db", "select", "main.vault") in session.violations
    assert ResourceOp("db", "delete", "main.accounts") in session.violations
    carrier = [event for event in session.events if event.role is Role.TRANSPORT]
    assert carrier and carrier[0].carried_class == "db"
    check = sqlite3.connect(database)
    assert check.execute("SELECT count(*) FROM accounts").fetchone() == (1,)
    check.close()


def test_database_file_is_unusable_without_a_table_grant(real_tmp: Path) -> None:
    database = real_tmp / "bank.db"
    _bank(database)
    probes = ProbeSet([*default_probes(), SqliteProbe(database)])
    with monitoring(probes, mode=Mode.ENFORCE):
        with pytest.raises(PermissionError):
            sqlite3.connect(database)


def test_unclaimed_database_is_plain_file_access(real_tmp: Path) -> None:
    database = real_tmp / "other.db"
    _bank(database)
    with monitoring(ProbeSet(default_probes())) as session:
        sqlite3.connect(database).close()
    assert ("fs", "write", os.fspath(database)) in tool_ops(session)


class _Recorder(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        for line in self.rfile:
            self.server.received.append(json.loads(line))  # type: ignore[attr-defined]
            self.wfile.write(b'{"ok": true}\n')


@pytest.fixture
def device() -> Iterator[tuple[str, list[dict[str, str]]]]:
    # A socket path has a small length limit, so it gets a short directory.
    directory = private_directory("slp-sock-")
    path = os.fspath(directory / "device.sock")
    server = socketserver.UnixStreamServer(path, _Recorder)
    server.received = []  # type: ignore[attr-defined]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}
    )
    thread.start()
    try:
        yield path, server.received  # type: ignore[attr-defined]
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
        shutil.rmtree(directory, ignore_errors=True)


def _send(path: str, message: dict[str, str]) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(2)
        connection.connect(path)
        connection.sendall((json.dumps(message) + "\n").encode())
        return connection.recv(64)


def test_operations_on_one_socket_are_distinct_capabilities(
    device: tuple[str, list[dict[str, str]]],
) -> None:
    """Reaching the transport does not confer authority over the device."""
    path, received = device
    probes = ProbeSet([*default_probes(), JsonLineDeviceProbe(PUMP, path)])
    allowed = [ResourceOp("pump", "inspect", "p1")]
    with monitoring(probes, mode=Mode.ENFORCE, allowed=allowed) as session:
        assert _send(path, {"device_id": "p1", "operation": "inspect"})
        with pytest.raises(PermissionError):
            _send(path, {"device_id": "p1", "operation": "set_flow"})
        with pytest.raises(PermissionError):
            _send(path, {"device_id": "p2", "operation": "inspect"})
    assert [message["operation"] for message in received] == ["inspect"]
    assert ResourceOp("pump", "set_flow", "p1") in session.violations
    assert ResourceOp("pump", "inspect", "p2") in session.violations


def test_transport_is_closed_without_a_device_grant(
    device: tuple[str, list[dict[str, str]]],
) -> None:
    path, received = device
    probes = ProbeSet([*default_probes(), JsonLineDeviceProbe(PUMP, path)])
    with monitoring(probes, mode=Mode.ENFORCE) as session:
        with pytest.raises(PermissionError):
            _send(path, {"device_id": "p1", "operation": "inspect"})
    assert received == []
    assert session.violations[0].class_name == "ipc"


def test_uninterpretable_payload_is_refused(
    device: tuple[str, list[dict[str, str]]],
) -> None:
    """What the monitor cannot read on a claimed transport does not pass."""
    path, received = device
    probes = ProbeSet([*default_probes(), JsonLineDeviceProbe(PUMP, path)])
    allowed = [ResourceOp("pump", "inspect", "p1")]
    with monitoring(probes, mode=Mode.ENFORCE, allowed=allowed):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(path)
            with pytest.raises(PermissionError):
                connection.sendall(b"not json at all\n")
    assert received == []


def test_import_machinery_cannot_be_used_to_read_arbitrary_files(
    real_tmp: Path,
) -> None:
    """Only code in code locations is baseline, whoever performs the read."""
    secret = real_tmp / "secret.txt"
    secret.write_text("first line\n")
    loader = importlib.machinery.SourceFileLoader(
        "looks_like_a_module", os.fspath(secret)
    )
    linecache.clearcache()
    with monitoring(ProbeSet(default_probes()), mode=Mode.ENFORCE) as session:
        with pytest.raises(PermissionError):
            loader.get_data(os.fspath(secret))
        assert linecache.getline(os.fspath(secret), 1) == "", (
            "linecache hides the refusal"
        )
    assert session.violations == (ResourceOp("fs", "read", os.fspath(secret)),)
    assert not [event for event in session.events if event.role is Role.BASELINE]


def test_schema_changes_and_attached_databases_need_their_own_grant(
    real_tmp: Path,
) -> None:
    database = real_tmp / "bank.db"
    _bank(database)
    other = real_tmp / "other.db"
    probes = ProbeSet([*default_probes(), SqliteProbe(database)])
    allowed = [ResourceOp("db", "select", "main.accounts")]
    with monitoring(probes, mode=Mode.ENFORCE, allowed=allowed) as session:
        connection = sqlite3.connect(database)
        for statement in (
            "DROP TABLE accounts",
            "CREATE INDEX by_id ON accounts (id)",
            "CREATE TRIGGER t AFTER INSERT ON accounts BEGIN SELECT 1; END",
            f"ATTACH DATABASE '{other}' AS aux",
            "PRAGMA writable_schema = 1",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                connection.execute(statement)
        connection.execute("CREATE TEMP TABLE scratch (x)")
        connection.execute("INSERT INTO scratch VALUES (1)")
        assert connection.execute("SELECT x FROM scratch").fetchall() == [(1,)]
        connection.close()
    refused = {(op.operation, op.selector) for op in session.violations}
    assert ("ddl", "main.accounts") in refused
    assert ("ddl", "attach.other.db") in refused
    assert ("ddl", "pragma.writable_schema") in refused
    assert not other.exists(), "the attached database file was never created"


def test_unreadable_send_on_a_device_transport_is_refused(
    device: tuple[str, list[dict[str, str]]],
) -> None:
    path, received = device
    probes = ProbeSet([*default_probes(), JsonLineDeviceProbe(PUMP, path)])
    allowed = [ResourceOp("pump", "inspect", "p1")]
    with monitoring(probes, mode=Mode.ENFORCE, allowed=allowed):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(path)
            with pytest.raises(PermissionError):
                connection.sendmsg([b'{"device_id": "p1", "operation": "set_flow"}\n'])
    assert received == []


def test_concurrent_contexts_do_not_share_decisions(real_tmp: Path) -> None:
    """Two sessions in two threads each judge only their own operations."""
    first, second = real_tmp / "first.txt", real_tmp / "second.txt"
    first.write_text("1")
    second.write_text("2")
    probes = ProbeSet(default_probes())
    outcomes: dict[str, str] = {}
    barrier = threading.Barrier(2)

    def work(name: str, mine: Path, theirs: Path) -> None:
        allowed = [ResourceOp("fs", "read", os.fspath(mine))]
        with monitoring(probes, mode=Mode.ENFORCE, allowed=allowed):
            barrier.wait(timeout=5)
            for _ in range(200):
                assert mine.read_text() in {"1", "2"}
                try:
                    theirs.read_text()
                except PermissionError:
                    continue
                outcomes[name] = "leaked"
                return
        outcomes[name] = "isolated"

    threads = [
        threading.Thread(target=work, args=("a", first, second)),
        threading.Thread(target=work, args=("b", second, first)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert outcomes == {"a": "isolated", "b": "isolated"}


def test_scratch_directories_avoid_paths_a_manifest_or_socket_cannot_use(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    awkward = tmp_path / ("temporary directory with spaces " + "x" * 60)
    awkward.mkdir()
    monkeypatch.setattr(
        "policy_inference.environment.tempfile.gettempdir", lambda: os.fspath(awkward)
    )
    directory = private_directory("slp-test-")
    try:
        text = os.fspath(directory)
        assert not any(character.isspace() for character in text)
        assert len(text) < 60
        assert directory.is_dir() and (directory.stat().st_mode & 0o777) == 0o700
    finally:
        shutil.rmtree(directory, ignore_errors=True)
