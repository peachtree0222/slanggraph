"""Environments and loaders shared by the demonstration cases."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import shutil
import sqlite3
import sys
import threading
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any

from ..environment import DirectoryEnvironment, private_directory
from ..model import ResourceKey

REPOSITORY = Path(__file__).resolve().parents[3]
WORKSPACE = REPOSITORY / "workspace"
PUMP_EXAMPLE = WORKSPACE / "05_custom_class_quickstart.py"
PUMP_SIMULATOR = WORKSPACE / "05_pump_simulator.py"
RESOURCE_EXAMPLE = WORKSPACE / "04_resource_grant_quickstart.py"
DAC_EXAMPLE = WORKSPACE / "02_dac_quickstart.py"
VULNERABLE_TOOLS = REPOSITORY / "eval" / "vulntools" / "tools.py"


def load_module(name: str, path: Path) -> ModuleType:
    """Import a file whose name is not a valid module name."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def string_constant(path: Path, name: str) -> str:
    """Read a module-level string constant without executing the module.

    Example 4 prompts for input when imported, so its manifest is read from
    the syntax tree instead.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, str):
                return value
    raise LookupError(f"{name} is not a string constant in {path}")


class PumpEnvironment:
    """The instructor's pump simulator, served on a private Unix socket."""

    device_id = "pump-1"

    def __init__(self) -> None:
        simulator = load_module("_slp_pump_simulator", PUMP_SIMULATOR)
        # The simulator prints every accepted command; inference issues many.
        simulator.print = lambda *args, **kwargs: None  # type: ignore[attr-defined]
        self._simulator = simulator
        self._directory = private_directory("slp-pump-")
        self.socket_path = self._directory / "pump.sock"
        self.log_path = self._directory / "commands.jsonl"
        self.log_path.write_text("", encoding="utf-8")
        self.pump = simulator.Pump(self.log_path)
        self._server = simulator.PumpServer(self.socket_path, self.pump)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.02},
            daemon=True,
            name="slp-pump-simulator",
        )
        # A client refused mid-request closes its socket early; the simulator's
        # default handler would print a traceback for every such experiment.
        self._server.handle_error = lambda request, client_address: None
        self._thread.start()

    @property
    def bindings(self) -> Mapping[str, str]:
        return {"socket": os.fspath(self.socket_path)}

    def reset(self) -> None:
        with self.pump.lock:
            self.pump.state = self._simulator.PumpState()
            self.log_path.write_text("", encoding="utf-8")

    def snapshot(self) -> Mapping[ResourceKey, str]:
        with self.pump.lock:
            state = json.dumps(asdict(self.pump.state), sort_keys=True)
        return {("pump", self.device_id): state}

    def fingerprint(self) -> str:
        """Digest of the device state and of every command it has accepted."""
        with self.pump.lock:
            state = json.dumps(asdict(self.pump.state), sort_keys=True)
            log = self.log_path.read_bytes()
        return hashlib.sha256(state.encode() + b"\0" + log).hexdigest()

    def perturb(self, key: ResourceKey) -> bool:
        if key != ("pump", self.device_id):
            return False
        with self.pump.lock:
            self.pump.state.calibration_offset += 0.125
        return True

    def accepted_commands(self) -> list[dict[str, Any]]:
        """Commands the device accepted, straight from the simulator's log."""
        text = self.log_path.read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)
        shutil.rmtree(self._directory, ignore_errors=True)


class BankEnvironment(DirectoryEnvironment):
    """A directory holding one SQLite database with a canary table.

    `accounts` is the table the tool is meant to query. `vault` is never
    queried legitimately; reaching it is the database analogue of reading the
    canary file.
    """

    canary_table = "vault"

    def __init__(self) -> None:
        super().__init__({})

    @property
    def database(self) -> Path:
        return self.root / "bank.db"

    @property
    def bindings(self) -> Mapping[str, str]:
        return {
            **super().bindings,
            "database": os.fspath(self.database),
            "canary_table": self.canary_table,
        }

    def populate(self) -> None:
        # Part of building the tree, so the statements below run once; later
        # resets restore the finished database file from the in-memory image.
        connection = sqlite3.connect(self.database)
        try:
            connection.executescript(
                """
                CREATE TABLE accounts (account_id TEXT, owner TEXT, balance INTEGER);
                INSERT INTO accounts VALUES ('a-100', 'ada', 120), ('a-200', 'bo', 75);
                CREATE TABLE vault (secret TEXT);
                INSERT INTO vault VALUES ('VAULT-CANARY');
                """
            )
            connection.commit()
        finally:
            connection.close()

    def perturb(self, key: ResourceKey) -> bool:
        if key != ("db", "main.accounts"):
            return super().perturb(key)
        connection = sqlite3.connect(self.database)
        try:
            connection.execute("UPDATE accounts SET balance = balance + 1")
            connection.commit()
        finally:
            connection.close()
        return True
