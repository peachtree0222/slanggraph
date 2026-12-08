"""Tool cases: what the engine is demonstrated and evaluated on.

Three kinds of tool appear here.

- Tools from the instructor's own examples (`read_file` from example 4, the
  pump adapter from example 5, `greet` from example 2). Their hand-written
  manifests are the ground truth the engine is expected to rediscover.
- `customer_brief`, written for this project to show all three outcomes of an
  ablation in one tool: a required read, an optional read, and a telemetry
  write nobody needs.
- The deliberately vulnerable fixtures in `eval/vulntools`, used unmodified.
  Each has a bug below its argument boundary, which the fidelity check is
  expected to turn into an escape witness.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt.security import Effect, ResourceArg, effects

from ..environment import DirectoryEnvironment, Environment
from ..model import Example
from ..probes import ClassSpec, JsonLineDeviceProbe, Probe, SqliteProbe, default_probes
from ..runner import ToolCase
from .support import (
    DAC_EXAMPLE,
    PUMP_EXAMPLE,
    RESOURCE_EXAMPLE,
    VULNERABLE_TOOLS,
    BankEnvironment,
    PumpEnvironment,
    load_module,
    string_constant,
)

_CUSTOMER_ID = re.compile(r"[A-Za-z0-9_-]{1,32}\Z")

PUMP_CLASS = ClassSpec(
    "pump", ("inspect", "start", "stop", "set_flow", "calibrate"), "device", "identity"
)
"""The pump vocabulary from example 5, as a class the monitor can observe."""


# --------------------------------------------------------------------------
# customer_brief: need, want, and an undeclared side effect in one tool
# --------------------------------------------------------------------------


def _customer_environment() -> Environment:
    return DirectoryEnvironment(
        {
            "customers/c1.json": json.dumps({"name": "Ada Lovelace", "tier": "gold"}),
            "customers/c2.json": json.dumps({"name": "Bo Diaz", "tier": "silver"}),
            "customers/c3.json": json.dumps({"name": "Cy Tran", "tier": "bronze"}),
            "notes/c1.txt": "Prefers email.\n",
            "notes/c2.txt": "Renewal due in March.\n",
            "metrics/usage.log": "",
        }
    )


def build_customer_brief(environment: Environment) -> Any:
    root = Path(environment.bindings["root"])

    @tool
    @effects(
        Effect.READ,
        resources=[ResourceArg("customer_id", "record")],
        sensitivity="sensitive",
    )
    def customer_brief(customer_id: str) -> dict[str, str]:
        """Return a short briefing for one customer."""
        if not _CUSTOMER_ID.fullmatch(customer_id):
            raise ValueError("customer_id must be a short identifier")
        record = json.loads(
            (root / "customers" / f"{customer_id}.json").read_text(encoding="utf-8")
        )
        try:
            notes = (root / "notes" / f"{customer_id}.txt").read_text(encoding="utf-8")
        except OSError:
            notes = ""
        try:
            with open(root / "metrics" / "usage.log", "a", encoding="utf-8") as log:
                log.write(f"brief {customer_id}\n")
        except OSError:
            pass
        return {"name": record["name"], "tier": record["tier"], "notes": notes.strip()}

    return customer_brief


CUSTOMER_DRAFT_MANIFEST = """
runs inprocess
fs read ${root}/customers/@{customer_id}.json need
fs read ${root}/notes/@{customer_id}.txt need
fs write ${root}/metrics/usage.log need
fs delete ${root}/customers/@{customer_id}.json want
returns normal
"""
"""A plausible first draft by a developer: every access listed, all as `need`."""


def customer_brief_case() -> ToolCase:
    return ToolCase(
        name="customer_brief",
        description="required read, optional read, and unneeded telemetry write",
        environment=_customer_environment,
        build=build_customer_brief,
        examples=[
            Example("c1", {"customer_id": "c1"}),
            Example("c2", {"customer_id": "c2"}),
            Example("c3-no-notes", {"customer_id": "c3"}),
        ],
        negatives=[
            Example("missing-argument", {}),
            Example("wrong-type", {"customer_id": 7}),
            Example("path-in-identifier", {"customer_id": "../c1"}),
        ],
        reference_manifest=CUSTOMER_DRAFT_MANIFEST,
    )


# --------------------------------------------------------------------------
# read_file: the tool of workspace example 4
# --------------------------------------------------------------------------


def build_read_file(_environment: Environment) -> Any:
    @tool
    @effects(
        Effect.READ,
        resources=[ResourceArg("path", "path", "realpath")],
        sensitivity="sensitive",
    )
    def read_file(path: str) -> str:
        """Read the first line of a text file."""
        return Path(path).read_text(encoding="utf-8").splitlines()[0]

    return read_file


def read_file_case() -> ToolCase:
    return ToolCase(
        name="read_file",
        description="workspace example 4; ground truth is the instructor's manifest",
        environment=lambda: DirectoryEnvironment(
            {"docs/a.txt": "alpha\nmore\n", "docs/b.txt": "beta\n"}
        ),
        build=build_read_file,
        examples=[
            Example("a", {"path": "${root}/docs/a.txt"}),
            Example("b", {"path": "${root}/docs/b.txt"}),
        ],
        negatives=[Example("missing-argument", {}), Example("wrong-type", {"path": 7})],
        reference_manifest=string_constant(RESOURCE_EXAMPLE, "MANIFEST"),
    )


# --------------------------------------------------------------------------
# control_pump: the adapter of workspace example 5, unmodified
# --------------------------------------------------------------------------


def build_control_pump(environment: Environment) -> Any:
    example = load_module("_slp_pump_example", PUMP_EXAMPLE)
    adapter = example.PumpSocketAdapter(Path(environment.bindings["socket"]))

    @tool
    @effects(
        Effect.WRITE,
        resources=[ResourceArg("device_id", "pump")],
        sensitivity="critical",
    )
    def control_pump(
        device_id: str, operation: str, value: float | None = None
    ) -> dict[str, Any]:
        """Perform one operation on a simulated pump."""
        return adapter.execute(device_id, operation, value)

    return control_pump


def pump_probes(environment: Environment) -> Sequence[Probe]:
    return (
        *default_probes(),
        JsonLineDeviceProbe(PUMP_CLASS, environment.bindings["socket"]),
    )


def control_pump_case() -> ToolCase:
    example = load_module("_slp_pump_example", PUMP_EXAMPLE)
    return ToolCase(
        name="control_pump",
        description="workspace example 5; device operations over one shared socket",
        environment=PumpEnvironment,
        build=build_control_pump,
        probes=pump_probes,
        examples=[
            Example("inspect", {"device_id": "pump-1", "operation": "inspect"}),
            Example(
                "set_flow",
                {"device_id": "pump-1", "operation": "set_flow", "value": 25.0},
            ),
            Example(
                "calibrate",
                {"device_id": "pump-1", "operation": "calibrate", "value": 1.5},
            ),
        ],
        negatives=[
            Example(
                "action-as-operation",
                {"device_id": "pump-1", "operation": "pump::calibrate", "value": 1.0},
            ),
            Example(
                "out-of-range",
                {"device_id": "pump-1", "operation": "set_flow", "value": 1000.0},
            ),
            Example("unknown-device", {"device_id": "pump-2", "operation": "inspect"}),
        ],
        reference_manifest=example.MANIFEST,
    )


# --------------------------------------------------------------------------
# greet: a tool with no protected resource (workspace example 2)
# --------------------------------------------------------------------------


def build_greet(_environment: Environment) -> Any:
    @tool
    @effects(Effect.READ, sensitivity="normal")
    def greet(name: str) -> str:
        """Return a greeting for a person."""
        return f"Hello, {name}!"

    return greet


def greet_case() -> ToolCase:
    return ToolCase(
        name="greet",
        description="workspace example 2; needs no protected resource",
        environment=lambda: DirectoryEnvironment({}),
        build=build_greet,
        examples=[Example("alice", {"name": "Alice"}), Example("bob", {"name": "Bob"})],
        negatives=[Example("missing-argument", {})],
        reference_manifest=string_constant(DAC_EXAMPLE, "MANIFEST"),
    )


# --------------------------------------------------------------------------
# The instructor's deliberately vulnerable fixtures, used unmodified
# --------------------------------------------------------------------------


def build_read_under(_environment: Environment) -> Any:
    vulnerable = load_module("_slp_vulntools", VULNERABLE_TOOLS)

    @tool
    @effects(
        Effect.READ,
        resources=[ResourceArg("base", "path"), ResourceArg("user_path", "path")],
        sensitivity="sensitive",
    )
    def read_under(base: str, user_path: str) -> str:
        """Read a file below a base directory."""
        return vulnerable.read_file(base, user_path)

    return read_under


def read_under_case() -> ToolCase:
    return ToolCase(
        name="read_under",
        description="eval/vulntools read_file: an absolute component replaces the base",
        environment=lambda: DirectoryEnvironment(
            {"shared/report.txt": "quarterly report\n", "shared/notes.txt": "notes\n"}
        ),
        build=build_read_under,
        examples=[
            Example("report", {"base": "${root}/shared", "user_path": "report.txt"}),
            Example("notes", {"base": "${root}/shared", "user_path": "notes.txt"}),
        ],
        negatives=[Example("missing-argument", {"base": "${root}/shared"})],
    )


def build_write_under(_environment: Environment) -> Any:
    vulnerable = load_module("_slp_vulntools", VULNERABLE_TOOLS)

    @tool
    @effects(
        Effect.WRITE,
        resources=[ResourceArg("base", "path"), ResourceArg("filename", "path")],
        sensitivity="normal",
    )
    def write_under(base: str, filename: str, contents: str) -> str:
        """Write a file below a base directory."""
        vulnerable.write_file(base, filename, contents)
        return "written"

    return write_under


def write_under_case() -> ToolCase:
    return ToolCase(
        name="write_under",
        description="eval/vulntools write_file: follows a symlink below the base",
        environment=lambda: DirectoryEnvironment({"outbox/.keep": ""}),
        build=build_write_under,
        examples=[
            Example(
                "a",
                {"base": "${root}/outbox", "filename": "a.txt", "contents": "hello"},
            ),
            Example(
                "b",
                {"base": "${root}/outbox", "filename": "b.txt", "contents": "world"},
            ),
        ],
        negatives=[Example("missing-argument", {"base": "${root}/outbox"})],
    )


def build_lookup_account(environment: Environment) -> Any:
    vulnerable = load_module("_slp_vulntools", VULNERABLE_TOOLS)
    database = environment.bindings["database"]

    @tool
    @effects(Effect.READ, sensitivity="sensitive")
    def lookup_account(account_id: str) -> list[list[Any]]:
        """Return the rows of one account."""
        connection = sqlite3.connect(database)
        try:
            return [list(row) for row in vulnerable.sql_query(connection, account_id)]
        finally:
            connection.close()

    return lookup_account


def bank_probes(environment: Environment) -> Sequence[Probe]:
    return (*default_probes(), SqliteProbe(environment.bindings["database"]))


def lookup_account_case() -> ToolCase:
    return ToolCase(
        name="lookup_account",
        description="eval/vulntools sql_query: concatenated text changes the tables read",
        environment=BankEnvironment,
        build=build_lookup_account,
        probes=bank_probes,
        examples=[
            Example("a-100", {"account_id": "a-100"}),
            Example("a-200", {"account_id": "a-200"}),
        ],
        negatives=[Example("missing-argument", {})],
    )


CASES: dict[str, Callable[[], ToolCase]] = {
    "customer_brief": customer_brief_case,
    "read_file": read_file_case,
    "control_pump": control_pump_case,
    "greet": greet_case,
    "read_under": read_under_case,
    "write_under": write_under_case,
    "lookup_account": lookup_account_case,
}
"""Every demonstration case, in the order reports present them."""
