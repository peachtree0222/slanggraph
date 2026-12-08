"""Static candidates: what the analyzer finds in source, and what it flags."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

from policy_inference import ProbeSet, analyze, default_probes

ROOT = Path("/srv/app")
MODES = frozenset({"copy", "delete"})
PROBES = ProbeSet(default_probes())


def sites(function: object) -> set[tuple[str, str]]:
    report = analyze(function, PROBES)  # type: ignore[arg-type]
    return {(site.class_name, site.operation) for site in report.sites}


def test_file_operations_and_their_modes() -> None:
    def tool(name: str) -> str:
        with open(ROOT / name, "a") as handle:
            handle.write("x")
        os.remove(ROOT / "old" / name)
        return (ROOT / name).read_text()

    assert sites(tool) == {("fs", "write"), ("fs", "delete"), ("fs", "read")}


def test_argument_flow_and_constant_prefix_are_recorded() -> None:
    def tool(customer_id: str, unrelated: int) -> str:
        del unrelated
        return (ROOT / "customers" / f"{customer_id}.json").read_text()

    (site,) = analyze(tool, PROBES).sites
    assert site.arg_sources == ("customer_id",)
    assert site.prefix == "/srv/app/customers/"
    assert site.literal is None


def test_fixed_resources_resolve_through_closure_and_globals() -> None:
    log = ROOT / "metrics" / "usage.log"

    def tool() -> None:
        with open(log, "a") as handle:
            handle.write("x")

    (site,) = analyze(tool, PROBES).sites
    assert site.literal == "/srv/app/metrics/usage.log"
    assert site.arg_sources == ()


def test_tolerated_failures_and_guards_are_distinguished() -> None:
    def tool(name: str, verbose: bool) -> str:
        if not name:
            raise ValueError("name required")
        try:
            extra = (ROOT / "notes" / name).read_text()
        except OSError:
            extra = ""
        if verbose:
            os.listdir(ROOT)
        return extra

    by_operation = {site.operation: site for site in analyze(tool, PROBES).sites}
    assert by_operation["read"].tolerated
    assert not by_operation["list"].tolerated
    assert "verbose" in by_operation["list"].guards
    assert any("not (not name)" in guard for guard in by_operation["read"].guards)


def test_dispatch_literals_are_collected_from_every_comparison_form() -> None:
    def tool(mode: str, kind: str, level: str) -> None:
        if mode not in MODES:
            raise ValueError(mode)
        if kind == "full" or kind in {"quick", "deep"}:
            pass
        match level:
            case "low" | "high":
                pass

    literals = analyze(tool, PROBES).literals
    assert literals["mode"] == ("copy", "delete")
    assert literals["kind"] == ("deep", "full", "quick")
    assert literals["level"] == ("high", "low")


def test_calls_into_user_code_are_followed_with_argument_identity() -> None:
    class Store:
        def __init__(self, directory: Path) -> None:
            self.directory = directory

        def load(self, key: str, flavor: str) -> list[str]:
            if flavor != "plain":
                raise ValueError(flavor)
            return [line for line in (self.directory / key).read_text().splitlines()]

    store = Store(ROOT / "store")

    def tool(key: str, flavor: str) -> list[str]:
        return [item.upper() for item in store.load(key, flavor)]

    report = analyze(tool, PROBES)
    (site,) = report.sites
    assert (site.class_name, site.operation) == ("fs", "read")
    assert site.arg_sources == ("key",), (
        "the callee's parameter maps back to the tool's"
    )
    assert site.prefix == "/srv/app/store/"
    assert report.literals == {"flavor": ("plain",)}
    assert len(report.functions) == 2


def test_statement_text_built_from_arguments_is_reported() -> None:
    def tool(connection: sqlite3.Connection, account: str) -> list[object]:
        statement = f"SELECT * FROM accounts WHERE id = '{account}'"
        return list(connection.execute(statement))

    report = analyze(tool, PROBES)
    (site,) = report.sites
    assert (site.class_name, site.operation, site.literal) == (
        "db",
        "select",
        "main.accounts",
    )
    assert any("account" in note for note in report.constructed_identities)


def test_join_onto_a_base_is_reported() -> None:
    def tool(base: str, user_path: str) -> str:
        with open(os.path.join(base, user_path)) as handle:
            return handle.read()

    report = analyze(tool, PROBES)
    assert sites(tool) == {("fs", "read")}
    assert any("absolute component" in note for note in report.constructed_identities)


def test_dynamic_constructs_are_reported_as_blind_spots() -> None:
    def tool(expression: str, attribute: str) -> object:
        value = eval(expression)
        return getattr(value, attribute)

    features = analyze(tool, PROBES).dynamic_features
    assert any(feature.startswith("eval") for feature in features)
    assert any(feature.startswith("getattr") for feature in features)


def test_processes_and_network_are_candidates() -> None:
    import subprocess  # noqa: PLC0415
    import urllib.request  # noqa: PLC0415

    def tool(command: str, url: str) -> bytes:
        subprocess.run(command, shell=True, check=False)
        with urllib.request.urlopen(url) as response:
            return response.read()

    assert sites(tool) == {("proc", "exec"), ("net", "connect")}


def test_source_that_cannot_be_read_is_a_note_not_a_crash() -> None:
    report = analyze(len, PROBES)
    assert report.sites == ()
    assert report.notes
