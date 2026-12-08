"""The bridge to the manifest language: what may be written, and how safely."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from policy_inference import MonitorEnforcer, ProbeSet, default_probes
from policy_inference.manifest_tools import (
    NormalizerBench,
    Rejected,
    abstract,
    bind_template,
    owner_policy,
    parse_document,
    pattern_problem,
    predict,
    rebase,
    selector_value_problem,
    suggested_principal_policy,
)
from policy_inference.model import InferredLine, ResourceOp
from policy_inference.probes import FsProbe

DOCUMENT = (
    FsProbe.spec.declaration("fs.canonical")
    + """
tool archive {
  runs inprocess
  map mode=copy fs read /srv/docs/@{name} need
  map mode=copy fs write /srv/archive/@{name} need
  map mode=delete fs delete /srv/docs/@{name} need
  returns normal
}
"""
)


@pytest.mark.parametrize(
    "pattern",
    ["", "two words", "a;b", "a#b", "a{b", "a}b", "line\nbreak", "tab\tbed", "nul\x00"],
)
def test_pattern_that_could_alter_the_manifest_is_refused(pattern: str) -> None:
    """An inferred identity must never be able to inject manifest syntax."""
    assert pattern_problem(pattern) is not None


def test_ordinary_patterns_are_accepted() -> None:
    assert pattern_problem("/srv/data/@{tenant}/reports/@{quarter}.csv") is None
    assert pattern_problem("main.accounts") is None
    assert selector_value_problem("set_flow") is None
    assert selector_value_problem("a b") is not None
    assert selector_value_problem("") is not None


def test_template_binding_follows_the_framework() -> None:
    assert bind_template("/d/@{a}/@{b}.txt", {"a": "x", "b": 7}) == "/d/x/7.txt"
    assert bind_template("/d/@{a}", {}) is None


def test_normalizers_are_run_exactly_as_the_framework_runs_them(real_tmp: Path) -> None:
    existing = real_tmp / "file.txt"
    existing.write_text("x")
    (real_tmp / "link").symlink_to(existing)
    missing = os.fspath(real_tmp / "missing.txt")
    bench = NormalizerBench(
        [
            "fs.realpath",
            "fs.canonical",
            "fs.abspath",
            "identity",
            "db.table",
            "net.endpoint",
        ]
    )
    link = os.fspath(real_tmp / "link")
    assert bench.apply("fs.realpath", link) == os.fspath(existing)
    assert bench.apply("fs.realpath", missing) is None, "the strict form needs the file"
    assert bench.apply("fs.canonical", missing) == missing
    assert bench.apply("fs.canonical", link) == os.fspath(existing)
    assert bench.apply("fs.abspath", link) == link, (
        "the lexical form misses the symlink"
    )
    assert bench.apply("identity", "pump-1") == "pump-1"
    assert bench.apply("identity", "pump 1") is None
    assert bench.apply("db.table", "Accounts") == "main.accounts"
    assert bench.apply("db.table", "accounts; DROP TABLE x") is None
    assert bench.apply("net.endpoint", "Example.COM.:443") == "example.com:443"
    assert bench.apply("net.endpoint", "example.com") is None


def test_prediction_is_the_framework_expansion() -> None:
    manifest = parse_document(DOCUMENT, MonitorEnforcer(ProbeSet(default_probes())))
    assert predict(manifest, "archive", {"mode": "copy", "name": "a.txt"}) == {
        ResourceOp("fs", "read", "/srv/docs/a.txt"),
        ResourceOp("fs", "write", "/srv/archive/a.txt"),
    }
    assert predict(manifest, "archive", {"mode": "copy", "name": "../x"}) == {
        ResourceOp("fs", "read", "/srv/x"),
        ResourceOp("fs", "write", "/srv/x"),
    }, "traversal is resolved before policy sees it"
    for arguments, reason in (
        ({"mode": "purge", "name": "a.txt"}, "unmapped_selector"),
        ({"name": "a.txt"}, "missing_binding"),
        ({"mode": "copy"}, "missing_binding"),
        ({"mode": "copy", "name": "a\nb"}, "invalid_object"),
        ({"mode": "copy", "name": ""}, "invalid_object"),
    ):
        outcome = predict(manifest, "archive", arguments)
        assert isinstance(outcome, Rejected) and reason in outcome.reason


def test_owner_ceiling_pins_escapes_and_leaves_argument_resources_open() -> None:
    text = owner_policy(
        "tool",
        {
            ("fs", "read"): ['/srv/a"b', "/srv/c"],
            ("fs", "write"): None,
            ("db", "select"): ["main.tablé"],
        },
    )
    assert 'resource.selector == "/srv/a\\"b"' in text
    assert 'resource.selector == "/srv/c"' in text
    write = text.split('@id("bound-tool:fs:write")')[1]
    assert "resource.selector" not in write
    select = text.split('@id("bound-tool:db:select")')[1].split("@id")[0]
    assert "resource.selector" not in select, (
        "non-ASCII text is never spliced into Cedar"
    )
    assert text.count("permit (") == 4


def test_generated_cedar_validates_against_the_generated_schema(
    cedar: str, tmp_path: Path
) -> None:
    manifest = parse_document(DOCUMENT, MonitorEnforcer(ProbeSet(default_probes())))
    schema = tmp_path / "schema.cedarschema"
    schema.write_text(manifest.registry.cedar_schema())
    lines = [
        InferredLine("fs", "read", "/srv/docs/@{name}", "need", "mode", "copy"),
        InferredLine("fs", "delete", "/srv/docs/@{name}", "need", "mode", "delete"),
    ]
    documents = {
        "owner.cedar": owner_policy(
            "archive",
            {
                ("fs", "read"): None,
                ("fs", "write"): ['/srv/"q"'],
                ("fs", "delete"): None,
            },
        ),
        "suggested.cedar": suggested_principal_policy(
            lines,
            {lines[0].key: ["/srv/docs/a.txt"], lines[1].key: ['/srv/docs/b".txt']},
        ),
    }
    for name, text in documents.items():
        path = tmp_path / name
        path.write_text(text)
        completed = subprocess.run(
            [
                cedar,
                "validate",
                "--policies",
                os.fspath(path),
                "--schema",
                os.fspath(schema),
                "--schema-format",
                "cedar",
            ],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr


def test_suggested_policy_is_marked_as_a_suggestion() -> None:
    line = InferredLine("fs", "read", "/srv/docs/@{name}", "need")
    text = suggested_principal_policy([line], {line.key: ["/srv/docs/a.txt"]})
    assert text.startswith("// SUGGESTION ONLY")
    assert 'slangGraph::User::"REPLACE_ME"' in text


def test_display_abstraction_and_rebasing() -> None:
    bindings = {
        "root": "/tmp/x/root",
        "canary": "/tmp/x/outside/canary.txt",
        "table": "vault",
    }
    assert abstract("/tmp/x/root/a and /tmp/x/outside/canary.txt", bindings) == (
        "${root}/a and ${canary}"
    )
    assert abstract("main.vault", bindings) == "main.vault", "only paths are abstracted"
    assert rebase("/tmp/x/root/docs/@{n}", bindings, {"root": "/srv/app"}) == (
        "/srv/app/docs/@{n}"
    )
