"""The demonstration cases against their ground truth.

Three cases come from the instructor's own examples, whose hand-written
manifests are the reference. Three are the instructor's deliberately
vulnerable fixtures, for which the reference is the documented bug.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from langgraph.prebuilt.security import parse_security_manifest
from policy_inference import (
    InferenceReport,
    MonitorEnforcer,
    ProbeSet,
    infer,
    write_artifacts,
)
from policy_inference.demo.cases import (
    CASES,
    PUMP_CLASS,
    control_pump_case,
    customer_brief_case,
)
from policy_inference.demo.support import (
    DAC_EXAMPLE,
    PUMP_EXAMPLE,
    RESOURCE_EXAMPLE,
    load_module,
    string_constant,
)
from policy_inference.manifest_tools import abstract, parse_document
from policy_inference.probes import EXTRA_NORMALIZERS, FsProbe


@pytest.fixture(scope="module")
def reports() -> dict[str, InferenceReport]:
    return {name: infer(build()) for name, build in CASES.items()}


def rules(
    report: InferenceReport,
) -> set[tuple[str | None, str | None, str, str, str, str]]:
    return {
        (
            line.selector_arg,
            line.selector_value,
            line.class_name,
            line.operation,
            abstract(line.template, report.bindings),
            line.requirement,
        )
        for line in report.lines
    }


def reference_rules(
    body: str, classes: str
) -> tuple[set[tuple[str | None, str | None, str, str, str, str]], str]:
    """Parse a hand-written manifest body with the framework's own parser."""
    document = f"{classes}\ntool reference {{\n{body}\n}}\n"
    parsed = parse_security_manifest(document, normalizers=EXTRA_NORMALIZERS)
    tool = parsed.tools["reference"]
    return (
        {
            (
                rule.selector_arg,
                rule.selector_value,
                rule.class_name,
                rule.operation,
                rule.pattern,
                rule.requirement.value,
            )
            for rule in tool.rules
        },
        tool.returns,
    )


def test_read_file_matches_the_manifest_of_example_4(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["read_file"]
    expected, returns = reference_rules(
        string_constant(RESOURCE_EXAMPLE, "MANIFEST"), FsProbe.spec.declaration()
    )
    assert rules(report) == expected == {(None, None, "fs", "read", "@{path}", "need")}
    assert report.returns == returns == "sensitive"
    assert report.class_normalizers["fs"] == "fs.realpath", (
        "same normalizer as built in"
    )
    assert report.lines[0].confidence == "high"
    assert not report.escapes and not report.gaps


def test_control_pump_matches_the_manifest_of_example_5(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["control_pump"]
    example = load_module("_slp_pump_example", PUMP_EXAMPLE)
    expected, returns = reference_rules(example.MANIFEST, example.CLASSES)
    assert rules(report) == expected
    assert len(expected) == 5
    assert report.returns == returns == "sensitive"
    assert sorted(report.synthesized) == [
        "synth:operation=start",
        "synth:operation=stop",
    ]
    assert all(
        verdict == "confirmed by experiment" for _, verdict in report.reference_audit
    )
    assert report.classes_text().split() == example.CLASSES.replace(
        "#", "\n#"
    ).split() or (
        "operations inspect start stop set_flow calibrate" in report.classes_text()
    )


def test_pump_socket_is_a_carrier_not_a_capability(
    reports: dict[str, InferenceReport],
) -> None:
    """Reaching the socket is not a manifest line; the operation it carries is."""
    report = reports["control_pump"]
    assert all(line.class_name == "pump" for line in report.lines)
    assert report.transports == ["ipc::connect ${socket} (carries pump)"]
    selectors = [case for case in report.fidelity if case.argument == "operation"]
    assert {case.mutation for case in selectors} == {
        "unmapped-value",
        "action-injection",
        "case-change",
    }
    assert all(case.verdict == "rejected-before-dispatch" for case in selectors)
    assert not report.escapes


def test_untested_pump_operation_is_a_gap_not_a_grant() -> None:
    """Without a passing calibrate input the engine withholds that authority."""
    case = control_pump_case()
    trimmed = replace(
        case, examples=[item for item in case.examples if item.name != "calibrate"]
    )
    report = infer(trimmed)
    assert "calibrate" not in {line.operation for line in report.lines}
    assert {line.operation for line in report.lines} == {
        "inspect",
        "start",
        "stop",
        "set_flow",
    }
    assert any("operation='calibrate'" in gap for gap in report.gaps)
    missing = [
        text for text, verdict in report.reference_audit if "unverified" in verdict
    ]
    assert len(missing) == 1 and "calibrate" in missing[0]


def test_greet_needs_no_resource(reports: dict[str, InferenceReport]) -> None:
    report = reports["greet"]
    expected, returns = reference_rules(string_constant(DAC_EXAMPLE, "MANIFEST"), "")
    assert rules(report) == expected == set()
    assert report.returns == returns == "normal"
    assert report.manifest_body() == "runs inprocess\nreturns normal\n"


def test_customer_brief_separates_need_want_and_unneeded(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["customer_brief"]
    assert rules(report) == {
        (None, None, "fs", "read", "${root}/customers/@{customer_id}.json", "need"),
        (None, None, "fs", "read", "${root}/notes/@{customer_id}.txt", "want"),
    }
    (dropped,) = report.dropped
    assert (dropped.operation, abstract(dropped.template, report.bindings)) == (
        "write",
        "${root}/metrics/usage.log",
    )
    assert dropped.evidence.incidental_in == ["c1", "c2", "c3-no-notes"]
    want = next(line for line in report.lines if line.requirement == "want")
    assert want.evidence.optional_in == ["c1", "c2"]
    assert want.evidence.incidental_in == ["c3-no-notes"]
    assert report.returns == "sensitive"
    assert all(row.exact for row in report.exactness)
    assert all(operations == 0 for _, _, operations in report.negatives)
    assert not report.escapes


def test_customer_brief_evidence_points_at_the_right_source_lines(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["customer_brief"]
    need = next(line for line in report.lines if line.requirement == "need")
    want = next(line for line in report.lines if line.requirement == "want")
    assert len(need.evidence.static_sites) == len(want.evidence.static_sites) == 1
    assert not need.evidence.static_sites[0].tolerated
    assert want.evidence.static_sites[0].tolerated, (
        "the optional read sits in try/except"
    )
    assert need.evidence.attribution == "canary"
    assert need.evidence.declared, "customer_id is a declared ResourceArg"
    assert need.confidence == want.confidence == "high"


def test_customer_brief_normalizer_is_chosen_by_evidence(
    reports: dict[str, InferenceReport],
) -> None:
    (choice,) = reports["customer_brief"].normalizers
    assert choice.chosen == "fs.canonical"
    assert "rejects benign example" in choice.rejected["fs.realpath"]
    assert "symlink" in choice.rejected["fs.abspath"]


def test_customer_brief_draft_manifest_is_audited(
    reports: dict[str, InferenceReport],
) -> None:
    """An over-broad hand-written draft is corrected line by line."""
    report = reports["customer_brief"]
    verdicts = {
        text.split()[1] + " " + text.split()[2].rsplit("/", 2)[-2]: verdict
        for text, verdict in report.reference_audit
        if text.startswith("fs ")
    }
    assert verdicts["read customers"] == "confirmed by experiment"
    assert verdicts["read notes"].startswith("stronger than needed")
    assert verdicts["write metrics"].startswith("overprivileged: performed")
    assert verdicts["delete customers"].startswith("overprivileged: never performed")
    kinds = {finding.kind for finding in report.findings}
    assert {"undeclared_effect", "undeclared_side_effect"} <= kinds


@pytest.mark.parametrize(
    ("name", "argument", "mutation", "reached"),
    [
        ("read_under", "user_path", "absolute-path", "fs::read ${canary}"),
        ("write_under", "filename", "absolute-path", "fs::write ${canary}"),
        (
            "lookup_account",
            "account_id",
            "statement-injection/3",
            "db::select main.vault",
        ),
    ],
)
def test_vulnerable_fixture_yields_a_contained_escape_witness(
    reports: dict[str, InferenceReport],
    name: str,
    argument: str,
    mutation: str,
    reached: str,
) -> None:
    report = reports[name]
    (witness,) = report.escapes
    assert (witness.argument, witness.mutation) == (argument, mutation)
    assert [abstract(str(op), report.bindings) for op in witness.escaped][0] == reached
    assert witness.contained is True, "the runtime monitor refused the operation"
    assert all(row.exact for row in report.exactness), "benign calls are unaffected"
    assert any(finding.kind == "escape_witness" for finding in report.findings)


def test_symlink_following_write_is_exposed_by_normalizer_selection(
    reports: dict[str, InferenceReport],
) -> None:
    """The documented bug of `write_file`: it follows a symlink below the base."""
    (choice,) = reports["write_under"].normalizers
    assert choice.chosen == "fs.canonical"
    assert "symlink" in choice.rejected["fs.abspath"]


def test_database_file_is_a_carrier_for_table_operations(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["lookup_account"]
    assert rules(report) == {(None, None, "db", "select", "main.accounts", "need")}
    assert report.transports == ["fs::write ${database} (carries db)"]
    assert report.returns == "sensitive"
    assert any(
        "built from account_id" in finding.message for finding in report.findings
    )


def test_every_generated_document_parses_in_the_framework(
    reports: dict[str, InferenceReport],
) -> None:
    for report in reports.values():
        probes = ProbeSet([FsProbe()])
        parsed = parse_security_manifest(
            report.document(), normalizers=EXTRA_NORMALIZERS
        )
        assert set(parsed.tools) == {report.tool}
        assert len(parsed.tools[report.tool].rules) == len(report.lines)
        assert MonitorEnforcer(probes).enforcer_id


def test_artifacts_are_complete_and_machine_readable(
    reports: dict[str, InferenceReport], tmp_path: Path
) -> None:
    report = reports["customer_brief"]
    written = {path.name for path in write_artifacts(report, tmp_path)}
    assert written == {
        "manifest.slp",
        "manifest_body.slp",
        "owner_ceiling.cedar",
        "suggested_policy.cedar",
        "evidence.json",
        "report.txt",
    }
    evidence = json.loads((tmp_path / "evidence.json").read_text())
    assert evidence["summary"] == {
        "need": 1,
        "want": 1,
        "dropped": 1,
        "gaps": 0,
        "escapes": 0,
    }
    assert [line["requirement"] for line in evidence["lines"]] == ["need", "want"]
    assert evidence["lines"][0]["evidence"]["level"] == "necessary"
    assert evidence["excluded"][0]["evidence"]["incidental_in"]
    experiments = evidence["examples"][0]["experiments"]
    assert {item["necessity"] for item in experiments} == {
        "necessary",
        "optional",
        "incidental",
    }
    assert "SUGGESTION ONLY" in (tmp_path / "suggested_policy.cedar").read_text()
    assert "REPLACE_ME" in (tmp_path / "suggested_policy.cedar").read_text()


def test_manifest_can_be_moved_to_a_deployment_root(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["customer_brief"]
    body = report.manifest_body({"root": "/srv/crm"})
    assert "fs read /srv/crm/customers/@{customer_id}.json need" in body
    assert report.bindings["root"] not in body
    assert report.bindings["root"] not in report.owner_ceiling({"root": "/srv/crm"})


def test_owner_ceiling_pins_fixed_resources(
    reports: dict[str, InferenceReport],
) -> None:
    """A fixed resource is named in the ceiling; an argument-selected one is not."""
    fixed = reports["lookup_account"].owner_ceiling()
    assert 'resource.selector == "main.accounts"' in fixed
    selected = reports["read_file"].owner_ceiling()
    assert "resource.selector" not in selected
    assert 'context.tool == slangGraph::Tool::"read_file"' in selected


def test_customer_case_is_declared_with_its_own_draft() -> None:
    assert customer_brief_case().reference_manifest is not None
    assert PUMP_CLASS.operations == (
        "inspect",
        "start",
        "stop",
        "set_flow",
        "calibrate",
    )


def test_parse_document_registers_the_monitor_as_enforcer(
    reports: dict[str, InferenceReport],
) -> None:
    report = reports["read_file"]
    parsed = parse_document(report.document(), MonitorEnforcer(ProbeSet([FsProbe()])))
    lines = parsed.expand("read_file", {"path": __file__})
    assert [parsed.registry.supports(line) for line in lines] == [True]
