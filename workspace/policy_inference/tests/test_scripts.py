"""The runnable workspace scripts, each in a fresh process."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPOSITORY = Path(__file__).resolve().parents[3]
WORKSPACE = REPOSITORY / "workspace"


def run(*arguments: str, cwd: Path = REPOSITORY) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=cwd,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=180,
    )


def test_quickstart_infers_and_enforces(cedar: str, tmp_path: Path) -> None:
    completed = run(
        os.fspath(WORKSPACE / "06_policy_inference_quickstart.py"),
        "--cedar",
        cedar,
        "--artifacts",
        os.fspath(tmp_path),
    )
    assert completed.returncode == 0, (
        completed.stdout[-2000:] + completed.stderr[-2000:]
    )
    assert "Part 1 assertions passed." in completed.stdout
    assert "Part 2 assertions passed." in completed.stdout
    assert completed.stdout.count("authorization: DENY before dispatch") == 2
    assert (tmp_path / "customer_brief" / "manifest.slp").is_file()
    assert (tmp_path / "read_under" / "evidence.json").is_file()


def test_evaluation_summary_covers_every_case() -> None:
    completed = run(
        os.fspath(WORKSPACE / "07_policy_inference_evaluation.py"), "--summary"
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    rows = [
        line.split()[0] for line in completed.stdout.splitlines()[2:] if line.strip()
    ]
    assert rows == [
        "customer_brief",
        "read_file",
        "control_pump",
        "greet",
        "read_under",
        "write_under",
        "lookup_account",
    ]
    assert completed.stdout.count("identical to hand-written") == 3


def test_evaluation_emits_json_evidence() -> None:
    completed = run(
        os.fspath(WORKSPACE / "07_policy_inference_evaluation.py"),
        "--json",
        "--case",
        "control_pump",
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    (evidence,) = json.loads(completed.stdout)
    assert evidence["tool"] == "control_pump"
    assert evidence["summary"]["need"] == 5
    assert [line["selector"]["value"] for line in evidence["lines"]] == [
        "inspect",
        "start",
        "stop",
        "set_flow",
        "calibrate",
    ]


def test_flow_quickstart_stops_the_leak(cedar: str) -> None:
    completed = run(
        os.fspath(WORKSPACE / "08_flow_labels_quickstart.py"), "--cedar", cedar
    )
    assert completed.returncode == 0, (
        completed.stdout[-2000:] + completed.stderr[-2000:]
    )
    for part in (1, 2, 3):
        assert f"Part {part} assertions passed." in completed.stdout
    assert "measured: CANARY-note-c1 -> ${root}/outbox/mail.txt" in completed.stdout
    assert "object_policy:mac:forbid:save_text:0" in completed.stdout
    assert completed.stdout.count("leaks stopped 4/4") == 2
    assert "/tmp/" not in completed.stdout.split("Part 3.")[1], "paths are abstracted"


def test_fail_open_quickstart_restores_the_check(cedar: str) -> None:
    completed = run(
        os.fspath(WORKSPACE / "09_fail_open_quickstart.py"), "--cedar", cedar
    )
    assert completed.returncode == 0, (
        completed.stdout[-2000:] + completed.stderr[-2000:]
    )
    for part in (1, 2, 3, 4):
        assert f"Part {part} assertions passed." in completed.stdout
    assert "pump flow rate afterwards: 90.0" in completed.stdout
    assert "pump flow rate afterwards: 0.0" in completed.stdout
    assert "the tool itself refused: ValueError: amount is over the limit" in (
        completed.stdout
    )
    assert "authority explored: 5/5" in completed.stdout
    assert completed.stdout.count("check restored") == 5


def test_sandbox_quickstart_contains_what_the_monitor_misses(cedar: str) -> None:
    from policy_inference.sandbox import support  # noqa: PLC0415

    if not support().available:
        pytest.skip(support().describe())
    completed = run(os.fspath(WORKSPACE / "10_sandbox_quickstart.py"), "--cedar", cedar)
    assert completed.returncode == 0, (
        completed.stdout[-2000:] + completed.stderr[-2000:]
    )
    for part in (1, 2, 3):
        assert f"Part {part} assertions passed." in completed.stdout
    assert completed.stdout.count("HAPPENED       stopped") == 4
    assert "kernel layer: landlock-abi" in completed.stdout
    assert "greet('mallory')  refused: ['read']" in completed.stdout


def test_evaluation_compares_snapshots() -> None:
    completed = run(
        os.fspath(WORKSPACE / "07_policy_inference_evaluation.py"),
        "--compare-snapshots",
    )
    assert completed.returncode == 0, (
        completed.stdout[-2000:] + completed.stderr[-2000:]
    )
    assert "Both ways produced identical evidence for every case." in completed.stdout
    rows = {
        line.split()[0]: line.split()
        for line in completed.stdout.splitlines()[2:]
        if line.strip() and not line.startswith("Both")
    }
    runs, executed, reused = (int(rows["total"][index]) for index in (1, 2, 3))
    assert runs == executed + reused and reused > 0
    assert runs == sum(int(row[1]) for name, row in rows.items() if name != "total"), (
        "both ways are asked for the same experiments"
    )
    assert all(row[-1] == "yes" for row in rows.values())


def test_evaluation_runs_without_snapshots() -> None:
    plain = run(
        os.fspath(WORKSPACE / "07_policy_inference_evaluation.py"),
        "--json",
        "--no-snapshots",
        "--case",
        "read_under",
    )
    fast = run(
        os.fspath(WORKSPACE / "07_policy_inference_evaluation.py"),
        "--json",
        "--case",
        "read_under",
    )
    assert plain.returncode == 0 and fast.returncode == 0, plain.stderr + fast.stderr
    (slow_evidence,), (fast_evidence,) = (
        json.loads(plain.stdout),
        json.loads(fast.stdout),
    )
    assert slow_evidence["cost"]["reused_runs"] == 0
    assert fast_evidence["cost"]["reused_runs"] > 0
    assert slow_evidence["cost"]["runs"] == fast_evidence["cost"]["runs"]
    assert slow_evidence["summary"] == fast_evidence["summary"]
    assert [item["verdict"] for item in slow_evidence["fidelity"]] == [
        item["verdict"] for item in fast_evidence["fidelity"]
    ]


def test_package_runs_as_a_module() -> None:
    completed = run(
        "-m", "policy_inference", "--summary", "--case", "greet", cwd=WORKSPACE
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert "greet" in completed.stdout


def run_without_a_reader(
    *arguments: str, unbuffered: bool
) -> subprocess.CompletedProcess[str]:
    """Run a script whose standard output is a pipe nobody reads any more."""
    environment = dict(os.environ)
    environment.pop("PYTHONUNBUFFERED", None)
    if unbuffered:
        environment["PYTHONUNBUFFERED"] = "1"
    read_end, write_end = os.pipe()
    os.close(read_end)
    try:
        return subprocess.run(
            [sys.executable, *arguments],
            cwd=REPOSITORY,
            env=environment,
            stdout=write_end,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=180,
        )
    finally:
        os.close(write_end)


@pytest.mark.parametrize(
    ("options", "unbuffered"),
    [
        ((), False),
        (("--summary",), False),
        ((), True),
        (("--json",), True),
        (("--compare-snapshots",), False),
    ],
)
def test_evaluation_ends_quietly_when_its_reader_leaves(
    options: tuple[str, ...], unbuffered: bool
) -> None:
    """`script | head` closes the pipe early; that must not look like a crash."""
    completed = run_without_a_reader(
        os.fspath(WORKSPACE / "07_policy_inference_evaluation.py"),
        *options,
        unbuffered=unbuffered,
    )
    assert completed.returncode == 1
    assert completed.stderr == ""


@pytest.mark.parametrize("unbuffered", [False, True])
@pytest.mark.parametrize(
    "script",
    [
        "06_policy_inference_quickstart.py",
        "08_flow_labels_quickstart.py",
        "09_fail_open_quickstart.py",
    ],
)
def test_quickstart_ends_quietly_when_its_reader_leaves(
    cedar: str, script: str, unbuffered: bool
) -> None:
    completed = run_without_a_reader(
        os.fspath(WORKSPACE / script),
        "--cedar",
        cedar,
        unbuffered=unbuffered,
    )
    assert completed.returncode == 1
    assert completed.stderr == ""
