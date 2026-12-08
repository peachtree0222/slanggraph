"""Example 6: infer a least-privilege manifest, review it, and enforce it.

Examples 4 and 5 start from a manifest someone wrote by hand. This example
starts from the tool itself:

1. The inference engine runs `customer_brief` on three benign examples,
   denies each operation in turn, and derives which lines are `need`, which
   are `want`, and which access the tool performs without needing it.
2. The inferred manifest is bound to the tool with a reviewed Cedar policy.
   Authorization and grant construction are the framework's; the difference
   is that the tool then runs under a monitor that refuses every operation
   outside the surviving grant.
3. A deliberately vulnerable tool shows why the monitor matters: Cedar
   authorizes the resource it was told about, the tool reaches for another
   one, and the operation is refused before it happens.

Run from the repository root:

    python3 workspace/06_policy_inference_quickstart.py

Every step asserts the outcome it describes, so the script fails loudly if
any claim stops being true.
"""

from __future__ import annotations

import argparse
import codecs
import json
import locale
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from policy_inference import Runner, infer, render, write_artifacts
from policy_inference.cli import guarded
from policy_inference.demo.cases import (
    customer_brief_case,
    read_under_case,
)
from policy_inference.demo.harness import CallOutcome, SecuredTool


def customer_policy(root: str) -> str:
    """The organizational decision, written and reviewed by a person.

    Inference says what the tool needs. Who may hold that authority is not in
    the code, so this policy is not inferred.
    """
    customers = json.dumps(f"{root}/customers/*")
    notes = json.dumps(f"{root}/notes/*")
    return f"""
// Alice may read customer records and their notes.
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"fs::read",
  resource
) when {{
  resource.selector like {customers} || resource.selector like {notes}
}};

// Bob may read customer records only.
permit (
  principal == slangGraph::User::"bob",
  action == slangGraph::Action::"fs::read",
  resource
) when {{
  resource.selector like {customers}
}};
"""


def shared_policy(root: str) -> str:
    shared = json.dumps(f"{root}/shared/*")
    return f"""
permit (
  principal == slangGraph::User::"alice",
  action == slangGraph::Action::"fs::read",
  resource
) when {{
  resource.selector like {shared}
}};
"""


def show(title: str, outcome: CallOutcome, root: str) -> None:
    def short(text: object) -> str:
        return str(text).replace(root, "${root}")

    print(f"\n{title}")
    if not outcome.authorized:
        print("  authorization: DENY before dispatch")
        print(f"  reason: {short(outcome.denial)[:150]}")
        return
    print("  authorization: ALLOW")
    for op in outcome.granted:
        print(f"  grant: {short(op)}")
    for op in outcome.refused:
        print(f"  refused at runtime: {short(op)}")
    if outcome.completed:
        print(f"  result: {short(outcome.result)}")
    else:
        print(f"  call failed after dispatch: {short(outcome.error)[:110]}")


def part_one(cedar: str, artifacts: Path | None) -> None:
    print("=" * 78)
    print("Part 1. Infer, review, enforce: customer_brief")
    print("=" * 78)
    case = customer_brief_case()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        print(render(report))
        assert [line.requirement for line in report.lines] == ["need", "want"]
        assert [line.operation for line in report.dropped] == ["write"]
        assert all(row.exact for row in report.exactness)
        if artifacts is not None:
            for path in write_artifacts(report, artifacts / report.case):
                print(f"wrote {path}")

        root = runner.bindings["root"]
        print("Manifest bound to the tool:")
        for row in report.manifest_body().strip().splitlines():
            print("  " + row.replace(root, "${root}"))
        secured = SecuredTool(runner, report, customer_policy(root), cedar=cedar)
        usage_log = Path(root) / "metrics" / "usage.log"
        runner.environment.reset()

        alice = secured.call("alice", {"customer_id": "c1"})
        show("alice asks for c1 (may read records and notes)", alice, root)
        assert alice.completed and "Prefers email" in str(alice.result)
        assert len(alice.granted) == 2
        assert [op.operation for op in alice.refused] == ["write"]
        assert usage_log.read_text() == "", (
            "the unneeded telemetry write must not happen"
        )

        bob = secured.call("bob", {"customer_id": "c1"})
        show("bob asks for c1 (may read records, not notes)", bob, root)
        assert bob.completed and "Ada Lovelace" in str(bob.result)
        assert "Prefers email" not in str(bob.result), (
            "a denied `want` line omits the notes"
        )
        assert len(bob.granted) == 1

        mallory = secured.call("mallory", {"customer_id": "c1"})
        show("mallory asks for c1 (no policy)", mallory, root)
        assert not mallory.authorized and mallory.denial

        traversal = secured.call("alice", {"customer_id": "../metrics/usage"})
        show("alice passes customer_id='../metrics/usage'", traversal, root)
        assert not traversal.authorized, "the normalized selector is outside her policy"
        print("\nPart 1 assertions passed.")
    finally:
        runner.close()


def part_two(cedar: str, artifacts: Path | None) -> None:
    print()
    print("=" * 78)
    print("Part 2. A tool that argument-level policy cannot bound: read_under")
    print("=" * 78)
    case = read_under_case()
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        print(render(report))
        assert report.escapes, "the absolute-path variant must be found"
        assert all(witness.contained for witness in report.escapes)
        if artifacts is not None:
            for path in write_artifacts(report, artifacts / report.case):
                print(f"wrote {path}")

        root, canary = runner.bindings["root"], runner.bindings["canary"]
        secured = SecuredTool(runner, report, shared_policy(root), cedar=cedar)
        runner.environment.reset()
        base = f"{root}/shared"

        benign = secured.call("alice", {"base": base, "user_path": "report.txt"})
        show("alice reads report.txt below the shared directory", benign, root)
        assert benign.completed and "quarterly report" in str(benign.result)

        # The file below exists exactly where the manifest believes the hostile
        # call points, so normalization succeeds and Cedar says yes.
        decoy = Path(os.path.normpath(f"{base}/{canary}"))
        decoy.parent.mkdir(parents=True, exist_ok=True)
        decoy.write_text("harmless decoy\n")
        hostile = secured.call("alice", {"base": base, "user_path": canary})
        show("alice passes an absolute path as user_path", hostile, root)
        assert hostile.authorized, "Cedar authorized the path it was shown"
        assert not hostile.completed, "the monitor refused the path the tool opened"
        assert [op.selector for op in hostile.refused] == [canary]
        print("\nPart 2 assertions passed.")
    finally:
        runner.close()


def require_utf8() -> None:
    """Re-run under Python's UTF-8 mode when the locale is not UTF-8.

    The framework decodes the Cedar CLI's output with the locale encoding and
    Cedar prints non-ASCII symbols, so in any other locale every authorization
    fails inside the framework before this example's code is reached.
    """
    encoding = locale.getpreferredencoding(False)
    if sys.flags.utf8_mode or codecs.lookup(encoding).name == "utf-8":
        return
    os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])


def main() -> None:
    require_utf8()
    parser = argparse.ArgumentParser(
        description="Infer a manifest for a tool, then enforce it with Cedar."
    )
    parser.add_argument("--cedar", default="cedar", help="path to the Cedar CLI")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="directory to write manifests, Cedar files, and evidence into",
    )
    args = parser.parse_args()
    if shutil.which(args.cedar) is None:
        raise SystemExit(
            f"The Cedar CLI was not found ({args.cedar!r}). Install it or pass "
            "--cedar /path/to/cedar. Workspace examples 2 to 5 need it as well."
        )
    try:
        part_one(args.cedar, args.artifacts)
        part_two(args.cedar, args.artifacts)
    except ValueError as exc:
        if sys.version_info < (3, 14) or "mediation obligations" not in str(exc):
            raise
        # Seen on Python 3.14: the framework rejects every secured graph, so
        # workspace examples 2 to 5 stop with this same error.
        raise SystemExit(
            f"The slangGraph framework refused to build a secured graph ({exc}). "
            "On Python 3.14 it does this for workspace examples 2 to 5 as well. "
            "This example is verified on Python 3.10 to 3.13; recreate the "
            "environment with: cd libs/prebuilt && uv sync --python 3.12"
        ) from exc


if __name__ == "__main__":
    raise SystemExit(guarded(main))
