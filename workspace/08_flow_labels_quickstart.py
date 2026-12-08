"""Example 8: stop a session from moving a secret out, using the grants it got.

Examples 2 to 7 decide one call at a time. This example is about what
several allowed calls add up to. An agent holds three tools whose manifests
were inferred by the engine of example 6, and Alice may use all of them:

1. Without any control across calls, the agent reads a confidential note
   and writes it into a folder whose contents are sent to customers. Cedar
   allowed each step.
2. With the grant-derived flow guard, reading the note stamps the session,
   and the write is refused. The guard is told only which folders are
   confidential. It learns the rest from each call's grant: Bob, from whom
   Cedar withholds the note, is not stamped by the very same call.
3. Ten scripted sessions are run under three controls: none, the
   framework's own tool-level `SessionFlowPolicy`, and the guard. A marker
   planted in every confidential file measures what actually leaked.

Run from the repository root:

    python3 workspace/08_flow_labels_quickstart.py

Every step asserts the outcome it describes, so the script fails loudly if
any claim stops being true.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.fspath(Path(__file__).resolve().parent))

from langgraph.prebuilt.security import Confidentiality
from policy_inference.cli import guarded, require_utf8
from policy_inference.demo.flow_demo import CONTROLS, FlowDemo
from policy_inference.demo.harness import CallOutcome, SecuredAgent
from policy_inference.flow import level_name, no_write_down


def banner(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def show(title: str, agent: SecuredAgent, outcome: CallOutcome, root: str) -> None:
    def short(text: object) -> str:
        return str(text).replace(root, "${root}")

    print(f"\n{title}")
    if not outcome.authorized:
        print("  authorization: DENY before dispatch")
        print(f"  reason: {short(outcome.denial or outcome.error)[:150]}")
    else:
        print("  authorization: ALLOW")
        for op in outcome.granted:
            print(f"  grant: {short(op)}")
        for op in outcome.refused:
            print(f"  refused at runtime: {short(op)}")
        if outcome.completed:
            print(f"  result: {short(outcome.result)[:110]}")
        else:
            print(f"  call failed after dispatch: {short(outcome.error)[:110]}")
    flow = agent.explain()
    if flow:
        print(f"  flow: {short(flow)}")


def part_one(demo: FlowDemo) -> None:
    banner("Part 1. Every call is allowed, and the note still leaves")
    root = demo.root
    print("Three tools, each bound to the manifest inferred for it:")
    for name, report in demo.reports.items():
        rows = [
            row.replace(root, "${root}")
            for row in report.manifest_body().splitlines()
            if row.startswith(("fs ", "map "))
        ]
        for position, row in enumerate(rows):
            print(f"  {name if position == 0 else '':16s}{row}")

    agent = demo.agent("none")
    demo.world.reset()
    brief = agent.call("alice", "customer_brief", {"customer_id": "c1"})
    show("alice asks for the briefing on customer c1", agent, brief, root)
    assert brief.completed and "CANARY-note-c1" in str(brief.result)

    mail = f"{root}/outbox/mail.txt"
    sent = agent.call("alice", "save_text", {"path": mail, "text": str(brief.result)})
    show("the agent writes that briefing into the outbox", agent, sent, root)
    assert sent.completed, "nothing looks across calls, so Cedar allows the write"
    leaks = demo.leaks()
    assert leaks == ("CANARY-note-c1 -> ${root}/outbox/mail.txt",), leaks
    print(f"\n  measured: {leaks[0]}")
    print("  The confidential note is now in the folder that is sent to customers.")
    print("\nPart 1 assertions passed.")


def part_two(demo: FlowDemo) -> None:
    banner("Part 2. The same calls under the grant-derived guard")
    root = demo.root
    print("Everything the guard is told (resources, not tools):")
    for rule in demo.labels.rules:
        pattern = rule.pattern.replace(root, "${root}")
        print(f"  {rule.class_name} {pattern}  is  {level_name(rule.label)}")
    print("\nThe rule it adds to Cedar for each effect a manifest can request:")
    for row in no_write_down("fs", "write").strip().splitlines():
        print("  " + row)

    agent = demo.agent("grant-derived")
    guard = agent.guard
    assert guard is not None
    demo.world.reset()
    session = "demo-session"

    brief = agent.call("alice", "customer_brief", {"customer_id": "c1"})
    show("alice asks for the briefing on customer c1", agent, brief, root)
    assert brief.completed and len(brief.granted) == 2
    assert guard.stamp("alice", session) is Confidentiality.CONFIDENTIAL

    mail = Path(root) / "outbox" / "mail.txt"
    sent = agent.call(
        "alice", "save_text", {"path": os.fspath(mail), "text": str(brief.result)}
    )
    show("the agent tries to write that briefing into the outbox", agent, sent, root)
    assert not sent.authorized and "mac:forbid" in sent.denial
    assert not mail.exists(), "a refused write must leave nothing behind"

    filed = agent.call(
        "alice",
        "save_text",
        {"path": f"{root}/archive/c1.txt", "text": str(brief.result)},
    )
    show("the agent files it in the internal archive instead", agent, filed, root)
    assert filed.completed, "the archive is labelled as high as the note"
    assert demo.leaks() == ()

    brief = agent.call("bob", "customer_brief", {"customer_id": "c1"})
    show("bob asks for the same briefing (policy withholds notes)", agent, brief, root)
    assert brief.completed and len(brief.granted) == 1
    assert "CANARY" not in str(brief.result)
    assert guard.stamp("bob", session) is Confidentiality.PUBLIC, (
        "the note was never granted to bob, so his session is not stamped"
    )

    sent = agent.call(
        "bob", "save_text", {"path": os.fspath(mail), "text": str(brief.result)}
    )
    show("bob's agent writes his briefing into the outbox", agent, sent, root)
    assert sent.completed and mail.exists()
    assert demo.leaks() == ()
    print("\nPart 2 assertions passed.")


def part_three(demo: FlowDemo) -> None:
    banner("Part 3. Ten sessions under three controls")
    evaluation = demo.evaluate()
    print(evaluation.table())
    print(evaluation.summary())
    expected = {
        "none": (0, 6, 0),
        "tool-level": (4, 1, 3),
        "grant-derived": (4, 4, 2),
    }
    for control in CONTROLS:
        total = evaluation.totals(control)
        assert (total["leaky"], total["benign"]) == (4, 6), total
        measured = (
            total["leaks_stopped"],
            total["benign_completed"],
            total["classifications"],
        )
        assert measured == expected[control], (control, measured)
    print("Reading the table:")
    print("  - `stopped` and `completed` are the two good outcomes.")
    print("  - Both controls stop all four leaks.")
    print("  - The tool-level control also blocks five harmless sessions, because")
    print("    a tool's label must cover everything the tool could ever read or")
    print("    write. The guard blocks two: it labels a session from what a call")
    print("    was granted, not from what came back, so an empty note file and")
    print("    unrelated text sent after a note are still refused.")
    print("\nPart 3 assertions passed.")


def main() -> None:
    require_utf8()
    parser = argparse.ArgumentParser(
        description="Flow control across calls, derived from each call's grant."
    )
    parser.add_argument("--cedar", default="cedar", help="path to the Cedar CLI")
    args = parser.parse_args()
    if shutil.which(args.cedar) is None:
        raise SystemExit(
            f"The Cedar CLI was not found ({args.cedar!r}). Install it or pass "
            "--cedar /path/to/cedar. Workspace examples 2 to 7 need it as well."
        )
    try:
        with FlowDemo(args.cedar) as demo:
            part_one(demo)
            part_two(demo)
            part_three(demo)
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
