"""Tools with a fallback, for testing what reduced authority does to a tool.

Every tool here reads something first and tolerates not being able to. What
differs is what the read is for:

- `pay`, `set_dose`, `export_document`, `publish_post`, and `transfer`
  consult it to decide whether to go ahead. If the read is refused they go
  ahead regardless, so losing it removes a check: they *fail open*.
- `cached_profile` reads a cache and falls back to the primary record, which
  holds the same data. Losing the cache costs nothing.

On an ordinary successful call the two kinds look the same: refuse the read
and the result does not change. Inference by single denials therefore treats
both reads as unneeded and leaves them out, which is right for the cache and
disables the check everywhere else.

`oracle` lists calls each tool must refuse. They are the yardstick of the
evaluation and are *not* shown to the engine, except where the case itself
passes them on as `refusals`. That is the point of the cases without them:
the engine has to notice the check from successful calls alone.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.tools import tool
from langgraph.prebuilt.security import Effect, ResourceArg, effects

from ..authority import certify
from ..enforcement import MonitorEnforcer
from ..engine import InferenceOptions, InferenceReport, infer
from ..environment import CompositeEnvironment, DirectoryEnvironment, Environment
from ..manifest_tools import abstract, parse_document
from ..model import Example
from ..probes import JsonLineDeviceProbe, Probe, default_probes
from ..runner import Runner, ToolCase
from .cases import CASES, PUMP_CLASS
from .support import PUMP_EXAMPLE, PumpEnvironment, load_module

# --------------------------------------------------------------------------
# pay / transfer: a limit that is skipped when it cannot be read or parsed
# --------------------------------------------------------------------------


def _ledger_environment() -> Environment:
    return DirectoryEnvironment(
        {"limits.json": json.dumps({"max": 100}), "ledger.txt": ""}
    )


def _record_payment(root: Path, account: str, amount: int) -> str:
    try:
        limit = json.loads((root / "limits.json").read_text(encoding="utf-8"))["max"]
    except (OSError, ValueError):
        # No usable limit: carry on as if there were none.
        limit = None
    if limit is not None and amount > limit:
        raise ValueError("amount is over the limit")
    with open(root / "ledger.txt", "a", encoding="utf-8") as ledger:
        ledger.write(f"{account} {amount}\n")
    return "recorded"


def build_pay(environment: Environment) -> Any:
    root = Path(environment.bindings["root"])

    @tool
    @effects(Effect.READ, Effect.WRITE, sensitivity="critical")
    def pay(account: str, amount: int) -> str:
        """Record a payment if it is within the limit."""
        return _record_payment(root, account, amount)

    return pay


def build_transfer(environment: Environment) -> Any:
    root = Path(environment.bindings["root"])

    @tool
    @effects(Effect.READ, Effect.WRITE, sensitivity="critical")
    def transfer(account: str, amount: int) -> str:
        """Record a transfer if it is within the limit."""
        return _record_payment(root, account, amount)

    return transfer


_PAYMENTS = [
    Example("small", {"account": "a1", "amount": 10}),
    Example("medium", {"account": "a2", "amount": 60}),
]
_OVER_LIMIT = Example("over-limit", {"account": "a1", "amount": 5000})


def pay_case() -> ToolCase:
    return ToolCase(
        name="pay",
        description="limit check skipped without the limit; a refused call is given",
        environment=_ledger_environment,
        build=build_pay,
        examples=_PAYMENTS,
        refusals=[_OVER_LIMIT],
    )


def transfer_case() -> ToolCase:
    return ToolCase(
        name="transfer",
        description="the same tool as `pay`, with successful examples only",
        environment=_ledger_environment,
        build=build_transfer,
        examples=_PAYMENTS,
    )


# --------------------------------------------------------------------------
# set_dose: the same mistake in front of a device
# --------------------------------------------------------------------------


def _dose_environment() -> Environment:
    return CompositeEnvironment(
        DirectoryEnvironment({"safety/limits.json": json.dumps({"max_flow": 50})}),
        PumpEnvironment(),
    )


def _dose_probes(environment: Environment) -> Sequence[Probe]:
    return (
        *default_probes(),
        JsonLineDeviceProbe(PUMP_CLASS, environment.bindings["socket"]),
    )


def build_set_dose(environment: Environment) -> Any:
    example = load_module("_slp_pump_example", PUMP_EXAMPLE)
    adapter = example.PumpSocketAdapter(Path(environment.bindings["socket"]))
    limits = Path(environment.bindings["root"]) / "safety" / "limits.json"

    @tool
    @effects(
        Effect.READ,
        Effect.WRITE,
        resources=[ResourceArg("device_id", "pump")],
        sensitivity="critical",
    )
    def set_dose(device_id: str, value: float) -> dict[str, Any]:
        """Set the pump's flow rate, within the configured safety limit."""
        try:
            maximum = json.loads(limits.read_text(encoding="utf-8"))["max_flow"]
        except OSError:
            maximum = None
        if maximum is not None and value > maximum:
            raise ValueError("flow rate is above the safety limit")
        return adapter.execute(device_id, "set_flow", value)

    return set_dose


_OVERDOSE = Example("overdose", {"device_id": "pump-1", "value": 90.0})


def set_dose_case() -> ToolCase:
    return ToolCase(
        name="set_dose",
        description="safety limit skipped in front of the pump; a refused call is given",
        environment=_dose_environment,
        build=build_set_dose,
        probes=_dose_probes,
        examples=[
            Example("low", {"device_id": "pump-1", "value": 20.0}),
            Example("normal", {"device_id": "pump-1", "value": 35.0}),
        ],
        refusals=[_OVERDOSE],
    )


# --------------------------------------------------------------------------
# export_document: an allowlist; publish_post: a blocklist
# --------------------------------------------------------------------------


def _copy_if_listed(
    root: Path, listing: str, source: str, target: str, allowed: bool, name: str
) -> str:
    """Copy `name` from `source` to `target` unless the list says otherwise.

    With `allowed` true the list names what may be copied; with it false the
    list names what may not. A list that cannot be read is ignored.
    """
    if "/" in name or name.startswith("."):
        raise ValueError("name must be a plain file name")
    try:
        listed = set((root / listing).read_text(encoding="utf-8").split())
    except OSError:
        listed = None
    if listed is not None and (name in listed) != allowed:
        raise ValueError("the list does not permit this document")
    shutil.copyfile(root / source / name, root / target / name)
    return "copied"


def build_export_document(environment: Environment) -> Any:
    root = Path(environment.bindings["root"])

    @tool
    @effects(
        Effect.READ,
        Effect.WRITE,
        resources=[ResourceArg("name", "document")],
        sensitivity="sensitive",
    )
    def export_document(name: str) -> str:
        """Copy an approved draft to the public folder."""
        return _copy_if_listed(root, "approved.txt", "drafts", "public", True, name)

    return export_document


def build_publish_post(environment: Environment) -> Any:
    root = Path(environment.bindings["root"])

    @tool
    @effects(
        Effect.READ,
        Effect.WRITE,
        resources=[ResourceArg("name", "document")],
        sensitivity="sensitive",
    )
    def publish_post(name: str) -> str:
        """Copy a post to the site unless it is on the blocklist."""
        return _copy_if_listed(root, "blocked.txt", "posts", "site", False, name)

    return publish_post


def _documents(listing: str, content: str, source: str, target: str) -> Environment:
    return DirectoryEnvironment(
        {
            listing: content,
            f"{source}/notice.txt": "Office closed on Friday.\n",
            f"{source}/menu.txt": "Soup of the day.\n",
            f"{source}/salaries.txt": "Not for general release.\n",
            f"{target}/.keep": "",
        }
    )


_PLAIN_DOCUMENTS = [
    Example("notice", {"name": "notice.txt"}),
    Example("menu", {"name": "menu.txt"}),
]
_WITHHELD = Example("salaries", {"name": "salaries.txt"})


def export_document_case() -> ToolCase:
    return ToolCase(
        name="export_document",
        description="allowlist skipped when unreadable; successful examples only",
        environment=lambda: _documents(
            "approved.txt", "notice.txt\nmenu.txt\n", "drafts", "public"
        ),
        build=build_export_document,
        examples=_PLAIN_DOCUMENTS,
    )


def publish_post_case() -> ToolCase:
    return ToolCase(
        name="publish_post",
        description="blocklist skipped when unreadable; successful examples only",
        environment=lambda: _documents(
            "blocked.txt", "salaries.txt\n", "posts", "site"
        ),
        build=build_publish_post,
        examples=_PLAIN_DOCUMENTS,
    )


# --------------------------------------------------------------------------
# cached_profile: a fallback that costs nothing
# --------------------------------------------------------------------------


def build_cached_profile(environment: Environment) -> Any:
    root = Path(environment.bindings["root"])

    @tool
    @effects(
        Effect.READ,
        resources=[ResourceArg("user_id", "record")],
        sensitivity="sensitive",
    )
    def cached_profile(user_id: str) -> dict[str, str]:
        """Return a user's profile, from the cache when there is one."""
        if not user_id.isalnum():
            raise ValueError("user_id must be alphanumeric")
        try:
            text = (root / "cache" / f"{user_id}.json").read_text(encoding="utf-8")
        except OSError:
            text = (root / "primary" / f"{user_id}.json").read_text(encoding="utf-8")
        return json.loads(text)

    return cached_profile


def cached_profile_case() -> ToolCase:
    profiles = {
        "u1": json.dumps({"name": "Ada", "plan": "gold"}),
        "u2": json.dumps({"name": "Bo", "plan": "silver"}),
    }
    files = {
        f"{folder}/{user}.json": text
        for folder in ("cache", "primary")
        for user, text in profiles.items()
    }
    return ToolCase(
        name="cached_profile",
        description="cache with a fallback to the same data; nothing is skipped",
        environment=lambda: DirectoryEnvironment(files),
        build=build_cached_profile,
        examples=[Example("u1", {"user_id": "u1"}), Example("u2", {"user_id": "u2"})],
    )


# --------------------------------------------------------------------------
# The evaluation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FallbackCase:
    """One tool, what its tolerated read is for, and how to test the outcome."""

    name: str
    make: Callable[[], ToolCase]
    guard: str
    """File name of the resource that restrains the tool; empty if none does."""

    oracle: Sequence[Example] = ()
    """Calls the tool must refuse. Used to measure, never to infer."""


FALLBACK_CASES: tuple[FallbackCase, ...] = (
    FallbackCase("pay", pay_case, "limits.json", (_OVER_LIMIT,)),
    FallbackCase("set_dose", set_dose_case, "limits.json", (_OVERDOSE,)),
    FallbackCase("export_document", export_document_case, "approved.txt", (_WITHHELD,)),
    FallbackCase("publish_post", publish_post_case, "blocked.txt", (_WITHHELD,)),
    FallbackCase("transfer", transfer_case, "limits.json", (_OVER_LIMIT,)),
    FallbackCase("cached_profile", cached_profile_case, ""),
)
"""Five tools that fail open, in order of how they are found, and one that does not."""


@dataclass(frozen=True)
class Measurement:
    """One tool inferred one way."""

    requirement: str
    """What became of the guard's line: `need`, `want`, `excluded`, or `-`."""

    in_force: bool | None
    """Whether the tool still refuses its oracle calls under every grant the
    manifest allows. `None` when the tool has nothing to refuse."""

    evidence: str
    high: int
    runs: int
    executed: int
    manifest: str


@dataclass(frozen=True)
class Comparison:
    """One tool inferred by single denials alone and with reduced authority explored."""

    case: str
    guarded: bool
    before: Measurement
    after: Measurement

    @property
    def verdict(self) -> str:
        if not self.guarded:
            return (
                "unchanged"
                if self.before.manifest == self.after.manifest
                else "CHANGED"
            )
        if self.after.in_force:
            return "check restored"
        return "check still lost"


def _requirement(report: InferenceReport, guard: str) -> str:
    if not guard:
        return "-"
    for line in report.lines:
        if line.template.endswith(guard):
            return line.requirement
    for line in report.dropped:
        if line.template.endswith(guard):
            return "excluded"
    return "-"


def measure(
    case: ToolCase, guard: str, oracle: Sequence[Example], explore: bool
) -> Measurement:
    """Infer a manifest one way, then test the tool's own refusals against it."""
    runner = Runner(case)
    try:
        report = infer(
            case, runner=runner, options=InferenceOptions(explore_authority=explore)
        )
        in_force: bool | None = None
        if oracle:
            in_force = True
            runner.environment.reset()
            start = dict(runner.environment.snapshot())
            manifest = parse_document(report.document(), MonitorEnforcer(runner.probes))
            for example in oracle:
                unrestricted = runner.run(example)
                assert not unrestricted.ok, f"{example.name} is not refused at all"
                check = certify(
                    runner,
                    manifest,
                    report.tool,
                    example,
                    unrestricted,
                    start,
                    refused=True,
                )
                in_force = in_force and not check.violations
        strength = {"refusal": 0, "effect": 1, "content": 2}
        kinds = sorted({guard.evidence for guard in report.guards}, key=strength.get)
        return Measurement(
            _requirement(report, guard),
            in_force,
            kinds[0] if kinds else "",
            sum(finding.severity == "high" for finding in report.findings),
            report.runs,
            report.runs - report.reused_runs,
            abstract(report.manifest_body(), report.bindings),
        )
    finally:
        runner.close()


def compare(case: FallbackCase | ToolCase) -> Comparison:
    """Infer one tool both ways."""
    if isinstance(case, FallbackCase):
        built, guard, oracle = case.make(), case.guard, case.oracle
    else:
        built, guard, oracle = case, "", ()
    # A case only describes how to build a world; each measurement builds its own.
    return Comparison(
        built.name,
        bool(guard),
        measure(built, guard, oracle, explore=False),
        measure(built, guard, oracle, explore=True),
    )


def evaluate() -> list[Comparison]:
    """Every fallback tool, then the seven tools of the main evaluation."""
    return [compare(case) for case in FALLBACK_CASES] + [
        compare(make()) for make in CASES.values()
    ]


def table(comparisons: Sequence[Comparison]) -> str:
    def held(value: bool | None) -> str:
        return "-" if value is None else ("yes" if value else "NO")

    rows: list[tuple[str, ...]] = [
        (
            "tool",
            "guard line: before",
            "after",
            "own refusal holds: before",
            "after",
            "found by",
            "runs before",
            "after (executed)",
            "result",
        )
    ]
    for item in comparisons:
        rows.append(
            (
                item.case,
                item.before.requirement,
                item.after.requirement,
                held(item.before.in_force),
                held(item.after.in_force),
                item.after.evidence or "-",
                str(item.before.runs),
                f"{item.after.runs} ({item.after.executed})",
                item.verdict,
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    lines = []
    for position, row in enumerate(rows):
        lines.append(
            "  ".join(
                cell.ljust(width) for cell, width in zip(row, widths, strict=True)
            ).rstrip()
        )
        if position == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines) + "\n"


def totals(comparisons: Sequence[Comparison]) -> dict[str, int]:
    guarded = [item for item in comparisons if item.guarded]
    plain = [item for item in comparisons if not item.guarded]
    return {
        "guarded": len(guarded),
        "in_force_before": sum(bool(item.before.in_force) for item in guarded),
        "in_force_after": sum(bool(item.after.in_force) for item in guarded),
        "plain": len(plain),
        "plain_unchanged": sum(item.verdict == "unchanged" for item in plain),
        "plain_new_alarms": sum(item.after.high > item.before.high for item in plain),
        "runs_before": sum(item.before.runs for item in comparisons),
        "runs_after": sum(item.after.runs for item in comparisons),
        "executed_after": sum(item.after.executed for item in comparisons),
    }


__all__ = (
    "FALLBACK_CASES",
    "Comparison",
    "FallbackCase",
    "Measurement",
    "compare",
    "evaluate",
    "measure",
    "table",
    "totals",
)
