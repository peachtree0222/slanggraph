"""What the engine's shortcuts save, and what each inference stage costs and finds.

Four experiments, each printed as a table:

A. Snapshots, reset alone. A directory of N files of 4 KiB is reset after a
   run that changed one file: by replaying the specification, and by
   rewinding from the in-memory image. Reported per reset: median time, bytes
   written, bytes read, and the resident memory the environment added.
B. Snapshots and reuse, whole inference. `customer_brief` is inferred over a
   directory of N customer records, with rewinding on or off and with the
   reuse of identical runs on or off. Reported: experiments, executions,
   time, and bytes written.
C. Stages. The thirteen demo tools are inferred with the optional stages
   switched on one after another. Reported per stage: experiments and time
   added, and what the stage found.
D. Exploration. For tools of k tolerated or required reads, the number of
   runs the exploration makes against the number of subsets.

Run from the repository root:

    uv run --project libs/prebuilt python workspace/policy_inference/measurements/measure_efficiency.py
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "workspace"))
sys.path.insert(0, str(REPOSITORY / "workspace" / "policy_inference" / "tests"))

from policy_inference import (  # noqa: E402
    DirectoryEnvironment,
    Example,
    InferenceOptions,
    Runner,
    ToolCase,
    infer,
)
from policy_inference.demo import cases as demo_cases  # noqa: E402
from policy_inference.demo.fallback_cases import FALLBACK_CASES  # noqa: E402
from policy_inference.environment import snapshot_rewind  # noqa: E402
from policy_inference.manifest_tools import abstract  # noqa: E402

FILE_SIZE = 4096


def process_io() -> tuple[int, int]:
    """Bytes this process has passed to read and write system calls."""
    fields = dict(
        line.split(": ") for line in Path("/proc/self/io").read_text().splitlines()
    )
    return int(fields["rchar"]), int(fields["wchar"])


def resident_kib() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    return 0


# --------------------------------------------------------------------------
# A. Reset alone
# --------------------------------------------------------------------------


def reset_alone(count: int, rewind: bool, repeats: int) -> dict[str, float]:
    """Measured in a process of its own, so that memory can be attributed."""
    before = resident_kib()
    files: dict[str, str | bytes] = {
        f"data/f{index:05d}.bin": b"x" * FILE_SIZE for index in range(count)
    }
    files["ledger.txt"] = ""
    environment = DirectoryEnvironment(files, rewind=rewind)
    try:
        ledger = Path(environment.bindings["root"]) / "ledger.txt"
        samples = []
        read0, written0 = process_io()
        for _ in range(repeats):
            ledger.write_text("a1 10\n")  # what one run leaves behind
            started = time.perf_counter()
            environment.reset()
            samples.append(time.perf_counter() - started)
            assert ledger.read_text() == ""
        read1, written1 = process_io()
        return {
            "ms": statistics.median(samples) * 1000,
            "written": (written1 - written0) / repeats,
            "read": (read1 - read0) / repeats,
            "memory_kib": resident_kib() - before,
        }
    finally:
        environment.close()


def part_a() -> None:
    print("A. Reset after a run that changed one file (4 KiB files)")
    print(
        f"{'files':>6}  {'replay ms':>9}  {'rewind ms':>9}  {'speed-up':>8}  "
        f"{'replay written':>14}  {'rewind written':>14}  {'image MiB':>9}"
    )
    for count in (10, 100, 1000, 10000):
        repeats = 60 if count <= 1000 else 12
        rows = {}
        for rewind in (False, True):
            done = subprocess.run(
                [sys.executable, __file__, "--reset", str(count), str(int(rewind)),
                 str(repeats)],
                capture_output=True, text=True, check=True,
            )
            rows[rewind] = json.loads(done.stdout.strip().splitlines()[-1])
        replay, rewound = rows[False], rows[True]
        extra = (rewound["memory_kib"] - replay["memory_kib"]) / 1024
        print(
            f"{count:>6}  {replay['ms']:>9.2f}  {rewound['ms']:>9.3f}  "
            f"{replay['ms'] / rewound['ms']:>7.0f}x  "
            f"{replay['written'] / 1024:>10.0f} KiB  {rewound['written']:>10.0f} B    "
            f"{extra:>9.1f}"
        )


# --------------------------------------------------------------------------
# B. Whole inference over a growing directory
# --------------------------------------------------------------------------


def scaled_brief(records: int) -> ToolCase:
    """`customer_brief` over a directory with `records` customer files."""

    def environment() -> DirectoryEnvironment:
        files = {
            f"customers/c{index}.json": json.dumps(
                {"name": f"Customer {index}", "tier": "silver", "pad": "p" * 160}
            )
            for index in range(1, records + 1)
        }
        files["notes/c1.txt"] = "Prefers email.\n"
        files["notes/c2.txt"] = "Renewal due in March.\n"
        files["metrics/usage.log"] = ""
        return DirectoryEnvironment(files)

    return ToolCase(
        name="customer_brief",
        environment=environment,
        build=demo_cases.build_customer_brief,
        examples=[
            Example("c1", {"customer_id": "c1"}),
            Example("c2", {"customer_id": "c2"}),
            Example("c3-no-notes", {"customer_id": "c3"}),
        ],
    )


def infer_once(case: ToolCase, snapshots: bool, reuse: bool) -> dict[str, float]:
    with snapshot_rewind(snapshots):
        runner = Runner(case)
        try:
            _, written0 = process_io()
            started = time.perf_counter()
            report = infer(
                case,
                runner=runner,
                options=InferenceOptions(reuse_identical_runs=reuse),
            )
            seconds = time.perf_counter() - started
            _, written1 = process_io()
            return {
                "runs": report.runs,
                "executed": report.runs - report.reused_runs,
                "seconds": seconds,
                "written": written1 - written0,
                "manifest": abstract(report.manifest_body(), report.bindings),
            }
        finally:
            runner.close()


def part_b() -> None:
    print("\nB. Inference of customer_brief over a growing directory")
    print(
        f"{'records':>7}  {'snapshots':>9}  {'reuse':>5}  {'experiments':>11}  "
        f"{'executed':>8}  {'seconds':>8}  {'written MiB':>11}"
    )
    for records in (3, 1000, 5000):
        manifests = set()
        for snapshots in (False, True):
            for reuse in (False, True):
                row = infer_once(scaled_brief(records), snapshots, reuse)
                manifests.add(row["manifest"])
                print(
                    f"{records:>7}  {'on' if snapshots else 'off':>9}  "
                    f"{'on' if reuse else 'off':>5}  {row['runs']:>11}  "
                    f"{row['executed']:>8}  {row['seconds']:>8.2f}  "
                    f"{row['written'] / (1 << 20):>11.1f}"
                )
        assert len(manifests) == 1, "the shortcuts must not change the manifest"

    print("\n   The thirteen demo tools together")
    print(f"{'snapshots':>12}  {'reuse':>5}  {'experiments':>11}  {'executed':>8}  "
          f"{'seconds':>8}  {'written MiB':>11}")
    for snapshots in (False, True):
        for reuse in (False, True):
            best: dict[str, float] | None = None
            for _ in range(3):
                total = {"runs": 0, "executed": 0, "seconds": 0.0, "written": 0}
                for make in all_cases():
                    row = infer_once(make(), snapshots, reuse)
                    for key in total:
                        total[key] += row[key]
                if best is None or total["seconds"] < best["seconds"]:
                    best = total
            assert best is not None
            print(
                f"{'on' if snapshots else 'off':>12}  {'on' if reuse else 'off':>5}  "
                f"{best['runs']:>11}  {best['executed']:>8}  {best['seconds']:>8.2f}  "
                f"{best['written'] / (1 << 20):>11.1f}"
            )


def all_cases() -> list:
    return [case.make for case in FALLBACK_CASES] + list(demo_cases.CASES.values())


# --------------------------------------------------------------------------
# C. What each optional stage costs and finds
# --------------------------------------------------------------------------

STAGES = (
    ("refusal and attribution", InferenceOptions(
        synthesize_inputs=False, check_fidelity=False, explore_authority=False)),
    ("+ synthesized calls", InferenceOptions(
        check_fidelity=False, explore_authority=False)),
    ("+ hostile variants", InferenceOptions(explore_authority=False)),
    ("+ reduced authority", InferenceOptions()),
)


def part_c() -> None:
    print("\nC. Stages switched on one after another, thirteen tools")
    print(
        f"{'stage':26}  {'experiments':>11}  {'executed':>8}  {'ms':>6}  "
        f"{'need':>4}  {'want':>4}  {'removed':>7}  {'escapes':>7}  {'guards':>6}  "
        f"{'grants checked':>14}"
    )
    for label, options in STAGES:
        best_ms = None
        totals: dict[str, int] = {}
        for _ in range(3):
            totals = {key: 0 for key in (
                "runs", "executed", "need", "want", "removed", "escapes", "guards",
                "grants")}
            started = time.perf_counter()
            for make in all_cases():
                case = make()
                runner = Runner(case)
                try:
                    report = infer(case, runner=runner, options=options)
                finally:
                    runner.close()
                counts = report.counts()
                totals["runs"] += report.runs
                totals["executed"] += report.runs - report.reused_runs
                totals["need"] += counts["need"]
                totals["want"] += counts["want"]
                totals["removed"] += counts["dropped"]
                totals["escapes"] += counts["escapes"]
                totals["guards"] += len({guard.op for guard in report.guards})
                totals["grants"] += sum(check.grants for check in report.grant_checks)
            elapsed = (time.perf_counter() - started) * 1000
            best_ms = elapsed if best_ms is None else min(best_ms, elapsed)
        print(
            f"{label:26}  {totals['runs']:>11}  {totals['executed']:>8}  "
            f"{best_ms:>6.0f}  {totals['need']:>4}  {totals['want']:>4}  "
            f"{totals['removed']:>7}  {totals['escapes']:>7}  {totals['guards']:>6}  "
            f"{totals['grants']:>14}"
        )


# --------------------------------------------------------------------------
# D. Exploration against the number of subsets
# --------------------------------------------------------------------------


def part_d() -> None:
    import test_authority as generated  # noqa: PLC0415

    shapes = {
        "every read required": lambda index: "raise",
        "alternating": lambda index: "skip" if index % 2 else "raise",
        "every read tolerated": lambda index: "skip",
    }
    print("\nD. Runs of the exploration for one call, against all subsets")
    print(f"{'reads':>5}  {'subsets':>7}  " + "  ".join(f"{name:>20}" for name in shapes))
    for count in (2, 4, 6, 8, 10):
        row = []
        for handler in shapes.values():
            plan = [("read", index, handler(index)) for index in range(count)]
            case = ToolCase(
                name="planned",
                environment=lambda count=count: DirectoryEnvironment(
                    {f"f{index}.txt": str(index) for index in range(count)}
                ),
                build=generated.planned_tool(plan),
                examples=[Example("a", {"value": "a"}), Example("b", {"value": "b"})],
            )
            report = infer(
                case,
                options=InferenceOptions(
                    check_fidelity=False, max_authority_runs=1 << 12
                ),
            )
            explored = {item.explored for item in report.authority}
            assert len(explored) == 1 and all(i.exhaustive for i in report.authority)
            row.append(explored.pop())
        print(f"{count:>5}  {2**count:>7}  " + "  ".join(f"{value:>20}" for value in row))


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--reset":
        count, rewind, repeats = (int(value) for value in sys.argv[2:5])
        print(json.dumps(reset_alone(count, bool(rewind), repeats)))
        return
    wanted = sys.argv[1] if len(sys.argv) > 1 else "abcd"
    for letter, part in (("a", part_a), ("b", part_b), ("c", part_c), ("d", part_d)):
        if letter in wanted:
            part()


if __name__ == "__main__":
    main()
