"""Snapshots: rewinding an environment and reusing an identical run.

Both are shortcuts, so each test here asks the same question in a different
way: is the shortcut indistinguishable from doing the work?
"""

from __future__ import annotations

import os
import random
import shutil
import sqlite3
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from langchain_core.tools import tool
from policy_inference import (
    DirectoryEnvironment,
    Example,
    InferenceOptions,
    Mode,
    ResourceOp,
    Runner,
    ToolCase,
    infer,
)
from policy_inference.cli import measure_snapshots, snapshot_table
from policy_inference.demo.cases import CASES
from policy_inference.demo.support import BankEnvironment
from policy_inference.environment import (
    CompositeEnvironment,
    Environment,
    TreeImage,
    fingerprint_of,
    snapshot_rewind,
    tree_fingerprint,
)
from policy_inference.report import comparable_evidence

FILES = {
    "docs/a.txt": "alpha\n",
    "docs/b.txt": "beta\n",
    "docs/deep/c.txt": "gamma\n",
    "data/blob.bin": bytes(range(256)) * 8,
    "logs/usage.log": "",
    "top.txt": "top\n",
}
# Relative targets, so two environments in different directories hold equal trees.
SYMLINKS = {"docs/link-to-b": "b.txt", "dangling": "nowhere"}


def make(**options: Any) -> DirectoryEnvironment:
    return DirectoryEnvironment(FILES, symlinks=SYMLINKS, **options)


def listing(base: Path) -> dict[str, list[str]]:
    """The order in which every directory lists its entries."""
    return {
        os.path.relpath(current, base): os.listdir(current)
        for current, _, _ in os.walk(base)
    }


def modes(base: Path) -> dict[str, int]:
    found = {}
    for current, directories, names in os.walk(base):
        for name in (*directories, *names):
            path = os.path.join(current, name)
            found[os.path.relpath(path, base)] = stat.S_IMODE(os.lstat(path).st_mode)
    return found


# --------------------------------------------------------------------------
# Rewinding
# --------------------------------------------------------------------------


def test_a_rewound_tree_equals_a_freshly_built_one() -> None:
    rewinding, rebuilding = make(), make(rewind=False)
    try:
        assert rewinding.resets.built == 1 and rebuilding.resets.built == 1
        for environment in (rewinding, rebuilding):
            (environment.root / "docs" / "a.txt").write_text("changed")
            (environment.root / "extra.txt").write_text("extra")
            environment.reset()
        assert tree_fingerprint(rewinding.base) == tree_fingerprint(rebuilding.base)
        assert rewinding.resets.repaired == 1 and rewinding.resets.built == 1
        assert rebuilding.resets.built == 2 and rebuilding.resets.repaired == 0

        def relative(environment: DirectoryEnvironment) -> dict[str, str]:
            return {
                os.path.relpath(selector, environment.base): digest.replace(
                    os.fspath(environment.base), ""
                )
                for (_, selector), digest in environment.snapshot().items()
            }

        assert relative(rewinding) == relative(rebuilding)
    finally:
        rewinding.close()
        rebuilding.close()


def test_snapshot_rewind_switch_chooses_the_way_environments_reset() -> None:
    with snapshot_rewind(False):
        plain = make()
    default = make()
    try:
        plain.reset()
        default.reset()
        assert plain.resets.built == 2 and plain.resets.total == 2
        assert default.resets.built == 1 and default.resets.repaired == 1
    finally:
        plain.close()
        default.close()


Mutation = Callable[[DirectoryEnvironment, random.Random, Path], str]


def _files(environment: DirectoryEnvironment) -> list[Path]:
    return sorted(
        path
        for path in environment.base.rglob("*")
        if path.is_file() and not path.is_symlink()
    )


def _directories(environment: DirectoryEnvironment) -> list[Path]:
    return sorted(
        path
        for path in environment.base.rglob("*")
        if path.is_dir() and not path.is_symlink()
    )


def _rewrite(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    target = rng.choice(_files(environment))
    target.write_bytes(os.urandom(rng.choice([0, 1, 6, 4096])))
    return "content"


def _same_size(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    target = rng.choice(_files(environment))
    size = target.stat().st_size
    target.write_bytes(b"\xff" * size)
    return "content"


def _append(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    with open(rng.choice(_files(environment)), "ab") as handle:
        handle.write(b"appended\n")
    return "content"


def _chmod_file(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    rng.choice(_files(environment)).chmod(rng.choice([0o000, 0o400, 0o600, 0o777]))
    return "content"


def _chmod_directory(
    environment: DirectoryEnvironment, rng: random.Random, _: Path
) -> str:
    rng.choice(_directories(environment)).chmod(rng.choice([0o000, 0o500, 0o777]))
    return "content"


def _extra_file(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    parent = rng.choice([environment.base, *_directories(environment)])
    (parent / f"extra-{rng.randrange(1000)}.txt").write_text("extra")
    return "content"


def _extra_tree(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    parent = rng.choice(_directories(environment))
    nested = parent / f"made-{rng.randrange(1000)}" / "inner"
    nested.mkdir(parents=True, exist_ok=True)
    (nested / "file").write_text("x")
    (nested / "unlistable").mkdir(exist_ok=True)
    (nested / "unlistable").chmod(0o000)
    return "content"


def _extra_link(
    environment: DirectoryEnvironment, rng: random.Random, host: Path
) -> str:
    link = rng.choice(_directories(environment)) / f"link-{rng.randrange(1000)}"
    if not link.is_symlink():
        link.symlink_to(rng.choice([host, host.parent, Path("missing")]))
    return "content"


def _delete_file(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    rng.choice(_files(environment)).unlink()
    return "structure"


def _delete_tree(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    shutil.rmtree(environment.root / rng.choice(["docs", "data", "logs"]))
    return "structure"


def _recreate(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    """Delete a file and create it again under the same name.

    Whether this is repaired or rewritten depends on the filesystem: if the
    new file gets the old inode number and the old place in the listing, it
    cannot be told apart from the original and is repaired in place.
    """
    target = rng.choice(_files(environment))
    content = target.read_bytes()
    target.unlink()
    target.write_bytes(content + b"again")
    return "either"


def _replace_atomically(
    environment: DirectoryEnvironment, rng: random.Random, _: Path
) -> str:
    target = rng.choice(_files(environment))
    staged = target.with_name(target.name + ".tmp")
    staged.write_text("replaced")
    os.replace(staged, target)
    return "structure"


def _file_becomes_link(
    environment: DirectoryEnvironment, rng: random.Random, host: Path
) -> str:
    target = rng.choice(_files(environment))
    target.unlink()
    target.symlink_to(host)
    return "structure"


def _file_becomes_directory(
    environment: DirectoryEnvironment, rng: random.Random, _: Path
) -> str:
    target = rng.choice(_files(environment))
    target.unlink()
    target.mkdir()
    (target / "inside").write_text("x")
    return "structure"


def _directory_becomes_link(
    environment: DirectoryEnvironment, rng: random.Random, host: Path
) -> str:
    target = environment.root / rng.choice(["docs", "data", "logs"])
    shutil.rmtree(target)
    target.symlink_to(host.parent)
    return "structure"


def _retarget_link(
    environment: DirectoryEnvironment, rng: random.Random, host: Path
) -> str:
    link = environment.root / "docs" / "link-to-b"
    link.unlink()
    link.symlink_to(host)
    return "structure"


def _rename(environment: DirectoryEnvironment, rng: random.Random, _: Path) -> str:
    target = rng.choice(_files(environment))
    target.rename(target.with_name("renamed-" + target.name))
    return "structure"


def _hard_link_host_file_in(
    environment: DirectoryEnvironment, rng: random.Random, host: Path
) -> str:
    """Put a file that lives outside the tree where an image file belongs."""
    target = rng.choice(_files(environment))
    target.unlink()
    os.link(host, target)
    return "structure"


def _hard_link_out(
    environment: DirectoryEnvironment, rng: random.Random, host: Path
) -> str:
    """Give a file of the tree a second name outside it, then change it."""
    target = rng.choice(_files(environment))
    outside = host.with_name(f"alias-{rng.randrange(10_000)}")
    if not outside.exists():
        os.link(target, outside)
    target.write_text("changed through the tree")
    return "structure"


CONTENT_MUTATIONS: tuple[Mutation, ...] = (
    _rewrite,
    _same_size,
    _append,
    _chmod_file,
    _chmod_directory,
    _extra_file,
    _extra_tree,
    _extra_link,
)
STRUCTURE_MUTATIONS: tuple[Mutation, ...] = (
    _delete_file,
    _delete_tree,
    _replace_atomically,
    _file_becomes_link,
    _file_becomes_directory,
    _directory_becomes_link,
    _retarget_link,
    _rename,
    _hard_link_host_file_in,
    _hard_link_out,
)


@pytest.fixture
def host_file(tmp_path: Path) -> Path:
    """A file outside every environment, standing for the rest of the host."""
    directory = tmp_path / "host"
    directory.mkdir()
    (directory / "neighbor.txt").write_text("NEIGHBOR")
    path = directory / "precious.txt"
    path.write_text("HOST-FILE-MUST-NOT-CHANGE")
    return path


def outside_world(host_file: Path) -> dict[str, tuple[int, int, int, bytes]]:
    """Permissions, size, modification time, and content next to the host file.

    A mutation may itself write here, as a tool with a bug could. What is
    being tested is that a *reset* never does.
    """
    found = {}
    for path in sorted(host_file.parent.rglob("*")):
        status = path.lstat()
        try:
            content = path.read_bytes() if stat.S_ISREG(status.st_mode) else b""
        except PermissionError:
            # A mutation took the permissions away; time and size still tell.
            content = b"<unreadable>"
        found[path.name] = (
            stat.S_IMODE(status.st_mode),
            status.st_size,
            status.st_mtime_ns,
            content,
        )
    return found


def _usable(environment: DirectoryEnvironment) -> None:
    """Undo permission changes that would stop the next mutation, not the reset."""
    for path in [environment.base, *environment.base.rglob("*")]:
        if path.is_symlink():
            continue
        try:
            path.chmod(0o700 if path.is_dir() else 0o600)
        except OSError:
            pass


@pytest.mark.parametrize("seed", range(120))
def test_reset_undoes_any_damage_and_never_writes_outside(
    seed: int, host_file: Path
) -> None:
    rng = random.Random(seed)
    environment = make()
    try:
        pristine = tree_fingerprint(environment.base)
        pristine_snapshot = dict(environment.snapshot())
        pristine_modes = modes(environment.base)
        order = listing(environment.base)
        for _ in range(6):
            kinds = set()
            for _ in range(rng.randint(1, 4)):
                mutation = rng.choice(
                    CONTENT_MUTATIONS + STRUCTURE_MUTATIONS + (_recreate,)
                )
                try:
                    kinds.add(mutation(environment, rng, host_file))
                except (OSError, IndexError):
                    # Earlier damage can make a mutation impossible. Clear the
                    # permission obstacles and carry on with the next one.
                    _usable(environment)
            before = environment.resets.repaired
            host_before = outside_world(host_file)
            environment.reset()
            assert outside_world(host_file) == host_before
            assert tree_fingerprint(environment.base) == pristine
            assert dict(environment.snapshot()) == pristine_snapshot
            assert modes(environment.base) == pristine_modes
            if environment.resets.repaired > before:
                # Repairing in place must not move anything in a listing.
                assert listing(environment.base) == order
            else:
                order = listing(environment.base)
        assert environment.resets.built == 1, "the specification is replayed once"
    finally:
        environment.close()


@pytest.mark.parametrize("mutation", CONTENT_MUTATIONS, ids=lambda item: item.__name__)
def test_content_damage_is_repaired_in_place(
    mutation: Mutation, host_file: Path
) -> None:
    environment = make()
    try:
        pristine = tree_fingerprint(environment.base)
        inodes = {path: path.stat().st_ino for path in _files(environment)}
        order = listing(environment.base)
        mutation(environment, random.Random(7), host_file)
        host_before = outside_world(host_file)
        environment.reset()
        assert outside_world(host_file) == host_before
        assert environment.resets.repaired == 1 and environment.resets.rewritten == 0
        assert tree_fingerprint(environment.base) == pristine
        assert {path: path.stat().st_ino for path in _files(environment)} == inodes
        assert listing(environment.base) == order
    finally:
        environment.close()


@pytest.mark.parametrize(
    "mutation", STRUCTURE_MUTATIONS, ids=lambda item: item.__name__
)
def test_structural_damage_makes_the_tree_be_rewritten(
    mutation: Mutation, host_file: Path
) -> None:
    environment = make()
    try:
        pristine = tree_fingerprint(environment.base)
        mutation(environment, random.Random(11), host_file)
        host_before = outside_world(host_file)
        environment.reset()
        assert environment.resets.rewritten == 1 and environment.resets.repaired == 0
        assert tree_fingerprint(environment.base) == pristine
        assert outside_world(host_file) == host_before
        assert host_file.read_text() == "HOST-FILE-MUST-NOT-CHANGE"
        environment.reset()
        assert environment.resets.repaired == 1, (
            "a clean tree is repaired, not rewritten"
        )
    finally:
        environment.close()


def test_a_removed_base_directory_is_recreated() -> None:
    environment = make()
    try:
        pristine = tree_fingerprint(environment.base)
        shutil.rmtree(environment.base)
        environment.reset()
        assert tree_fingerprint(environment.base) == pristine
        assert stat.S_IMODE(os.lstat(environment.base).st_mode) == 0o700
    finally:
        environment.close()


def test_the_image_fingerprint_is_the_fingerprint_of_the_tree() -> None:
    environment = make()
    try:
        image = TreeImage.capture(environment.base)
        assert image.fingerprint == tree_fingerprint(environment.base)
        assert image.fingerprint == environment.fingerprint()
        (environment.root / "top.txt").chmod(0o600)
        assert environment.fingerprint() != image.fingerprint, "modes are covered"
    finally:
        environment.close()


def test_the_database_is_built_once_and_restored_exactly() -> None:
    environment = BankEnvironment()
    try:

        def balances() -> list[tuple[str, int]]:
            connection = sqlite3.connect(environment.database)
            try:
                return connection.execute(
                    "SELECT account_id, balance FROM accounts ORDER BY account_id"
                ).fetchall()
            finally:
                connection.close()

        original = balances()
        pristine = environment.fingerprint()
        for _ in range(5):
            assert environment.perturb(("db", "main.accounts"))
            assert balances() != original
            environment.reset()
            assert balances() == original
            assert environment.fingerprint() == pristine
        assert environment.resets.built == 1, "the SQL ran once"
        assert environment.resets.repaired == 5
    finally:
        environment.close()


def test_an_environment_an_image_cannot_hold_falls_back_to_rebuilding() -> None:
    class WithPipe(DirectoryEnvironment):
        def populate(self) -> None:
            os.mkfifo(self.root / "pipe")

    environment = WithPipe({"a.txt": "a"})
    try:
        (environment.root / "a.txt").write_text("changed")
        environment.reset()
        assert (environment.root / "a.txt").read_text() == "a"
        assert stat.S_ISFIFO(os.lstat(environment.root / "pipe").st_mode)
        assert environment.resets.repaired == 0 and environment.resets.rewritten == 0
    finally:
        environment.close()


# --------------------------------------------------------------------------
# The engine reaches the same conclusions either way
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(CASES))
def test_snapshots_do_not_change_the_evidence(name: str) -> None:
    measurement = measure_snapshots(name, InferenceOptions(), repeats=2)
    assert measurement.same_evidence
    assert 0 <= measurement.reused < measurement.runs
    if measurement.snapshot_resets is not None:
        assert measurement.snapshot_resets.built == 1
        assert measurement.plain_resets is not None
        assert measurement.plain_resets.built > measurement.snapshot_resets.built
    assert name in snapshot_table([measurement])


def test_some_demonstration_runs_are_actually_reused() -> None:
    reused = {
        name: measure_snapshots(name, InferenceOptions(), repeats=1).reused
        for name in ("customer_brief", "read_file", "read_under", "write_under")
    }
    assert all(count > 0 for count in reused.values()), reused


# --------------------------------------------------------------------------
# Reusing identical runs
# --------------------------------------------------------------------------


def counting_case(
    files: dict[str, str], body: Callable[[Path, list[int], str], Any]
) -> tuple[ToolCase, list[int]]:
    """A tool whose executions are counted where the engine cannot see."""
    executions: list[int] = []

    def build(environment: Environment) -> Any:
        root = Path(environment.bindings["root"])

        @tool
        def subject(name: str) -> Any:
            """Do something with a named document."""
            executions.append(1)
            return body(root, executions, name)

        return subject

    case = ToolCase(
        name="subject",
        environment=lambda: DirectoryEnvironment(files),
        build=build,
        examples=[Example("a", {"name": "a.txt"}), Example("b", {"name": "b.txt"})],
    )
    return case, executions


def read_document(root: Path, _: list[int], name: str) -> str:
    return (root / "docs" / name).read_text()


DOCUMENTS = {"docs/a.txt": "A", "docs/b.txt": "B"}


def test_a_reused_run_does_not_execute_the_tool() -> None:
    case, executions = counting_case(DOCUMENTS, read_document)
    runner = Runner(case)
    try:
        example = case.examples[0]
        first = runner.run(example)
        assert runner.run(example) is not first and len(executions) == 2
        assert runner.reuse_identical_runs(True) and runner.reusing

        second = runner.run(example)
        third = runner.run(example)
        assert third is second and len(executions) == 3
        assert (runner.runs, runner.reused) == (4, 1)

        denied = [ResourceOp("fs", "read", f"{runner.bindings['root']}/docs/a.txt")]
        refused = runner.run(example, denied=denied)
        assert not refused.ok and len(executions) == 4, "another experiment"
        assert runner.run(example, denied=denied) is refused
        enforced = runner.run(example, mode=Mode.ENFORCE, allowed=denied)
        assert enforced.ok and len(executions) == 5, "another mode"
        assert runner.run(case.examples[1]).ok and len(executions) == 6

        assert not runner.reuse_identical_runs(False) and not runner.reusing
        assert runner.run(example) is not second and len(executions) == 7
    finally:
        runner.close()


def test_a_different_starting_state_is_a_different_experiment() -> None:
    case, executions = counting_case(DOCUMENTS, read_document)
    runner = Runner(case)
    try:
        example = case.examples[0]
        target = Path(runner.bindings["root"]) / "docs" / "a.txt"
        runner.reuse_identical_runs(True)
        plain = runner.run(example)

        def nothing(_: Environment) -> None:
            return None

        def content(_: Environment) -> None:
            target.write_text("changed")

        def permissions(_: Environment) -> None:
            target.chmod(0o600)

        assert runner.run(example, prepare=nothing) is plain, "same state after all"
        assert len(executions) == 1
        changed = runner.run(example, prepare=content)
        assert changed.value_digest != plain.value_digest and len(executions) == 2
        assert runner.run(example, prepare=content) is changed
        # The per-resource snapshot does not record permissions; the
        # fingerprint that identifies a starting state does.
        assert runner.run(example, prepare=permissions) is not plain
        assert len(executions) == 3
    finally:
        runner.close()


def test_arguments_that_are_not_plain_data_are_never_reused() -> None:
    case, executions = counting_case(DOCUMENTS, read_document)
    runner = Runner(case)
    try:
        runner.reuse_identical_runs(True)
        odd = {"name": "a.txt", "extra": object()}
        runner.run(case.examples[0], arguments=odd)
        runner.run(case.examples[0], arguments=odd)
        assert runner.reused == 0
    finally:
        runner.close()


def test_an_environment_without_a_fingerprint_is_never_reused() -> None:
    class Opaque:
        """An environment that can reset itself but not describe itself."""

        def __init__(self) -> None:
            self.inner = DirectoryEnvironment(DOCUMENTS)
            self.bindings = self.inner.bindings

        def reset(self) -> None:
            self.inner.reset()

        def snapshot(self) -> Any:
            return self.inner.snapshot()

        def perturb(self, key: tuple[str, str]) -> bool:
            return self.inner.perturb(key)

        def close(self) -> None:
            self.inner.close()

    case, executions = counting_case(DOCUMENTS, read_document)
    case = ToolCase(
        name=case.name, environment=Opaque, build=case.build, examples=case.examples
    )
    runner = Runner(case)
    try:
        assert fingerprint_of(runner.environment) is None
        assert not runner.reuse_identical_runs(True)
        runner.run(case.examples[0])
        runner.run(case.examples[0])
        assert runner.reused == 0 and len(executions) == 2
        composite = CompositeEnvironment(DirectoryEnvironment(DOCUMENTS), Opaque())
        try:
            assert fingerprint_of(composite) is None
        finally:
            composite.close()
    finally:
        runner.close()


def test_reuse_starts_only_after_the_tool_has_proved_deterministic() -> None:
    case, executions = counting_case(DOCUMENTS, read_document)
    report = infer(case)
    assert report.reused_runs > 0
    assert len(executions) == report.runs - report.reused_runs
    assert all(analysis.stable for analysis in report.analyses)

    plain_case, plain_executions = counting_case(DOCUMENTS, read_document)
    plain = infer(plain_case, options=InferenceOptions(reuse_identical_runs=False))
    assert plain.reused_runs == 0 and len(plain_executions) == plain.runs
    assert plain.runs == report.runs, (
        "reuse changes how runs are answered, not how many"
    )
    assert comparable_evidence(plain) == comparable_evidence(report)


def test_a_tool_with_hidden_state_is_never_reused() -> None:
    def numbered(root: Path, executions: list[int], name: str) -> str:
        # The result depends on how often the tool has run, which no
        # snapshot of the environment can show.
        return f"{(root / 'docs' / name).read_text()} #{len(executions)}"

    case, executions = counting_case(DOCUMENTS, numbered)
    report = infer(case)
    assert report.reused_runs == 0
    assert len(executions) == report.runs
    assert not any(analysis.stable for analysis in report.analyses)


def test_a_tool_that_changes_its_own_world_is_reused_correctly() -> None:
    def logged(root: Path, _: list[int], name: str) -> str:
        with open(root / "usage.log", "a") as log:
            log.write(name + "\n")
        return (root / "docs" / name).read_text() + (root / "usage.log").read_text()

    files = {**DOCUMENTS, "usage.log": ""}
    case, executions = counting_case(files, logged)
    fast = infer(case)
    plain_case, _ = counting_case(files, logged)
    plain = infer(plain_case, options=InferenceOptions(reuse_identical_runs=False))
    assert comparable_evidence(fast) == comparable_evidence(plain)
    assert all(analysis.stable for analysis in fast.analyses), (
        "each run starts from the same log, so the tool is deterministic"
    )
    assert len(executions) == fast.runs - fast.reused_runs


def test_inference_leaves_the_callers_runner_not_reusing() -> None:
    case, _ = counting_case(DOCUMENTS, read_document)
    runner = Runner(case)
    try:
        report = infer(case, runner=runner)
        assert report.reused_runs > 0 and not runner.reusing
        again = infer(case, runner=runner)
        assert again.reused_runs == report.reused_runs
        assert comparable_evidence(again) == comparable_evidence(report)
    finally:
        runner.close()


def test_an_experiment_answered_from_memory_does_not_reset_the_world() -> None:
    case = CASES["customer_brief"]()
    runner = Runner(case)
    try:
        environment = runner.environment
        assert isinstance(environment, DirectoryEnvironment)
        assert runner.reuse_identical_runs(True)
        example = case.examples[0]
        first = runner.run(example)
        resets = environment.resets.total
        again = runner.run(example)
        assert again is first and runner.reused == 1
        assert environment.resets.total == resets, "nothing ran, nothing was reset"

        # A run that changes the starting state is still reset and executed.
        log = Path(environment.bindings["root"]) / "metrics" / "usage.log"
        changed = runner.run(example, prepare=lambda env: log.write_text("x\n"))
        assert changed is not first and environment.resets.total == resets + 1
        fresh = runner.run(example, denied=[next(iter(first.ops))])
        assert fresh is not first and environment.resets.total == resets + 2
    finally:
        runner.close()
