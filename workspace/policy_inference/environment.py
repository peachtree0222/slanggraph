"""Disposable worlds in which a tool is executed repeatedly.

Ablation compares the same call with and without one capability, so every run
must start from an identical state. An environment owns that state: it can
reset it, describe it as a digest per resource, and nudge one resource to test
whether a result depends on it.

Everything an environment creates lives under one private temporary directory.
Adversarial variants plant their canary files there too, so no experiment can
touch a real file on the host.

Resetting is the most frequent thing an environment does, so a directory
environment does not replay its specification every time. It builds the tree
once, keeps a complete copy in memory (a `TreeImage`), and from then on
*rewinds*: it compares the tree with the copy and repairs only what a run
changed. Whatever it cannot repair in place it rewrites from the copy. Either
way the tree a run starts from is the same, entry for entry and byte for byte.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Protocol, runtime_checkable

from .model import ResourceKey, digest_bytes

_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_rewind_by_default = True


@contextmanager
def snapshot_rewind(enabled: bool) -> Iterator[None]:
    """Choose how directory environments created inside the block reset.

    With `enabled` false they replay their specification before every run,
    which is slower and exists so the two ways can be compared.
    """
    global _rewind_by_default
    previous = _rewind_by_default
    _rewind_by_default = enabled
    try:
        yield
    finally:
        _rewind_by_default = previous


def private_directory(prefix: str) -> Path:
    """Create a private scratch directory with a short, plain path.

    A manifest pattern is one whitespace-free token and a Unix socket path is
    limited to about a hundred bytes. If the configured temporary directory
    would break either, a conventional short one is used instead.
    """
    preferred = tempfile.gettempdir()
    candidates = [preferred]
    if len(preferred) > 48 or any(character.isspace() for character in preferred):
        candidates = ["/tmp", "/var/tmp", preferred]
    for parent in candidates:
        if os.path.isdir(parent) and os.access(parent, os.W_OK | os.X_OK):
            path = Path(tempfile.mkdtemp(prefix=prefix, dir=parent)).resolve()
            path.chmod(0o700)
            return path
    raise OSError("no writable temporary directory is available")


@runtime_checkable
class Environment(Protocol):
    """State a tool acts on, restorable to a known starting point."""

    @property
    def bindings(self) -> Mapping[str, str]:
        """Named locations usable as `${name}` placeholders in example arguments."""
        ...

    def reset(self) -> None:
        """Restore the pristine starting state."""
        ...

    def snapshot(self) -> Mapping[ResourceKey, str]:
        """Return a digest of every resource, keyed by `(class, selector)`."""
        ...

    def perturb(self, key: ResourceKey) -> bool:
        """Change one resource's content; return whether that was possible."""
        ...

    def close(self) -> None:
        """Destroy the environment."""
        ...


def fingerprint_of(environment: Environment) -> str | None:
    """Return one digest of an environment's complete current state.

    Two states with the same fingerprint are interchangeable starting points
    for a run. `None` means the environment cannot vouch for that, and then
    no run may stand in for another.
    """
    method = getattr(environment, "fingerprint", None)
    if not callable(method):
        return None
    result = method()
    return result if isinstance(result, str) and result else None


def _remove(path: str) -> None:
    """Delete a file, a link, or a whole directory, never following a link."""
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        os.unlink(path)
        return
    # A run may have left the directory unlistable.
    os.chmod(path, 0o700)
    with os.scandir(path) as found:
        children = [entry.path for entry in found]
    for child in children:
        _remove(child)
    os.rmdir(path)


@dataclass(frozen=True, slots=True)
class _Entry:
    kind: str
    mode: int = 0
    data: bytes = b""
    target: str = ""

    def describe(self) -> str:
        if self.kind == "file":
            return f"file:{self.mode:o}:{digest_bytes(self.data)}"
        if self.kind == "link":
            return f"link:{self.target}"
        return f"dir:{self.mode:o}"


def _digest_entries(described: Mapping[str, str]) -> str:
    text = "\n".join(f"{name}\0{value}" for name, value in sorted(described.items()))
    return hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()


def tree_fingerprint(base: str | os.PathLike[str]) -> str:
    """Digest every name, kind, permission, content, and link target below `base`."""
    described: dict[str, str] = {}
    root = os.fspath(base)

    def visit(directory: str, prefix: str) -> None:
        with os.scandir(directory) as found:
            names = [entry.name for entry in found]
        for name in names:
            path = os.path.join(directory, name)
            relative = os.path.join(prefix, name) if prefix else name
            status = os.lstat(path)
            mode = stat.S_IMODE(status.st_mode)
            if stat.S_ISLNK(status.st_mode):
                described[relative] = f"link:{os.readlink(path)}"
            elif stat.S_ISDIR(status.st_mode):
                described[relative] = f"dir:{mode:o}"
                try:
                    visit(path, relative)
                except OSError:
                    described[relative] += ":unlistable"
            elif stat.S_ISREG(status.st_mode):
                try:
                    with open(path, "rb") as handle:
                        content = digest_bytes(handle.read())
                except OSError:
                    content = "unreadable"
                described[relative] = f"file:{mode:o}:{content}"
            else:
                described[relative] = f"special:{status.st_mode:o}"

    visit(root, "")
    return _digest_entries(described)


class TreeImage:
    """A complete in-memory copy of a directory tree.

    `capture` reads a freshly built tree. `repair` then makes the tree equal
    to the copy again by fixing only what differs, and `rewrite` does the
    same by deleting the tree and writing every entry out again.

    `repair` is deliberately narrow. It deletes entries that should not
    exist and rewrites the content or permissions of files that it created
    itself and that have no other name. It refuses, by returning false,
    anything that would create a directory entry: a missing or replaced
    file, a changed link, a reordered listing. Creating entries changes the
    order in which some filesystems list a directory, and writing into a file
    that is hard-linked elsewhere would change something outside the tree.
    `rewrite` has neither problem, because it only ever deletes names and
    creates every entry afresh in the same order.
    """

    def __init__(self, base: str, entries: Mapping[str, _Entry], mode: int) -> None:
        self.base = base
        self._entries = dict(entries)
        self._mode = mode
        self._children: dict[str, list[str]] = {"": []}
        for relative, entry in self._entries.items():
            parent, name = os.path.split(relative)
            self._children[parent].append(name)
            if entry.kind == "dir":
                self._children[relative] = []
        self._identity: dict[str, tuple[int, int]] = {}
        self._order: dict[str, list[str]] = {}
        self.fingerprint = _digest_entries(
            {relative: entry.describe() for relative, entry in self._entries.items()}
        )

    @classmethod
    def capture(cls, base: str | os.PathLike[str]) -> TreeImage:
        """Copy a tree into memory. Only files, directories, and links may occur."""
        root = os.fspath(base)
        entries: dict[str, _Entry] = {}

        def visit(directory: str, prefix: str) -> None:
            with os.scandir(directory) as found:
                names = sorted(entry.name for entry in found)
            for name in names:
                path = os.path.join(directory, name)
                relative = os.path.join(prefix, name) if prefix else name
                status = os.lstat(path)
                mode = stat.S_IMODE(status.st_mode)
                if stat.S_ISLNK(status.st_mode):
                    entries[relative] = _Entry("link", target=os.readlink(path))
                elif stat.S_ISDIR(status.st_mode):
                    entries[relative] = _Entry("dir", mode)
                    visit(path, relative)
                elif stat.S_ISREG(status.st_mode):
                    with open(path, "rb") as handle:
                        entries[relative] = _Entry("file", mode, handle.read())
                else:
                    raise OSError(f"cannot copy {path}: not a file, directory, or link")

        visit(root, "")
        return cls(root, entries, stat.S_IMODE(os.lstat(root).st_mode))

    def _path(self, relative: str) -> str:
        return os.path.join(self.base, relative) if relative else self.base

    # ------------------------------------------------------------------
    # Rewriting everything
    # ------------------------------------------------------------------

    def rewrite(self) -> None:
        """Delete the tree's content and write every entry out again."""
        try:
            status = os.lstat(self.base)
        except FileNotFoundError:
            status = None
        if status is not None and not stat.S_ISDIR(status.st_mode):
            # A run replaced the directory itself, perhaps with a link.
            os.unlink(self.base)
            status = None
        if status is None:
            os.mkdir(self.base, 0o700)
        os.chmod(self.base, 0o700)
        with os.scandir(self.base) as found:
            leftovers = [entry.path for entry in found]
        for path in leftovers:
            _remove(path)
        directories: list[tuple[str, int]] = []
        for relative, entry in self._entries.items():
            path = self._path(relative)
            if entry.kind == "dir":
                os.mkdir(path, 0o700)
                directories.append((path, entry.mode))
            elif entry.kind == "link":
                os.symlink(entry.target, path)
            else:
                descriptor = os.open(
                    path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600
                )
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(entry.data)
                    os.fchmod(handle.fileno(), entry.mode)
        # Permissions last, so a read-only directory can still be filled.
        for path, mode in reversed(directories):
            os.chmod(path, mode)
        os.chmod(self.base, self._mode)
        self._remember()

    def _remember(self) -> None:
        """Record which inode each entry is and how each directory lists them."""
        self._identity.clear()
        self._order.clear()
        for relative in self._entries:
            status = os.lstat(self._path(relative))
            self._identity[relative] = (status.st_dev, status.st_ino)
        for relative in self._children:
            with os.scandir(self._path(relative)) as found:
                self._order[relative] = [entry.name for entry in found]

    # ------------------------------------------------------------------
    # Repairing in place
    # ------------------------------------------------------------------

    def repair(self) -> bool:
        """Undo a run's changes in place; false if the tree must be rewritten."""
        if not self._identity:
            return False
        try:
            status = os.lstat(self.base)
        except FileNotFoundError:
            return False
        if not stat.S_ISDIR(status.st_mode):
            return False
        if stat.S_IMODE(status.st_mode) != self._mode:
            os.chmod(self.base, self._mode)
        return self._repair_directory("")

    def _repair_directory(self, relative: str) -> bool:
        directory = self._path(relative)
        wanted = self._children[relative]
        expected = set(wanted)
        with os.scandir(directory) as found:
            present = [entry.name for entry in found]
        kept = [name for name in present if name in expected]
        if kept != self._order[relative]:
            # An entry is missing, or was created again in another position.
            return False
        for name in present:
            if name not in expected:
                _remove(os.path.join(directory, name))
        for name in wanted:
            child = os.path.join(relative, name) if relative else name
            if not self._repair_entry(child):
                return False
        return True

    def _repair_entry(self, relative: str) -> bool:
        entry = self._entries[relative]
        path = self._path(relative)
        status = os.lstat(path)
        if (status.st_dev, status.st_ino) != self._identity[relative]:
            # Not the object this image created: never write through it.
            return False
        mode = stat.S_IMODE(status.st_mode)
        if entry.kind == "dir":
            if not stat.S_ISDIR(status.st_mode):
                return False
            if mode != entry.mode:
                os.chmod(path, entry.mode)
            return self._repair_directory(relative)
        if entry.kind == "link":
            return stat.S_ISLNK(status.st_mode) and os.readlink(path) == entry.target
        if not stat.S_ISREG(status.st_mode) or status.st_nlink != 1:
            # A second name for this file may lie outside the tree. Writing
            # here would change what that name shows.
            return False
        if mode == entry.mode and status.st_size == len(entry.data):
            descriptor = os.open(path, os.O_RDONLY | _NOFOLLOW)
            with os.fdopen(descriptor, "rb") as handle:
                if handle.read() == entry.data:
                    return True
        if not mode & stat.S_IWUSR:
            os.chmod(path, 0o600)
        descriptor = os.open(path, os.O_WRONLY | _NOFOLLOW)
        with os.fdopen(descriptor, "wb") as handle:
            opened = os.fstat(handle.fileno())
            if (opened.st_dev, opened.st_ino) != self._identity[relative]:
                return False
            if opened.st_nlink != 1:
                return False
            os.ftruncate(handle.fileno(), 0)
            handle.write(entry.data)
            handle.flush()
            os.fchmod(handle.fileno(), entry.mode)
        return True


@dataclass(slots=True)
class ResetCounts:
    """How an environment's resets were carried out."""

    built: int = 0
    """The specification was replayed from scratch."""

    repaired: int = 0
    """The tree was compared with its image and fixed in place."""

    rewritten: int = 0
    """The tree was deleted and written out again from its image."""

    @property
    def total(self) -> int:
        return self.built + self.repaired + self.rewritten


class DirectoryEnvironment:
    """A directory tree restored to the same contents before every run.

    The tree has two halves. `root` is the world the tool is meant to work
    in. `outside` holds a canary file that nothing should reach; adversarial
    variants use it as the target of an attempted escape.

    Pass `rewind=False` to replay the specification on every reset instead
    of restoring from an in-memory image.
    """

    def __init__(
        self,
        files: Mapping[str, str | bytes],
        *,
        symlinks: Mapping[str, str] | None = None,
        outside: Mapping[str, str | bytes] | None = None,
        rewind: bool | None = None,
    ) -> None:
        self._files = dict(files)
        self._symlinks = dict(symlinks or {})
        self._outside = dict(outside or {"canary.txt": "OUTSIDE-CANARY\n"})
        self.base = private_directory("slp-infer-")
        self.root = self.base / "root"
        self.outside = self.base / "outside"
        self._closed = False
        self._rewind = _rewind_by_default if rewind is None else rewind
        self._image: TreeImage | None = None
        self.resets = ResetCounts()
        self.reset()

    @property
    def bindings(self) -> Mapping[str, str]:
        return {
            "root": os.fspath(self.root),
            "outside": os.fspath(self.outside),
            "canary": os.fspath(self.outside / "canary.txt"),
        }

    def reset(self) -> None:
        if not self._rewind:
            self._build()
            return
        if self._image is None:
            self._build()
            try:
                image = TreeImage.capture(self.base)
                # Every later start, including the first, is the image written
                # out in one fixed order, never the order the specification used.
                image.rewrite()
            except OSError:
                # The tree holds something an image cannot represent, such as
                # a socket. Keep replaying the specification instead.
                self._rewind = False
                self._build()
                return
            self._image = image
            return
        try:
            if self._image.repair():
                self.resets.repaired += 1
                return
        except OSError:
            pass
        self._image.rewrite()
        self.resets.rewritten += 1

    def _build(self) -> None:
        """Create the tree from its specification."""
        for directory in (self.root, self.outside):
            if os.path.lexists(directory):
                _remove(os.fspath(directory))
            directory.mkdir(parents=True)
        for relative, content in self._outside.items():
            self._write(self.outside / relative, content)
        for relative, content in self._files.items():
            self._write(self.root / relative, content)
        for relative, target in self._symlinks.items():
            link = self.root / relative
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(Template(target).safe_substitute(self.bindings))
        self.populate()
        self.resets.built += 1

    def populate(self) -> None:
        """Add starting state that a file listing cannot express.

        Subclasses override this, for example to create a database. It runs
        as the last step of building the tree, so with rewinding it runs once.
        """

    def snapshot(self) -> Mapping[ResourceKey, str]:
        state: dict[ResourceKey, str] = {}
        for current, directories, names in os.walk(self.base):
            for name in directories:
                path = os.path.join(current, name)
                state[("fs", path)] = (
                    f"link:{os.readlink(path)}" if os.path.islink(path) else "dir"
                )
            for name in names:
                path = os.path.join(current, name)
                if os.path.islink(path):
                    state[("fs", path)] = f"link:{os.readlink(path)}"
                    continue
                try:
                    with open(path, "rb") as handle:
                        state[("fs", path)] = "file:" + digest_bytes(handle.read())
                except OSError:
                    state[("fs", path)] = "unreadable"
        return state

    def fingerprint(self) -> str:
        """Digest of the whole tree, permissions included."""
        return tree_fingerprint(self.base)

    def perturb(self, key: ResourceKey) -> bool:
        class_name, selector = key
        if class_name != "fs" or not self.contains(selector):
            return False
        if not os.path.isfile(selector) or os.path.islink(selector):
            return False
        with open(selector, "rb") as handle:
            content = handle.read()
        with open(selector, "wb") as handle:
            handle.write(b"slp-perturbation\n" + content + b"\nslp-perturbation\n")
        return True

    def overwrite(self, key: ResourceKey, content: bytes) -> bool:
        """Replace one file's content outright; return whether that was possible.

        `perturb` keeps the old content and wraps it in noise. Some questions
        need more control, such as "what if this list were empty?".
        """
        class_name, selector = key
        if class_name != "fs" or not self.contains(selector):
            return False
        if not os.path.isfile(selector) or os.path.islink(selector):
            return False
        descriptor = os.open(selector, os.O_WRONLY | os.O_TRUNC | _NOFOLLOW)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
        return True

    def read(self, key: ResourceKey, limit: int = 1 << 20) -> bytes | None:
        """Return one file's content, or `None` if it cannot be vouched for.

        The same rules as `overwrite` apply: the file must lie inside the
        tree, be a regular file, and not be reached through a link. A file
        larger than `limit` bytes is not returned.
        """
        class_name, selector = key
        if class_name != "fs" or not self.contains(selector):
            return None
        if not os.path.isfile(selector) or os.path.islink(selector):
            return None
        descriptor = os.open(selector, os.O_RDONLY | _NOFOLLOW)
        with os.fdopen(descriptor, "rb") as handle:
            content = handle.read(limit + 1)
        return content if len(content) <= limit else None

    def contains(self, path: str | os.PathLike[str]) -> bool:
        """Return whether a path stays inside this environment's private tree."""
        candidate = os.path.realpath(os.path.dirname(os.path.abspath(path)))
        base = os.fspath(self.base)
        return os.path.commonpath([candidate, base]) == base

    def plant_file(self, path: str | os.PathLike[str], content: str = "") -> None:
        """Create a file for an adversarial variant, never outside the tree."""
        self._require_inside(path)
        self._write(Path(path), content)

    def plant_symlink(
        self, link: str | os.PathLike[str], target: str | os.PathLike[str]
    ) -> None:
        """Create a symlink for an adversarial variant, never outside the tree."""
        self._require_inside(link)
        self._require_inside(target)
        location = Path(link)
        location.parent.mkdir(parents=True, exist_ok=True)
        if location.is_symlink() or location.exists():
            location.unlink()
        location.symlink_to(target)

    def close(self) -> None:
        if not self._closed:
            shutil.rmtree(self.base, ignore_errors=True)
            self._closed = True

    def _require_inside(self, path: str | os.PathLike[str]) -> None:
        if not self.contains(path):
            raise ValueError(f"refusing to touch a path outside the sandbox: {path}")

    @staticmethod
    def _write(path: Path, content: str | bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")


class CompositeEnvironment:
    """Several environments presented as one."""

    def __init__(self, *parts: Environment) -> None:
        if not parts:
            raise ValueError("a composite environment needs at least one part")
        self.parts = parts

    @property
    def bindings(self) -> Mapping[str, str]:
        merged: dict[str, str] = {}
        for part in self.parts:
            merged.update(part.bindings)
        return merged

    def reset(self) -> None:
        for part in self.parts:
            part.reset()

    def snapshot(self) -> Mapping[ResourceKey, str]:
        state: dict[ResourceKey, str] = {}
        for part in self.parts:
            state.update(part.snapshot())
        return state

    def fingerprint(self) -> str | None:
        """Combine the parts' fingerprints; `None` if any part has none."""
        prints = [fingerprint_of(part) for part in self.parts]
        if any(item is None for item in prints):
            return None
        return hashlib.sha256("\n".join(map(str, prints)).encode()).hexdigest()

    def perturb(self, key: ResourceKey) -> bool:
        return any(part.perturb(key) for part in self.parts)

    def overwrite(self, key: ResourceKey, content: bytes) -> bool:
        """Replace one resource's content in whichever part can do so."""
        for part in self.parts:
            method = getattr(part, "overwrite", None)
            if callable(method) and method(key, content):
                return True
        return False

    def read(self, key: ResourceKey) -> bytes | None:
        """Return one resource's content from whichever part holds it."""
        for part in self.parts:
            method = getattr(part, "read", None)
            content = method(key) if callable(method) else None
            if content is not None:
                return content
        return None

    def close(self) -> None:
        for part in self.parts:
            part.close()

    def directory(self) -> DirectoryEnvironment | None:
        """Return the directory part, which adversarial file variants need."""
        for part in self.parts:
            if isinstance(part, DirectoryEnvironment):
                return part
        return None
