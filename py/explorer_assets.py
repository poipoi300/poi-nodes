"""Resolve ComfyUI assets and cache their file digests."""

from __future__ import annotations

import hashlib
import ntpath
import os
import re
import sqlite3
import stat
import threading
from collections.abc import Callable, Iterable
from contextlib import closing

_EMBEDDING = re.compile(r"(?<!\S)embedding:([^\s<\[]+)")
_EMBED_EXTENSIONS = ("", ".safetensors", ".pt", ".bin")


def _relative_name(name: str) -> bool:
    return (
        bool(name)
        and "\0" not in name
        and not ntpath.isabs(name)
        and not ntpath.splitdrive(name)[0]
        and ".." not in name.replace("\\", "/").split("/")
    )


def _contained_file(root: str, path: str) -> str | None:
    root, path = os.path.abspath(root), os.path.abspath(path)
    try:
        if os.path.commonpath((root, path)) == root and stat.S_ISREG(os.stat(path).st_mode):
            return path
    except PermissionError:
        raise
    except (OSError, ValueError):
        # Ordinary prompt text (e.g. `<lora:foo:0.8>` or `"quoted"` on Windows,
        # which maps WinError 123 to EINVAL, or ENAMETOOLONG/ELOOP) is also
        # probed as a possible filename; ignore non-permission lookup failures.
        pass
    return None


def _embedding_directories(roots: Iterable[str]):
    for root in roots:
        root = os.path.abspath(root)
        seen: set[str] = set()
        for directory, children, _ in os.walk(root, followlinks=True):
            canonical = os.path.realpath(directory)
            if canonical in seen:
                children.clear()
                continue
            seen.add(canonical)
            children.sort()
            yield root, directory


def embedding_segments(text: str) -> Iterable[str]:
    """Split weighted text for adapters that do not provide ComfyUI's tokenizer."""
    parts = re.split(r"(?<!\\)([()])", text)
    for i in range(0, len(parts), 2):
        part = parts[i]
        if i + 1 < len(parts) and parts[i + 1] == ")":
            name, separator, weight = part.rpartition(":")
            if separator:
                try:
                    float(weight)
                except ValueError:
                    pass
                else:
                    part = name
        yield part


def resolve_assets(
    strings: Iterable[str],
    folders,
    parse_embedding_segments: Callable[[str], Iterable[str]],
) -> set[str]:
    """Return absolute paths to regular files referenced by the prompt."""
    paths = set()
    embeddings = set()
    for value in strings:
        if "\0" in value:
            continue
        if "embedding:" in value:
            for segment in parse_embedding_segments(value):
                embeddings.update(_EMBEDDING.findall(segment))
        name, directory = folders.annotated_filepath(value)
        if not _relative_name(name):
            continue
        path = _contained_file(
            directory or folders.get_input_directory(), folders.get_annotated_filepath(value)
        )
        if path:
            paths.add(path)
        if directory is not None:
            continue
        for category, (roots, _) in folders.folder_names_and_paths.items():
            candidate = folders.get_full_path(category, name)
            if candidate:
                for root in roots:
                    path = _contained_file(root, candidate)
                    if path:
                        paths.add(path)
                        break

    if embeddings and "embeddings" in folders.folder_names_and_paths:
        directories = list(_embedding_directories(folders.get_folder_paths("embeddings")))
        for name in sorted(embeddings):
            for candidate in dict.fromkeys((name, name.strip(","))):
                if not _relative_name(candidate):
                    continue
                matches = set()
                for root, directory in directories:
                    for extension in _EMBED_EXTENSIONS:
                        path = _contained_file(root, os.path.join(directory, candidate + extension))
                        if path:
                            matches.add(path)
                            break
                if matches:
                    # ComfyUI searches an unordered set of directories. Pin every file it could pick.
                    paths.update(matches)
                    break
    return paths


FileStamp = tuple[int, int, int, int, int]


def file_stamp(info: os.stat_result) -> FileStamp:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class AssetHashCache:
    def __init__(self, database: str):
        self.database = database
        self._initialize_lock = threading.Lock()
        self._initialized = False

    def _initialize(self, connection: sqlite3.Connection) -> None:
        with self._initialize_lock:
            if self._initialized:
                return
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                columns = {row[1] for row in connection.execute("PRAGMA table_info(asset_hashes)")}
                if columns and "ctime_ns" not in columns:
                    # Legacy cache entries lack the file identity needed for reuse.
                    connection.execute("DROP TABLE asset_hashes")
                connection.execute("""
                    CREATE TABLE IF NOT EXISTS asset_hashes (
                        abs_path TEXT PRIMARY KEY NOT NULL,
                        dev INTEGER NOT NULL,
                        ino INTEGER NOT NULL,
                        size INTEGER NOT NULL,
                        mtime_ns INTEGER NOT NULL,
                        ctime_ns INTEGER NOT NULL,
                        sha256 TEXT NOT NULL
                    )
                """)
            self._initialized = True

    def fingerprint(self, paths: Iterable[str]) -> dict[str, tuple[str, int]]:
        """Return each asset's SHA-256 and mtime in nanoseconds."""
        paths = sorted(set(paths))
        if not paths:
            return {}
        os.makedirs(os.path.dirname(os.path.abspath(self.database)), exist_ok=True)
        with closing(sqlite3.connect(self.database, timeout=5)) as connection:
            connection.execute("PRAGMA busy_timeout=5000")
            self._initialize(connection)
            return {path: self._hash_path(connection, path) for path in paths}

    @staticmethod
    def _digest(file) -> str:
        digest = hashlib.sha256()
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
        return digest.hexdigest()

    def _hash_path(self, connection: sqlite3.Connection, path: str) -> tuple[str, int]:
        for _ in range(3):
            info = os.stat(path)
            if not stat.S_ISREG(info.st_mode):
                raise FileNotFoundError(path)
            stamp = file_stamp(info)
            key = (path, *stamp)
            cached = connection.execute(
                "SELECT sha256 FROM asset_hashes "
                "WHERE abs_path=? AND dev=? AND ino=? AND size=? AND mtime_ns=? AND ctime_ns=?",
                key,
            ).fetchone()
            if cached:
                return cached[0], info.st_mtime_ns

            # Follow file symlinks as ComfyUI does. A swapped-in FIFO must not block open.
            with open(path, "rb", opener=lambda name, flags: os.open(
                name, flags | getattr(os, "O_NONBLOCK", 0)
            )) as file:
                opened = os.fstat(file.fileno())
                if not stat.S_ISREG(opened.st_mode) or file_stamp(opened) != stamp:
                    continue
                digest = self._digest(file)
                if file_stamp(os.fstat(file.fileno())) != stamp:
                    continue
            if file_stamp(os.stat(path)) != stamp:
                continue

            # Keep a SQLite write transaction out of the potentially long hash loop.
            with connection:
                connection.execute(
                    "INSERT OR REPLACE INTO asset_hashes "
                    "(abs_path, dev, ino, size, mtime_ns, ctime_ns, sha256) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (*key, digest),
                )
            return digest, info.st_mtime_ns
        raise OSError(f"Asset changed while being fingerprinted: {path}")
