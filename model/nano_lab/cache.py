"""Private, disposable Nano preprocessing cache. Never pass weights or original records."""
from contextlib import closing, contextmanager
import fcntl
from hashlib import sha256
import os
from pathlib import Path
import re
import sqlite3
import stat
import tempfile


_APP_ID = 0x4E414E31  # NAN1
_DB = "derived.sqlite3"
_JOURNAL = _DB + "-journal"
_MAX_ITEM = 8 * 1024**2
_MAX_KEYS = 1024


def _version(value):
    if not isinstance(value, str) or not re.fullmatch(r"(?:0|[1-9][0-9]{0,8})\.(?:0|[1-9][0-9]{0,8})", value):
        raise ValueError("Expected a numeric Nano major.minor version")
    return tuple(map(int, value.split(".")))


def _key(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", value):
        raise ValueError("Invalid cache key")


def _versions(db):
    return list(db.execute("SELECT DISTINCT major, minor FROM entries ORDER BY major, minor"))


def _private(st, directory=False):
    kind = stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode) and st.st_nlink == 1
    if not kind or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError("Expected a private, owned Nano cache without links")


def _initialize(db):
    db.execute("PRAGMA auto_vacuum=FULL")
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(f"PRAGMA application_id={_APP_ID}")
        db.execute("CREATE TABLE blobs (sha TEXT PRIMARY KEY, payload BLOB NOT NULL)")
        db.execute("""CREATE TABLE entries (
            major INTEGER NOT NULL, minor INTEGER NOT NULL, name TEXT NOT NULL,
            sha TEXT NOT NULL REFERENCES blobs(sha), PRIMARY KEY(major, minor, name))""")


def _check_journal(path):
    # https://www.sqlite.org/fileformat.html#the_rollback_journal
    # A new rollback journal can have zero magic until the first sync.
    with path.open("rb") as source:
        header = source.read(28)
        sector = int.from_bytes(header[20:24], "big")
        page = int.from_bytes(header[24:28], "big")
        if (len(header) != 28 or header[:8] not in (bytes(8), bytes.fromhex("d9d505f920a163d7"))
                or not 512 <= sector <= 65536 or sector & (sector - 1)
                or not 512 <= page <= 65536 or page & (page - 1)
                or source.read(sector - 28) != bytes(sector - 28)):
            raise ValueError("Unrecognized Nano cache journal")


class NanoCache:
    """Store immutable, versioned bytes under an existing local parent directory.

    Use input and preprocessing identities in keys. Only previously retained versions
    may receive late additions. A new version retires the oldest of two retained ones.
    """

    def __init__(self, parent):
        parent = Path(parent)
        if parent.is_symlink():
            raise ValueError("Refusing a linked cache parent")
        self.directory = parent.resolve(strict=True) / "nano-derived-v1"

    @contextmanager
    def _open(self):
        if self.directory.parent.resolve(strict=True) != self.directory.parent:
            raise ValueError("Refusing a redirected cache parent")
        self.directory.mkdir(mode=0o700, exist_ok=True)
        _private(self.directory.lstat(), directory=True)
        fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            # Serialize creation and journal checks as well as writes across processes.
            fcntl.flock(fd, fcntl.LOCK_EX)
            _private(os.fstat(fd), directory=True)
            names = set(os.listdir(fd))
            if names - {_DB, _JOURNAL} or (names and _DB not in names):
                raise ValueError("Unexpected files in the Nano cache directory")
            for name in names:
                _private(os.stat(name, dir_fd=fd, follow_symlinks=False))
            if not names:
                # Publish only a fully committed database, never an empty placeholder.
                with tempfile.TemporaryDirectory(dir=self.directory.parent) as tmp:
                    staged = Path(tmp) / _DB
                    staged.touch(mode=0o600, exist_ok=False)
                    with closing(sqlite3.connect(staged)) as db:
                        _initialize(db)
                    os.link(staged, _DB, dst_dir_fd=fd)
            else:
                # Refuse foreign databases before SQLite can recover a journal.
                with (self.directory / _DB).open("rb") as source:
                    if source.read(72)[68:] != _APP_ID.to_bytes(4, "big"):
                        raise ValueError("Unrecognized Nano cache database")
                if _JOURNAL in names:
                    _check_journal(self.directory / _JOURNAL)
            with closing(sqlite3.connect(self.directory / _DB)) as db:
                db.execute("PRAGMA trusted_schema=OFF")
                db.execute("PRAGMA foreign_keys=ON")
                if db.execute("PRAGMA application_id").fetchone() != (_APP_ID,):
                    raise ValueError("Unrecognized Nano cache database")
                with db:
                    yield db
        finally:
            os.close(fd)

    def store(self, version, items):
        """Atomically add a nonempty dict of named bytes, returning their SHA-256 digests."""
        pair = _version(version)
        if not isinstance(items, dict) or not 1 <= len(items) <= _MAX_KEYS:
            raise ValueError("Expected 1 to 1024 derived items")
        hashes = {}
        for key, data in items.items():
            _key(key)
            if not isinstance(data, bytes) or len(data) > _MAX_ITEM:
                raise ValueError("Expected bytes up to 8 MiB per derived item")
            hashes[key] = sha256(data).hexdigest()
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            versions = _versions(db)
            if versions and pair < versions[-1] and pair not in versions:
                raise ValueError("Stale Nano cache version")
            for key, digest in hashes.items():
                db.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?)", (digest, items[key]))
                saved = db.execute("SELECT payload FROM blobs WHERE sha=?", (digest,)).fetchone()
                if saved != (items[key],):
                    raise ValueError("Corrupt Nano cache blob")
                db.execute("INSERT OR IGNORE INTO entries VALUES (?, ?, ?, ?)", (*pair, key, digest))
                row = db.execute("SELECT sha FROM entries WHERE major=? AND minor=? AND name=?",
                                 (*pair, key)).fetchone()
                if row != (digest,):
                    raise ValueError("Cannot replace an existing Nano cache entry")
            count, = db.execute("SELECT count(*) FROM entries WHERE major=? AND minor=?", pair).fetchone()
            if count > _MAX_KEYS:
                raise ValueError("Too many Nano cache entries")
            if len(versions) == 2 and pair not in versions:
                db.execute("DELETE FROM entries WHERE major=? AND minor=?", versions[0])
                db.execute("DELETE FROM blobs WHERE sha NOT IN (SELECT sha FROM entries)")
        return hashes

    def get(self, version, key):
        """Return checked bytes or None on a cache miss."""
        pair = _version(version)
        _key(key)
        with self._open() as db:
            row = db.execute("""SELECT entries.sha, payload FROM entries LEFT JOIN blobs USING (sha)
                                WHERE major=? AND minor=? AND name=?""", (*pair, key)).fetchone()
            # Retained runs can explicitly reference a complete packed array
            # from a retired producer. Require the full content digest as well
            # as its version-qualified key. Never alias arbitrary cache entries.
            packed = re.fullmatch(r"packed-([0-9a-f]{64})-0", key)
            if row is None and packed:
                row = db.execute("""SELECT entries.sha, payload FROM entries
                                    LEFT JOIN blobs USING (sha)
                                    WHERE name=? AND entries.sha=? LIMIT 1""",
                                 (f"dep.{version}.{key}",packed[1])).fetchone()
            if row is None:
                return None
            digest, data = row
            if not isinstance(data, bytes) or sha256(data).hexdigest() != digest:
                raise ValueError("Corrupt Nano cache blob")
            return data

    def info(self):
        """Summarize logical payload bytes, excluding SQLite metadata."""
        with self._open() as db:
            versions = [f"{a}.{b}" for a, b in _versions(db)]
            entries, = db.execute("SELECT count(*) FROM entries").fetchone()
            blobs, size = db.execute("SELECT count(*), coalesce(sum(length(payload)), 0) FROM blobs").fetchone()
            return dict(versions=versions, entries=entries, blobs=blobs, bytes=size)
