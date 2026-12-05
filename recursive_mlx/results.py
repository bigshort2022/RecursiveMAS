"""Single-directory, immutable per-sample receipts with process exclusion."""

import json
import stat
import os
import tempfile
from pathlib import Path


from recursive_mas.contracts import canonical, identity


class StorageUncertain(OSError):
    """An atomic rename succeeded, but its durability could not be confirmed."""


def private_directory(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError("results directory must be owner-controlled and private (0700)")


def sync_directory(path):
    directory = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def atomic_json(path, data, *, replace=True):
    path = Path(path)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        payload = (canonical(data) + "\n").encode()
        with os.fdopen(fd, "wb") as stream:
            if stream.write(payload) != len(payload):
                raise OSError("short receipt write")
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(name, path)
        else:
            os.link(name, path)
        try:
            sync_directory(path.parent)
        except OSError as exc:
            raise StorageUncertain("directory sync failed after atomic publication") from exc
    finally:
        if os.path.exists(name):
            os.unlink(name)


class Receipts:
    """Caller must hold RunLock when mutating; each committed sample is immutable."""

    def __init__(self, root, run_identity):
        self.root = Path(root)
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.run_hash = identity(run_identity)
        path = self.root / "run.json"
        record = {"schema": 1, "identity": run_identity, "run_hash": self.run_hash}
        if path.exists():
            if json.loads(path.read_text()) != record:
                raise ValueError("resume identity mismatch")
            # A prior rename may have succeeded before sync failed. Confirm
            # visible valid receipts durably before allowing a resume.
            sync_directory(self.root)
        else:
            atomic_json(path, record)

    def _path(self, sample_id):
        return self.root / ("sample-" + identity(sample_id) + ".json")

    def get(self, sample_id):
        path = self._path(sample_id)
        if not path.exists():
            return None
        row = json.loads(path.read_text())
        if (
            not isinstance(row, dict)
            or row.get("run_hash") != self.run_hash
            or row.get("sample_id") != sample_id
            or not isinstance(row.get("result"), dict)
            or row.get("result_hash") != identity(row["result"])
        ):
            raise ValueError("corrupt or mismatched sample receipt")
        return row["result"]

    def put(self, sample_id, result):
        if not isinstance(result, dict):
            raise ValueError("sample result must be an object")
        old = self.get(sample_id)
        if old is not None:
            if old != result:
                raise ValueError("conflicting sample result")
            return
        atomic_json(
            self._path(sample_id),
            {
                "run_hash": self.run_hash,
                "sample_id": sample_id,
                "result": result,
                "result_hash": identity(result),
            },
        )


class RunLock:
    def __init__(self, root):
        self.root = Path(root)

    def __enter__(self):
        import fcntl

        private_directory(self.root)
        fd = os.open(self.root / ".run.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        self.stream = os.fdopen(fd, "a+")

        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.stream.close()
            raise RuntimeError("another worker owns this result directory") from None
        return self

    def __exit__(self, *exc):
        self.stream.close()
