"""One inherited, advisory accelerator lease for all cooperating workers."""

import fcntl
import os
import stat
from contextlib import contextmanager


LEASE_PATH = "/tmp/recursive-mas-mlx-accelerator.lock"


class CapacityError(RuntimeError):
    """The requested work cannot be admitted under the current host policy."""


@contextmanager
def accelerator_lease():
    # Deliberately not $TMPDIR (which can differ per process on the same host).
    fd = os.open(LEASE_PATH, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
    try:
        info = os.fstat(fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.geteuid()
            or info.st_nlink != 1
            or stat.S_IMODE(info.st_mode) != 0o600
        ):
            raise CapacityError("accelerator lease is not a private local file for this user")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CapacityError("another worker owns the host accelerator lease") from None
        # No LOCK_UN: the child inherits this open file description and retains
        # the lock if the parent dies before the child has stopped.
        yield fd
    finally:
        os.close(fd)
