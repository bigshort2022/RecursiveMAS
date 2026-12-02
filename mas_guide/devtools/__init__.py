"""Developer tools for establishing guide evidence.

Shared by the `parity` and `profile` tools: an argparse parser that raises instead of
exiting, the one-JSON-object CLI wrapper, and a JSON writer that never overwrites.
"""

import argparse
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

from ..errors import StateError


class UsageError(ValueError):
    pass


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise UsageError(message)


def cli_main(parser, overview, argv=None):
    """Parse `argv`, run the chosen subcommand's `handler`, print one JSON object.

    No subcommand prints `overview`. Exit 0 on success, 1 on a StateError (as
    `{"error": {"code", "message"}}`), 2 on a usage error.
    """
    try:
        args = parser.parse_args(argv)
        out = overview if args.command is None else args.handler(args)
    except UsageError as exc:
        print(json.dumps({"error": {"code": "usage", "message": str(exc)}}))
        return 2
    except StateError as exc:
        print(json.dumps({"error": {"code": exc.code, "message": exc.message}}))
        return 1
    print(json.dumps(out, allow_nan=False))
    return 0


def write_new_json(path, data):
    """Write `data` as indented JSON to `path`, which must not exist (never overwritten).

    The file appears complete or not at all: it is written to a temporary file in the same
    directory and hard-linked into place, which fails if `path` already exists.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise StateError(
                "output_exists", f"{path} already exists; refusing to overwrite it"
            ) from None
    finally:
        os.unlink(tmp)


def read_json(path, code):
    """Parsed JSON at `path`; StateError(code) if it is missing or not JSON."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise StateError(code, f"{path} does not exist") from None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StateError(code, f"{path} is not readable JSON: {exc}") from None


def refuse_existing(path):
    """Fail before any work when an output file is already there."""
    if Path(path).exists():
        raise StateError("output_exists", f"{path} already exists; refusing to overwrite it")


def stderr_stdout():
    """Context manager sending stdout to stderr: in-process scripts must not mix their
    output into the tool's single JSON object."""
    return redirect_stdout(sys.stderr)
