"""Run provenance: code identity + environment, stamped into every run bundle.

A confirmatory result is only as trustworthy as our ability to say *exactly*
what produced it (charter §2.9, ROADMAP P0-6). This module collects the git
commit, whether the working tree was dirty, the interpreter / OS, and the
versions of the libraries that affect numerics — so any committed run can be
traced back to an exact code state and environment.

Torch-free: library versions are probed lazily and best-effort, so importing
this module never drags in torch/numpy.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone


def _git(*args: str) -> str | None:
    """Run a git command from the repo; return stripped stdout or None on failure."""
    try:
        out = subprocess.check_output(
            ["git", *args], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip()
    except Exception:
        return None


def git_sha() -> str | None:
    """The current commit's full SHA, or None if not in a git repo."""
    return _git("rev-parse", "HEAD")


def git_dirty() -> bool | None:
    """True if the working tree has uncommitted changes; None if git is unavailable.

    A dirty tree means the committed SHA does NOT fully describe the code that
    ran — confirmatory runs must flag this so the result is not mistaken for
    reproducible-from-commit.
    """
    status = _git("status", "--porcelain")
    if status is None:
        return None
    return bool(status)


def _lib_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", None)
    except Exception:
        return None


def provenance(extra: dict | None = None) -> dict:
    """A JSON-serializable provenance block for the current run.

    Includes the git SHA + dirty flag, a UTC timestamp, the interpreter/OS, and
    the versions of numpy/torch. `extra` (e.g. the run seed and determinism
    flag) is merged in so the block fully pins the run.
    """
    block = {
        "git_sha": git_sha(),
        "git_dirty": git_dirty(),
        "utc_time": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": _lib_version("numpy"),
        "torch": _lib_version("torch"),
    }
    if extra:
        block.update(extra)
    return block


def provenance_line(block: dict) -> str:
    """A compact one-line human summary of a provenance block for run logs."""
    sha = (block.get("git_sha") or "?")[:10]
    dirty = block.get("git_dirty")
    dirty_tag = "DIRTY" if dirty else ("clean" if dirty is False else "no-git")
    return (f"provenance: {sha} ({dirty_tag})  torch={block.get('torch')}  "
            f"numpy={block.get('numpy')}  py={block.get('python')}  "
            f"{block.get('utc_time')}")


def warn_or_abort_if_dirty(block: dict, *, writing_bundle: bool = False,
                           allow_dirty: bool = False) -> None:
    """Print the standard DIRTY-tree warning and, when a confirmatory bundle would
    be written, FAIL FAST (exit 2) unless `allow_dirty`.

    A dirty tree means the committed SHA does not describe the code that ran, so a
    bundle produced from it is not reproducible-from-commit (charter §2.9). Aborting
    before the (often multi-hour) run is far cheaper than discovering the
    non-reproducibility post-hoc via `tools/check_bundle.py`. Pass `allow_dirty`
    (CLI `--allow-dirty`) for an explicitly non-confirmatory / product run.
    """
    if not block.get("git_dirty"):
        return
    print("  WARNING: working tree is DIRTY - this run is NOT reproducible from the "
          "committed SHA (charter 2.9).", flush=True)
    if writing_bundle and not allow_dirty:
        print("  ABORTING: refusing to write a non-reproducible bundle from a DIRTY "
              "tree. Commit or stash first, or pass --allow-dirty for a "
              "non-confirmatory / product run.", flush=True)
        sys.exit(2)
