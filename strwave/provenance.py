"""Commit and tree state of a run, taken when the run STARTS.

The code that runs is the code on disk when the modules are imported, so the
commit must be read at the start.  ``finish`` re-reads HEAD at the end and
records it as well if it moved during the run.
"""

import os
import subprocess

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _git(*args):
    return subprocess.run(["git", "-C", REPO, *args], capture_output=True,
                          text=True).stdout.strip()


def start():
    return {"commit": _git("rev-parse", "HEAD"),
            "tree_dirty": bool(_git("status", "--porcelain", "strwave", "scripts")),
            "commit_read": "at the start of the run"}


def finish(rec):
    out = dict(rec)
    end = _git("rev-parse", "HEAD")
    if end != rec["commit"]:
        out["commit_at_end_differs"] = end
    return out
