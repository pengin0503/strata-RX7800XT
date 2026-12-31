"""Is a program of one of Strata's own folders running (an engine package, a Control bundle, a shape engine)?  Local only.

A folder in use is never removed: on Windows the removal would take its libraries from under the running engine.  (This was
dsv41_paths.in_use; it never depended on DeepSeek's engine, and every package folder kind uses it.)
"""
from __future__ import annotations

import os
from pathlib import Path


def in_use_folders(folders) -> set[str]:
    """Resolve all busy folders in one process-table walk. Match components, not string prefixes."""
    pending = {os.path.normcase(os.path.abspath(f)) for f in folders if f}
    if not pending:
        return set()
    try:
        import psutil
    except ImportError:
        return set()
    used = set()
    for process in psutil.process_iter(["exe", "cwd"]):
        try:
            for where in (process.info.get("exe"), process.info.get("cwd")):
                if not where:
                    continue
                path = os.path.normcase(os.path.abspath(where))
                # Walk ancestors once rather than compare every folder for every process.
                while path:
                    if path in pending:
                        used.add(path)
                        pending.remove(path)
                        if not pending:
                            return used
                    parent = os.path.dirname(path)
                    if parent == path:
                        break
                    path = parent
        except (psutil.Error, OSError, ValueError):
            continue
    return used


def in_use(folder) -> bool:
    return bool(in_use_folders([folder]))
