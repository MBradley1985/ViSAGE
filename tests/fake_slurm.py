"""A stand-in Slurm for the HPC tests: sinfo, sacctmgr, sbatch, squeue and
sacct as small scripts that answer like a two-partition cluster and log
every call, so ViSAGE's HPC side runs end to end without a cluster.

sbatch hands out job IDs from 1001 and records its arguments (one call a
line, tab-separated) in ``<dir>/sbatch.log``.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

PARTITIONS = (
    "skylake*|7-00:00:00|32|190000|(null)\n"
    "milan|7-00:00:00|64|500000|(null)\n"
    "gpu|2-00:00:00|32|380000|gpu:a100:2\n"
)

_SCRIPTS = {
    "sinfo": f"""#!/bin/sh
case "$*" in
  *--version*) echo "slurm 24.05.1" ;;
  *) printf '{PARTITIONS}' ;;
esac
""",
    "sacctmgr": """#!/bin/sh
echo oz004
""",
    "sbatch": """#!/bin/sh
here="$(dirname "$0")"
n=$(cat "$here/next_id" 2>/dev/null || echo 1001)
echo $((n + 1)) > "$here/next_id"
printf '%s\\n' "$*" | tr ' ' '\\t' >> "$here/sbatch.log"
for a in "$@"; do last="$a"; done
bash -n "$last" || { echo "sbatch: bad script $last" >&2; exit 1; }
echo "$n"
""",
    "squeue": """#!/bin/sh
case "$*" in
  *%N*) echo fakenode7 ;;
  *) for id in $(echo "$*" | sed -n 's/.*-j \\([0-9,]*\\).*/\\1/p' | tr ',' ' '); do
       echo "$id|PENDING"; done ;;
esac
""",
    "sacct": """#!/bin/sh
exit 0
""",
}


def install(folder: Path) -> Path:
    """Write the fake commands into `folder`; returns it (put it first on
    PATH)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in _SCRIPTS.items():
        p = folder / name
        p.write_text(text)
        p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return folder


def env(folder: Path, **extra) -> dict:
    """The environment with the fake Slurm first on PATH."""
    out = dict(os.environ)
    out["PATH"] = str(folder) + os.pathsep + out.get("PATH", "")
    out.update({k: str(v) for k, v in extra.items()})
    return out


def submissions(folder: Path) -> list[list[str]]:
    """Each sbatch call's arguments, in order."""
    log = Path(folder) / "sbatch.log"
    if not log.is_file():
        return []
    return [line.split("\t") for line in log.read_text().splitlines()]
