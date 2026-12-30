r"""Live progress display for a run_batch.py labelling run.

    ..\..\venv\Scripts\python.exe progress.py               # output/batch_v1, refresh 30 s
    ..\..\venv\Scripts\python.exe progress.py --once        # print once and exit

Counts DONE / FAILED markers under <run>/glaciers and reads the latest "[i/N] ... ETA" line
of every <run>_*.log next to the run folder. Read-only: safe to run while labelling is going.
Ctrl+C to quit.
"""
from __future__ import annotations

import argparse
import re
import time
from datetime import datetime
from pathlib import Path

LINE = re.compile(r"^\[(\d+)/(\d+)\] (\S+) (done|FAILED)[^|]*(?:\|.*)?ETA ([\d.]+) h")


def bar(frac: float, width: int = 40) -> str:
    n = int(round(frac * width))
    return "#" * n + "-" * (width - n)


def last_progress(log: Path):
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for ln in reversed(lines):
        m = LINE.match(ln)
        if m:
            i, n, _, _, eta = m.groups()
            return int(i), int(n), float(eta)
    return None


def snapshot(run: Path, total: int, logs_running: dict) -> str:
    gdirs = [d for d in (run / "glaciers").glob("*") if d.is_dir()]
    done = sum((d / "DONE").exists() for d in gdirs)
    failed = sum((d / "FAILED").exists() for d in gdirs)
    out = [f"Glacier labelling - {run.name}    {datetime.now():%d %b %H:%M:%S}", ""]
    out.append(f"  overall  [{bar(done / total)}] {done}/{total}  ({100 * done / total:.0f} %)")
    out.append(f"           failed (to retry): {failed}")
    out.append("")
    for log in sorted(run.parent.glob(f"{run.name}_*.log")):
        p = last_progress(log)
        if p is None:
            continue
        i, n, eta = p
        age = time.time() - log.stat().st_mtime
        state = "finished" if i >= n else ("running" if age < 900 else f"idle {age / 60:.0f} min")
        name = log.stem.replace(run.name + "_", "")
        eta_s = "" if i >= n else f"  ETA {eta:.1f} h"
        out.append(f"  {name:<12} [{bar(i / n, 25)}] {i}/{n}  {state}{eta_s}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="output/batch_v1")
    ap.add_argument("--total", type=int, default=670, help="glaciers expected (370 test + 300 train)")
    ap.add_argument("--every", type=float, default=30, help="refresh seconds")
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    run = Path(a.run)
    while True:
        text = snapshot(run, a.total, {})
        if a.once:
            print(text)
            return
        print("\033[2J\033[H" + text + "\n\n  (refreshes every %ds - Ctrl+C to quit)" % a.every, flush=True)
        try:
            time.sleep(a.every)
        except KeyboardInterrupt:
            return


if __name__ == "__main__":
    main()
