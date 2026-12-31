"""Resumable large-scale labelling: many glaciers, one at a time, safe to stop and restart.

Unlike run_labeling.py (which keeps everything in memory and writes at the end), each
glacier is written as soon as it finishes, and glaciers already done are skipped, so a
crash or a lost connection costs at most the glacier in progress.

  # all test glaciers, then a region-stratified sample of 300 train glaciers
  python run_batch.py --run output/batch_v1 --split test
  python run_batch.py --run output/batch_v1 --split train --limit 300
  # rebuild the combined tables, gallery and review sheets from what is done so far
  python run_batch.py --run output/batch_v1 --finalize --review-sample 150

Per glacier (output/<run>/glaciers/<glims_id>/): ground_truth.json, masks.npz, figures,
labels.jsonl (its windows), epochs.json, DONE (or FAILED with the error).
Windows per glacier: the full record plus --windows random sub-windows, seeded from the
glacier id so a rerun gives the same windows.

--prune-cache deletes the scene chips that were not selected as an epoch, after the
figures are drawn (~85 % of the cache). Changing scene-selection thresholds later then
needs a re-download of that glacier; measurement thresholds still work from the masks.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from glacier_gt import CLASSES  # noqa: E402
from glacier_gt.catalog import load_manifest  # noqa: E402
from glacier_gt.config import load_config  # noqa: E402
from glacier_gt.figures import class_gallery, window_figure  # noqa: E402
from glacier_gt.labels import sample_windows  # noqa: E402
from glacier_gt.pipeline import build_glacier  # noqa: E402
from glacier_gt.review import build_review_sheet  # noqa: E402

TIER_RANK = {"A": 0, "B": 1, "C": 2, "-": 3}
NET_HOST = "planetarycomputer.microsoft.com"
# substrings of the errors a dropped / flaky connection produces (requests, urllib3, rasterio
# over HTTP, pystac-client); anything else is a real failure and is recorded at once
NET_MARKERS = ("getaddrinfo", "NameResolutionError", "Max retries exceeded", "ConnectionError",
               "Connection aborted", "Connection reset", "RemoteDisconnected", "timed out",
               "Temporary failure in name resolution", "Reading the request", "CURL error",
               "HTTP response code: 5", "incomplete download")


def is_network_error(e: BaseException) -> bool:
    seen = set()
    while e is not None and id(e) not in seen:
        seen.add(id(e))
        text = f"{type(e).__name__}: {e}"
        if any(m in text for m in NET_MARKERS):
            return True
        e = e.__cause__ or e.__context__
    return False


def internet_up(host: str = NET_HOST, timeout: float = 5.0) -> bool:
    import socket
    try:
        with socket.create_connection((host, 443), timeout=timeout):
            return True
    except OSError:
        return False


def wait_for_internet(max_hours: float, every: float = 30.0) -> bool:
    """Block until the imagery server is reachable again (True) or max_hours pass (False)."""
    t0 = time.time()
    if internet_up():
        return True
    print(f"  connection down; waiting for {NET_HOST} (up to {max_hours:g} h) ...", flush=True)
    while time.time() - t0 < 3600 * max_hours:
        time.sleep(every)
        if internet_up():
            print(f"  connection back after {(time.time() - t0) / 60:.0f} min", flush=True)
            return True
    return False


def zone(lon: float) -> str:
    """Coarse region used only to stratify the sample (the dataset is Alps/Caucasus/C. Asia)."""
    return "alps" if lon < 20 else "caucasus" if lon < 50 else "central_asia"


def glacier_seed(gid: str, seed: int) -> int:
    return int(hashlib.sha1(f"{gid}:{seed}".encode()).hexdigest()[:8], 16)


def pick(cfg, split: str | None, limit: int | None, seed: int) -> list[str]:
    """Glaciers of a split; with --limit, a sample stratified by zone (proportional)."""
    man = load_manifest(cfg)
    ids = sorted(g for g, v in man.items() if split is None or v.get("split") == split)
    if not limit or limit >= len(ids):
        return ids
    rng = np.random.default_rng(seed)
    by_zone: dict[str, list[str]] = {}
    for g in ids:
        by_zone.setdefault(zone(man[g]["centroid"][0]), []).append(g)
    out = []
    for z, gs in sorted(by_zone.items()):
        k = max(1, round(limit * len(gs) / len(ids)))
        out += sorted(rng.choice(gs, size=min(k, len(gs)), replace=False).tolist())
    return sorted(out)[:limit] if len(out) > limit else sorted(out)


def prune_cache(gt) -> int:
    keep = {Path(e.path).name for e in gt.epochs if getattr(e, "path", None)}
    scenes = Path(gt.cfg.paths.cache) / gt.info.glims_id / "scenes"
    freed = 0
    for f in scenes.glob("*.npz"):
        if f.name not in keep:
            freed += f.stat().st_size
            f.unlink()
    return freed


class IncompleteDownload(RuntimeError):
    """Some candidate scenes failed to download (acquire.py records these per scene and goes
    on, so without this check a glacier labelled during a connection drop would silently be
    labelled from a fraction of its imagery)."""


def do_glacier(gid: str, cfg, root: Path, n_windows: int, seed: int, prune: bool,
               allow_fetch_errors: bool = False) -> dict:
    gdir = root / "glaciers" / gid
    gt = build_glacier(gid, cfg)
    n_fetch = sum(m.status == "fetch_error" for m in gt.measurements)
    if n_fetch and not allow_fetch_errors:
        raise IncompleteDownload(f"incomplete download: {n_fetch}/{len(gt.measurements)} "
                                 f"scenes failed to fetch (connection)")
    gt.save(gdir)
    rng = np.random.default_rng(glacier_seed(gid, seed))
    recs = []
    for i, (y0, y1) in enumerate(sample_windows(gt.years, n_windows, rng)):
        rec = gt.label(y0, y1)
        rec["window_kind"] = "full" if i == 0 else "sub"   # sample_windows puts the full record first
        if n_fetch:
            rec.setdefault("flags", []).append(f"fetch_errors({n_fetch})")
        rec["figure"] = window_figure(gt.info, gt.epochs, gt.masks, gt.regions, rec,
                                      gdir / f"fig_{y0}_{y1}")
        recs.append(rec)
    with open(gdir / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=float) + "\n")
    epochs = [{"glims_id": gid, "region": gt.info.region, "split": gt.info.split,
               **{k: v for k, v in asdict(e).items() if k != "component_areas"}}
              for e in gt.epochs]
    (gdir / "epochs.json").write_text(json.dumps(epochs, default=float), encoding="utf-8")
    freed = prune_cache(gt) if prune else 0
    return {"windows": len(recs), "labels": [r["primary_label"] for r in recs],
            "tiers": [r["auto_tier"] for r in recs], "freed_mb": round(freed / 1e6, 1),
            "fetch_errors": n_fetch}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def window_coverage(rec: dict, epochs_by_gid: dict) -> float | None:
    """Median S2 outline coverage over the window's usable epochs (None: no usable epoch)."""
    cov = [float(e.get("outline_coverage") or 0.0) for e in epochs_by_gid.get(rec["glims_id"], [])
           if e.get("status") == "ok" and rec["start_year"] <= int(e["year"]) <= rec["end_year"]]
    return float(np.median(cov)) if cov else None


def finalize(root: Path, cfg, review_sample: int, seed: int, review_split: str | None = "test",
             review_min_coverage: float = 0.2) -> None:
    """Combine per-glacier outputs; gallery and blind review sheet on a stratified sample.

    The review sample is drawn from ``review_split`` (default test: the human labels then
    form a verified TEST set) and skips windows whose ice the S2 mask barely sees (outline
    coverage < ``review_min_coverage``), the same QC the downstream probe applies."""
    done = sorted(p.parent for p in (root / "glaciers").glob("*/DONE"))
    failed = sorted(p.parent.name for p in (root / "glaciers").glob("*/FAILED"))
    recs, epochs, val = [], [], []
    for g in done:
        recs += [json.loads(l) for l in open(g / "labels.jsonl", encoding="utf-8")]
        epochs += json.loads((g / "epochs.json").read_text(encoding="utf-8"))
        val += json.loads((g / "ground_truth.json").read_text(encoding="utf-8"))["glims_validation"]
    with open(root / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, default=float) + "\n")
    write_csv(root / "epochs.csv", [{k: v for k, v in e.items() if k != "path"} for e in epochs])
    write_csv(root / "glims_validation.csv", val)

    # Review sample: stratified by label so rare classes are not drowned by Retreat/Stable.
    rng = np.random.default_rng(seed)
    ep_by: dict[str, list[dict]] = {}
    for e in epochs:
        ep_by.setdefault(e["glims_id"], []).append(e)
    pool = [r for r in recs if (review_split is None or r["split"] == review_split)
            and (window_coverage(r, ep_by) or 0.0) >= review_min_coverage]
    by_label: dict[str, list[dict]] = {}
    for r in pool:
        by_label.setdefault(r["primary_label"], []).append(r)
    sample = []
    if pool and review_sample:
        per = max(1, review_sample // max(1, len(by_label)))
        for lab, rs in sorted(by_label.items()):
            idx = rng.choice(len(rs), size=min(per, len(rs)), replace=False)
            sample += [rs[i] for i in sorted(idx)]
        if len(sample) < review_sample:      # top up proportionally from what is left
            rest = [r for r in pool if r not in sample]
            idx = rng.choice(len(rest), size=min(review_sample - len(sample), len(rest)), replace=False)
            sample += [rest[i] for i in sorted(idx)]
        # The sheets link figures by path relative to their own folder, so they live in root.
        with open(root / "review_sample.jsonl", "w", encoding="utf-8") as f:
            for r in sample:
                f.write(json.dumps(r, default=float) + "\n")
        build_review_sheet(sample, root, blind=True)
        build_review_sheet(sample, root, blind=False)

    summary = {
        "glaciers_done": len(done), "glaciers_failed": failed, "n_windows": len(recs),
        "labels": {k: sum(r["primary_label"] == k for r in recs)
                   for k in CLASSES + ["Ambiguous", "Insufficient"]},
        "tiers": {k: sum(r["auto_tier"] == k for r in recs) for k in "ABC-"},
        "by_split": {s: {k: sum(r["primary_label"] == k and r["split"] == s for r in recs)
                         for k in CLASSES + ["Ambiguous", "Insufficient"]} for s in ("train", "test")},
        "full_record_labels": {k: sum(r["primary_label"] == k for r in recs
                                      if r.get("window_kind") == "full")
                               for k in CLASSES + ["Ambiguous", "Insufficient"]},
        "glims_validation": {"n": len(val), "median_iou": float(np.median(
            [v["iou"] for v in val if v["iou"] is not None])) if val else None},
        "review_sample": len(sample),
        "review_pool": {"split": review_split, "min_coverage": review_min_coverage,
                        "n": len(pool),
                        "labels": dict(sorted(Counter(r["primary_label"] for r in sample).items()))},
    }
    (root / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run", required=True, help="run directory (reused to resume)")
    ap.add_argument("--split", choices=["train", "test"], default=None)
    ap.add_argument("--glims-id", nargs="*", help="explicit glaciers instead of a split")
    ap.add_argument("--limit", type=int, default=None, help="zone-stratified sample of this size")
    ap.add_argument("--windows", type=int, default=3, help="random sub-windows per glacier (+ full record)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--prune-cache", action="store_true")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--max-hours", type=float, default=None, help="stop starting new glaciers after this")
    ap.add_argument("--finalize", action="store_true", help="only rebuild combined outputs")
    ap.add_argument("--review-sample", type=int, default=150)
    ap.add_argument("--review-split", default="test", help="'test', 'train' or 'all'")
    ap.add_argument("--review-min-coverage", type=float, default=0.2)
    ap.add_argument("--redo-incomplete", action="store_true",
                    help="re-run finished glaciers whose saved candidates include fetch errors "
                         "(implies --retry-failed)")
    ap.add_argument("--net-retries", type=int, default=3,
                    help="on a network error, wait for the connection and retry this often")
    ap.add_argument("--net-wait-hours", type=float, default=6.0,
                    help="longest to wait for the connection before recording the failure")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(args.run)
    (root / "glaciers").mkdir(parents=True, exist_ok=True)
    if args.finalize:
        finalize(root, cfg, args.review_sample, args.seed,
                 None if args.review_split == 'all' else args.review_split,
                 args.review_min_coverage)
        return

    gids = args.glims_id or pick(cfg, args.split, args.limit, args.seed)
    if args.redo_incomplete:
        # glaciers finished before the download check existed may have missing scenes
        n = 0
        for g in gids:
            gdir = root / "glaciers" / g
            if (gdir / "DONE").exists() and (gdir / "ground_truth.json").exists():
                cands = json.loads((gdir / "ground_truth.json").read_text())["candidates"]
                bad = sum(c.get("status") == "fetch_error" for c in cands)
                if bad:
                    (gdir / "DONE").unlink()
                    (gdir / "FAILED").write_text(f"IncompleteDownload: incomplete download: "
                                                 f"{bad}/{len(cands)} scenes (found later)\n")
                    n += 1
        print(f"--redo-incomplete: {n} finished glaciers had missing scenes -> redo", flush=True)
        args.retry_failed = True
    todo = [g for g in gids if not (root / "glaciers" / g / "DONE").exists()
            and (args.retry_failed or not (root / "glaciers" / g / "FAILED").exists())]
    print(f"run {root}: {len(gids)} glaciers selected, {len(gids) - len(todo)} already done/failed, "
          f"{len(todo)} to do", flush=True)
    t_start = time.time()
    times = []
    log = open(root / "batch_log.jsonl", "a", encoding="utf-8")
    for k, gid in enumerate(todo):
        if args.max_hours and time.time() - t_start > 3600 * args.max_hours:
            print(f"--max-hours reached after {k} glaciers", flush=True)
            break
        gdir = root / "glaciers" / gid
        gdir.mkdir(parents=True, exist_ok=True)
        (gdir / "FAILED").unlink(missing_ok=True)
        t0 = time.time()
        for attempt in range(args.net_retries + 1):
            try:
                # last attempt: accept a few unfetchable scenes (flagged) rather than fail
                info = do_glacier(gid, cfg, root, args.windows, args.seed, args.prune_cache,
                                  allow_fetch_errors=attempt == args.net_retries)
                (gdir / "DONE").write_text("ok")
                (gdir / "FAILED").unlink(missing_ok=True)   # left by an earlier attempt
                status = "done"
                break
            except Exception as e:  # keep going; record the failure
                (gdir / "FAILED").write_text(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
                info, status = {"error": f"{type(e).__name__}: {e}"}, "failed"
                # a dropped connection is not the glacier's fault: wait for it, then retry
                # (scenes already downloaded stay cached, so a retry resumes, not restarts)
                if (attempt < args.net_retries and is_network_error(e)
                        and wait_for_internet(args.net_wait_hours)):
                    print(f"  {gid}: network error, retry {attempt + 1}/{args.net_retries}",
                          flush=True)
                    continue
                break
        dt = time.time() - t0
        times.append(dt)
        log.write(json.dumps({"glims_id": gid, "status": status, "seconds": round(dt, 1), **info}) + "\n")
        log.flush()
        eta = np.median(times) * (len(todo) - k - 1) / 3600
        print(f"[{k + 1}/{len(todo)}] {gid} {status} in {dt:.0f}s | "
              f"{info.get('labels', info.get('error'))} | ETA {eta:.1f} h", flush=True)
    log.close()
    finalize(root, cfg, args.review_sample, args.seed,
                 None if args.review_split == 'all' else args.review_split,
                 args.review_min_coverage)


if __name__ == "__main__":
    main()
