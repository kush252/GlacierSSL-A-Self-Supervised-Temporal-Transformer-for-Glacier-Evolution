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


def do_glacier(gid: str, cfg, root: Path, n_windows: int, seed: int, prune: bool) -> dict:
    gdir = root / "glaciers" / gid
    gt = build_glacier(gid, cfg)
    gt.save(gdir)
    rng = np.random.default_rng(glacier_seed(gid, seed))
    recs = []
    for i, (y0, y1) in enumerate(sample_windows(gt.years, n_windows, rng)):
        rec = gt.label(y0, y1)
        rec["window_kind"] = "full" if i == 0 else "sub"   # sample_windows puts the full record first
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
            "tiers": [r["auto_tier"] for r in recs], "freed_mb": round(freed / 1e6, 1)}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def finalize(root: Path, cfg, review_sample: int, seed: int) -> None:
    """Combine per-glacier outputs; gallery and blind review sheet on a stratified sample."""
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
    by_label: dict[str, list[dict]] = {}
    for r in recs:
        by_label.setdefault(r["primary_label"], []).append(r)
    sample = []
    if recs and review_sample:
        per = max(1, review_sample // max(1, len(by_label)))
        for lab, rs in sorted(by_label.items()):
            idx = rng.choice(len(rs), size=min(per, len(rs)), replace=False)
            sample += [rs[i] for i in sorted(idx)]
        if len(sample) < review_sample:      # top up proportionally from what is left
            rest = [r for r in recs if r not in sample]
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
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = Path(args.run)
    (root / "glaciers").mkdir(parents=True, exist_ok=True)
    if args.finalize:
        finalize(root, cfg, args.review_sample, args.seed)
        return

    gids = args.glims_id or pick(cfg, args.split, args.limit, args.seed)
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
        try:
            info = do_glacier(gid, cfg, root, args.windows, args.seed, args.prune_cache)
            (gdir / "DONE").write_text("ok")
            status = "done"
        except Exception as e:  # keep going; record the failure
            (gdir / "FAILED").write_text(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")
            info, status = {"error": f"{type(e).__name__}: {e}"}, "failed"
        dt = time.time() - t0
        times.append(dt)
        log.write(json.dumps({"glims_id": gid, "status": status, "seconds": round(dt, 1), **info}) + "\n")
        log.flush()
        eta = np.median(times) * (len(todo) - k - 1) / 3600
        print(f"[{k + 1}/{len(todo)}] {gid} {status} in {dt:.0f}s | "
              f"{info.get('labels', info.get('error'))} | ETA {eta:.1f} h", flush=True)
    log.close()
    finalize(root, cfg, args.review_sample, args.seed)


if __name__ == "__main__":
    main()
