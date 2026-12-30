"""Downstream event probe: do frozen GlacierSSL embeddings recognise glacier events?

The labels come from the independent labelling pipeline (``pipelines/event_labeling``:
native 10 m Sentinel-2 end-of-ablation scenes, area / terminus-DEM / GLIMS evidence). Each
label is a WINDOW [start_year, end_year] of one glacier. Here every window is cut out of
that glacier's SSL sequence (all timesteps whose year falls in the window, so T = 8..36,
variable length, exactly as the model was trained to accept), passed through the FROZEN
backbone, and a linear probe is fitted on train-split glaciers and scored on test-split
glaciers (glaciers never overlap; the probe never sees a test glacier).

Stages
    labels   batch run folder -> slim label file (src/artifacts/labels/events_<name>.jsonl)
    extract  frozen features for every labelled window, every model  (GPU; Kaggle)
    probe    linear probes + bootstrap CIs + REPORT.md                 (CPU; anywhere)
    all      extract then probe

    python src/scripts/eval_events.py --stage labels --batch-run pipelines/event_labeling/output/batch_v1
    python src/scripts/eval_events.py --stage all --ckpt <ckpt_latest.pt> --device cuda \\
        --labels src/artifacts/labels/events_v1.jsonl --pretrained-ckpt <Prithvi.pt>
    python src/scripts/eval_events.py --stage probe --features <out>/event_features.pt

Models: student / teacher (checkpoint), random (same architecture, fresh weights) and
pretrained (Prithvi ViT, untrained HPE/TET). Model-free controls: raw pixels (window-mean
thumbnails), and metadata only (window length; + glacier area / location) -- the latter
says how much of a score is just "longer windows retreat more".

Feature views, per model (all D-dim, D = embed dim):
    ts_diff   mean timestamp_out of the window's LAST usable year minus its FIRST usable
              year. Each year holds all four seasons, so the annual mean cancels the
              seasonal cycle that dominates the raw embedding.          (primary, fixed
              before any result was seen)
    seq       sequence_out (context token) of the window
    ts_mean   mean timestamp_out over the window
    vis_diff  same annual difference on visual_pool (ViT+HPE, BEFORE any temporal
              encoding): what the temporal transformer adds is ts_diff - vis_diff
Raw-pixel views: pix_diff (8x8x6 annual-mean thumbnail difference), pix_stats (per-band
annual means of the first / last year and their difference).

Tasks (test split; 95 % CIs by resampling test GLACIERS, paired across feature sets):
    event         Retreat / Stable / Advance / Fragmentation, macro-F1 + balanced accuracy
    retreat       Retreat vs Stable, AUROC
    area_change   ridge regression on the primary area line's relative change, Spearman
Ambiguous and Insufficient windows are never trained or scored on; Disappearance is kept
only if it has enough examples (``--min-class``). Default tiers: A and B (C reported too).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVENT_CLASSES = ["Retreat", "Stable", "Advance", "Fragmentation", "Disappearance"]
NEVER_SCORED = {"Ambiguous", "Insufficient"}
MODEL_VIEWS = ["ts_diff", "seq", "ts_mean", "vis_diff"]
PIXEL_VIEWS = ["pix_diff", "pix_stats"]
META_VIEWS = ["meta_len", "meta_all"]
PRIMARY = "ts_diff"
LENGTH_BINS = [(2, 3), (4, 6), (7, 9)]


def zone(lon: float) -> str:
    return "alps" if lon < 20 else ("caucasus" if lon < 50 else "central_asia")


# =========================================================================== labels
def export_labels(batch_run: Path, out: Path) -> list[dict]:
    """Slim, self-contained label file (small enough to commit, so Kaggle gets it by clone)."""
    rows = []
    gdirs = sorted(d for d in (batch_run / "glaciers").glob("*") if (d / "DONE").exists())
    for d in gdirs:
        ep = []
        if (d / "epochs.json").exists():
            ep = [e for e in json.loads((d / "epochs.json").read_text(encoding="utf-8"))
                  if e.get("status") == "ok"]
        for line in open(d / "labels.jsonl", encoding="utf-8"):
            r = json.loads(line)
            ev = r.get("evidence") or {}
            area = ev.get("area_ratio") or {}
            cov = [float(e.get("outline_coverage") or 0.0) for e in ep
                   if int(r["start_year"]) <= int(e["year"]) <= int(r["end_year"])]
            rows.append({
                "window_id": r["window_id"], "glims_id": r["glims_id"], "split": r["split"],
                "region": r.get("region"), "start_year": int(r["start_year"]),
                "end_year": int(r["end_year"]), "length_years": int(r["length_years"]),
                "n_valid": int(r.get("n_valid") or 0), "window_kind": r.get("window_kind"),
                "label": r["primary_label"], "tier": r.get("auto_tier"),
                "agree": r.get("agree"), "against": r.get("against"),
                "flags": r.get("flags"),
                "area_rel_change": area.get("rel_change"),
                "area_delta_km2": area.get("delta"),
                "area_significant": area.get("significant"),
                # median fraction of the GLIMS outline the S2 ice mask sees in the window's
                # usable epochs; ~0 = debris-covered / already-gone ice the mask cannot see
                "outline_coverage": float(np.median(cov)) if cov else None,
            })
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_by = Counter((r["split"], r["label"]) for r in rows)
    print(f"{len(gdirs)} glaciers, {len(rows)} windows -> {out}")
    for split in ("train", "test"):
        print(f"  {split}: " + ", ".join(f"{k[1]} {v}" for k, v in sorted(n_by.items())
                                         if k[0] == split))
    return rows


def load_human(path: Path) -> dict[str, str]:
    """window_id -> reviewer consensus label (windows where every reviewer agreed)."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        labs = {v.get("label") for v in (r.get("reviews") or {}).values()}
        if len(labs) == 1:
            out[r["window_id"]] = labs.pop()
    print(f"human consensus labels: {len(out)} windows")
    return out


def load_labels(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


# =========================================================================== extract
def window_indices(years: np.ndarray, usable: np.ndarray, y0: int, y1: int):
    """Timesteps of [y0, y1] fed to the model (usable only, as the training mask does),
    and the first / last usable year inside the window (for the annual differences)."""
    inside = (years >= y0) & (years <= y1)
    idx = np.flatnonzero(inside & usable)
    if len(idx) < 2:                       # almost never: fall back to every timestep
        idx = np.flatnonzero(inside)
    yrs = sorted(set(years[idx].tolist()))
    return idx, yrs[0], yrs[-1]


def annual_mean(x: np.ndarray, years: np.ndarray, idx: np.ndarray, y: int) -> np.ndarray:
    sel = idx[years[idx] == y]
    return x[sel].mean(0)


def pixel_views(thumb: np.ndarray, tvalid: np.ndarray, years, idx, ya, yb) -> dict:
    """thumb (T,6,32,32) normalised reflectance; tvalid (T,32,32) bool."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(thumb.astype(np.float32))
    v = torch.from_numpy(tvalid.astype(np.float32)).unsqueeze(1)
    t8 = (F.adaptive_avg_pool2d(t * v, 8) / F.adaptive_avg_pool2d(v, 8).clamp(min=1e-6))
    t8 = t8.numpy()                                                    # (T,6,8,8)
    vv = tvalid.reshape(len(tvalid), -1).astype(np.float32)
    band = (thumb.reshape(len(thumb), 6, -1) * vv[:, None]).sum(-1) / np.maximum(
        vv.sum(-1)[:, None], 1.0)                                      # (T,6)
    a8, b8 = annual_mean(t8, years, idx, ya), annual_mean(t8, years, idx, yb)
    ab, bb = annual_mean(band, years, idx, ya), annual_mean(band, years, idx, yb)
    return {"pix_diff": (b8 - a8).reshape(-1),
            "pix_stats": np.concatenate([ab, bb, bb - ab])}


def extract(args, labels: list[dict], out_dir: Path) -> Path:
    import torch
    from glacier_ssl.config import load_config
    from glacier_ssl.data.manifest import load_manifest
    from glacier_ssl.data.sampling import elapsed_years_from_dates
    from glacier_ssl.eval import extract as ex
    from glacier_ssl.train.accel import amp_settings, resolve_device
    from glacier_ssl.utils.seed import seed_everything

    seed_everything(args.seed)
    device = resolve_device(args.device)
    bundle = ex.load_bundle(args.ckpt)
    cfg = bundle["cfg"]
    if args.config:
        local = load_config(args.config)
        for key in ("data.data_root", "train.amp", "train.amp_dtype"):
            val = local.get(key, None)
            if val is not None:
                cfg.set(key, val)
    if args.data_root:
        cfg.set("data.data_root", None if args.data_root == "project" else args.data_root)
    if args.pretrained_ckpt:
        cfg.set("vit.pretrained_ckpt", args.pretrained_ckpt)
    cfg.set("eval.workers", args.workers)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if "pretrained" in models and not (cfg.get("vit.pretrained_ckpt")
                                       and Path(str(cfg.get("vit.pretrained_ckpt"))).exists()):
        print("WARNING: no pretrained ViT file found -> skipping the 'pretrained' baseline")
        models.remove("pretrained")

    by_gid = defaultdict(list)
    for i, r in enumerate(labels):
        by_gid[r["glims_id"]].append(i)
    seqs_all = load_manifest(PROJECT_ROOT / str(cfg.data.manifest_path))
    gids = sorted(g for g in by_gid if g in seqs_all)
    missing = sorted(set(by_gid) - set(gids))
    if missing:
        print(f"WARNING: {len(missing)} labelled glaciers not in the SSL manifest (skipped)")
    if args.limit_glaciers:
        rng = np.random.default_rng(args.seed)
        tr = [g for g in gids if seqs_all[g].split == "train"]
        te = [g for g in gids if seqs_all[g].split != "train"]
        k = args.limit_glaciers
        gids = sorted(rng.choice(tr, min(len(tr), k // 2), replace=False).tolist()
                      + rng.choice(te, min(len(te), k - k // 2), replace=False).tolist())
    seqs = [seqs_all[g] for g in gids]
    print(f"extracting {models} for {len(seqs)} glaciers, "
          f"{sum(len(by_gid[g]) for g in gids)} windows, device {device}")

    backbones = ex.build_backbones(cfg, bundle, models, device)
    amp = amp_settings(cfg.get("train.amp", False), cfg.get("train.amp_dtype", "float16"),
                       device)
    loader = ex.build_loader(cfg, PROJECT_ROOT, seqs)
    min_valid = float(cfg.data.min_valid_fraction)

    rows, feats = [], {m: {v: [] for v in MODEL_VIEWS} for m in models}
    pix = {v: [] for v in PIXEL_VIEWS}
    t0 = time.time()
    for k, item in enumerate(loader):
        m = item["meta"]
        gid = m["glims_id"]
        years = np.asarray(m["years"])
        usable = np.asarray(m["valid_frac"]) >= min_valid
        dates = m["dates"]
        imgs = item["imgs"].unsqueeze(0)
        wins = []
        for li in by_gid[gid]:
            r = labels[li]
            idx, ya, yb = window_indices(years, usable, r["start_year"], r["end_year"])
            if ya == yb:
                continue                               # cannot form a difference
            wins.append((li, idx, ya, yb))
        if not wins:
            continue
        thumb = m["thumb"].float().numpy()
        tvalid = m["thumb_valid"].numpy()
        for li, idx, ya, yb in wins:
            r = dict(labels[li])
            r.update({"T": int(len(idx)), "first_year_used": int(ya),
                      "last_year_used": int(yb), "area_km2": float(m["area_km2"] or np.nan),
                      "lat": float(m["lat"]), "lon": float(m["lon"]),
                      "zone": zone(float(m["lon"]))})
            rows.append(r)
            pv = pixel_views(thumb, tvalid, years, idx, ya, yb)
            for v in PIXEL_VIEWS:
                pix[v].append(pv[v].astype(np.float32))
        for name, bb in backbones.items():
            tokens = ex.encode_tokens(bb, imgs, device, amp, args.chunk)   # (1,T,R,D)
            vis_all = tokens[0].float().mean(dim=1).cpu().numpy()          # (T,D)
            for li, idx, ya, yb in wins:
                sub_dates = [date.fromisoformat(dates[i]) for i in idx]
                el = np.asarray(elapsed_years_from_dates(sub_dates), dtype=np.float32)
                out = ex.run_tet(bb, tokens[:, torch.as_tensor(idx)],
                                 [m["seasons"][i] for i in idx], el, device, amp)
                ts = out["timestamp_out"][0].float().cpu().numpy()        # (len(idx),D)
                local_years = years[idx]
                loc = np.arange(len(idx))
                f = feats[name]
                f["ts_diff"].append(annual_mean(ts, local_years, loc, yb)
                                    - annual_mean(ts, local_years, loc, ya))
                f["seq"].append(out["sequence_out"][0].float().cpu().numpy())
                f["ts_mean"].append(ts.mean(0))
                f["vis_diff"].append(annual_mean(vis_all, years, idx, yb)
                                     - annual_mean(vis_all, years, idx, ya))
        if (k + 1) % 10 == 0 or k + 1 == len(seqs):
            rate = (time.time() - t0) / (k + 1)
            print(f"  {k + 1}/{len(seqs)} glaciers ({rate:.1f}s each, "
                  f"~{(len(seqs) - k - 1) * rate / 60:.0f} min left)", flush=True)

    blob = {
        "rows": rows,
        "feats": {n: {v: np.stack(a).astype(np.float16) for v, a in d.items()}
                  for n, d in feats.items()},
        "pixel": {v: np.stack(a).astype(np.float32) for v, a in pix.items()},
        "info": {"ckpt": str(args.ckpt), "step": bundle["step"], "epoch": bundle["epoch"],
                 "models": models, "labels": str(args.labels), "n_glaciers": len(seqs),
                 "min_valid_fraction": min_valid,
                 "time_min": round((time.time() - t0) / 60, 1)},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "event_features.pt"
    torch.save(blob, path)
    print(f"saved {path} ({path.stat().st_size / 1e6:.0f} MB, {len(rows)} windows)")
    return path


# =========================================================================== probe
def meta_views(rows) -> dict:
    L = np.array([[r["length_years"]] for r in rows], dtype=np.float32)
    A = np.array([[r["length_years"], np.log(max(r.get("area_km2") or 1e-3, 1e-3)),
                   r["lat"], r["lon"]] for r in rows], dtype=np.float32)
    return {"meta_len": L, "meta_all": A}


def boot_idx(groups: np.ndarray, n_boot: int, seed: int):
    """Resample whole glaciers; yields index arrays into the scored rows."""
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        yield np.concatenate([members[g] for g in pick])


def fit_classifier(X, y, groups, Cs, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def make(C):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=C, class_weight="balanced", max_iter=3000, random_state=seed))
    n_splits = min(5, len(np.unique(groups)))
    best, best_s = Cs[0], -1.0
    if len(Cs) > 1 and n_splits >= 2:
        for C in Cs:
            s = []
            for tr, va in GroupKFold(n_splits).split(X, y, groups):
                if len(np.unique(y[tr])) < 2:
                    continue
                p = make(C).fit(X[tr], y[tr]).predict(X[va])
                s.append(f1_score(y[va], p, average="macro"))
            if s and np.mean(s) > best_s:
                best, best_s = C, float(np.mean(s))
    return make(best).fit(X, y), best, best_s


def fit_regressor(X, y, groups, alphas):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from glacier_ssl.eval.stats import spearman

    def make(a):
        return make_pipeline(StandardScaler(), Ridge(alpha=a))
    n_splits = min(5, len(np.unique(groups)))
    best, best_s = alphas[0], -2.0
    if n_splits >= 2:
        for a in alphas:
            s = [spearman(y[va], make(a).fit(X[tr], y[tr]).predict(X[va]))
                 for tr, va in GroupKFold(n_splits).split(X, y, groups)]
            if np.nanmean(s) > best_s:
                best, best_s = a, float(np.nanmean(s))
    return make(best).fit(X, y), best, best_s


def class_metrics(y, p, classes):
    from sklearn.metrics import balanced_accuracy_score, f1_score
    return {"macro_f1": float(f1_score(y, p, labels=classes, average="macro",
                                        zero_division=0)),
            "bal_acc": float(balanced_accuracy_score(y, p))}


def ci(vals):
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    if len(vals) < 10:
        return [float("nan"), float("nan")]
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def probe(features_path: Path, out_dir: Path, args) -> dict:
    import torch
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
    from glacier_ssl.eval.stats import spearman

    blob = torch.load(features_path, weights_only=False)
    rows = blob["rows"]
    human = load_human(Path(args.reviewed)) if getattr(args, "reviewed", None) else {}
    info = blob["info"]
    views = {}
    for name, d in blob["feats"].items():
        for v, a in d.items():
            views[f"{name}:{v}"] = a.astype(np.float32)
    for v, a in blob["pixel"].items():
        views[f"pixels:{v}"] = a
    for v, a in meta_views(rows).items():
        views[f"meta:{v}"] = a
    views = {k: np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0) for k, a in views.items()}

    split = np.array([r["split"] for r in rows])
    label = np.array([r["label"] for r in rows])
    tier = np.array([r["tier"] or "-" for r in rows])
    gid = np.array([r["glims_id"] for r in rows])
    length = np.array([r["length_years"] for r in rows])
    zones = np.array([r["zone"] for r in rows])
    kind = np.array([r.get("window_kind") or "?" for r in rows])
    tiers_ok = set(args.tiers.split(","))
    # QC fixed before any result was seen: windows whose ice the S2 mask barely sees
    # (debris-covered / already-gone ice) carry area votes that are noise -> not used.
    # Label files without the field (older exports) keep every window.
    cov = np.array([np.inf if r.get("outline_coverage") is None else r["outline_coverage"]
                    for r in rows], dtype=float)
    qc = cov >= args.min_coverage
    print(f"outline-coverage QC (>= {args.min_coverage}): drops {int((~qc).sum())} of "
          f"{len(rows)} windows")
    train, test = (split == "train") & qc, (split == "test") & qc

    counts = {s: dict(Counter(label[split == s])) for s in ("train", "test")}
    keep = [c for c in EVENT_CLASSES
            if min(np.sum((label == c) & train & np.isin(tier, list(tiers_ok))),
                   np.sum((label == c) & test & np.isin(tier, list(tiers_ok))))
            >= args.min_class]
    print("label counts:", json.dumps(counts))
    print("event classes scored:", keep)

    results, preds = [], {}
    Cs = [float(c) for c in args.Cs.split(",")]

    def task_masks(task, tset):
        base = np.isin(tier, list(tset)) & ~np.isin(label, list(NEVER_SCORED))
        if task == "event":
            m = base & np.isin(label, keep)
        elif task == "retreat":
            m = base & np.isin(label, ["Retreat", "Stable"])
        else:
            v = np.array([r.get("area_rel_change") for r in rows], dtype=object)
            fin = np.array([x is not None and np.isfinite(float(x)) for x in v])
            m = fin & ~np.isin(label, ["Insufficient"])
        return m & train, m & test

    targets_area = np.array([float(r["area_rel_change"]) if r.get("area_rel_change")
                             is not None else np.nan for r in rows])
    targets_area = np.clip(targets_area, -1.0, 1.0)

    tier_sets = {"AB": set(tiers_ok)}
    if "C" not in tiers_ok:
        tier_sets["ABC"] = tiers_ok | {"C"}
    order = [k for k in views if not k.startswith("meta")] + [k for k in views
                                                               if k.startswith("meta")]
    for tname, tset in tier_sets.items():
        for task in ("event", "retreat", "area_change"):
            if task == "area_change" and tname != "AB":
                continue                        # the area target ignores tiers
            tr, te = task_masks(task, tset)
            if tr.sum() < 20 or te.sum() < 20:
                print(f"skip {task}/{tname}: {tr.sum()} train, {te.sum()} test")
                continue
            g_te = gid[te]
            for vname in order:
                X = views[vname]
                if task == "area_change":
                    mdl, hp, cv = fit_regressor(X[tr], targets_area[tr], gid[tr],
                                                [1.0, 10.0, 100.0, 1e3, 1e4])
                    p = mdl.predict(X[te])
                    yt = targets_area[te]
                    score = {"spearman": spearman(yt, p)}
                    bs = [spearman(yt[b], p[b]) for b in boot_idx(g_te, args.n_boot, args.seed)]
                    score["spearman_ci"] = ci(bs)
                else:
                    mdl, hp, cv = fit_classifier(X[tr], label[tr], gid[tr], Cs, args.seed)
                    yt = label[te]
                    if task == "retreat":
                        prob = mdl.predict_proba(X[te])[:, list(mdl.classes_).index("Retreat")]
                        yb = (yt == "Retreat").astype(int)
                        score = {"auroc": float(roc_auc_score(yb, prob))}
                        bs = [roc_auc_score(yb[b], prob[b]) if len(np.unique(yb[b])) == 2
                              else np.nan for b in boot_idx(g_te, args.n_boot, args.seed)]
                        score["auroc_ci"] = ci(bs)
                        p = prob
                    else:
                        p = mdl.predict(X[te])
                        score = class_metrics(yt, p, keep)
                        bs = [class_metrics(yt[b], p[b], keep)["macro_f1"]
                              for b in boot_idx(g_te, args.n_boot, args.seed)]
                        score["macro_f1_ci"] = ci(bs)
                        score["per_class_f1"] = dict(zip(keep, f1_score(
                            yt, p, labels=keep, average=None, zero_division=0).round(3).tolist()))
                        score["confusion"] = confusion_matrix(yt, p, labels=keep).tolist()
                        # by window length / zone / kind (same fitted probe)
                        for key, arr, groups_ in (("by_length", length[te], LENGTH_BINS),
                                                  ("by_zone", zones[te], None),
                                                  ("by_kind", kind[te], None)):
                            sub = {}
                            cats = ([(f"{a}-{b}y", (arr >= a) & (arr <= b)) for a, b in groups_]
                                    if groups_ else [(c, arr == c) for c in sorted(set(arr))])
                            for cname, mm in cats:
                                if mm.sum() >= 10:
                                    sub[cname] = {"n": int(mm.sum()), **class_metrics(
                                        yt[mm], p[mm], keep)}
                            score[key] = sub
                        if human:
                            # same fitted probe, scored on human consensus labels: every
                            # reviewed test window passing QC, whatever its auto tier/label
                            wid = np.array([r["window_id"] for r in rows])
                            hm = (split == "test") & qc & np.array(
                                [human.get(w) in keep for w in wid])
                            if hm.sum() >= 10:
                                yh = np.array([human[w] for w in wid[hm]])
                                ph = mdl.predict(X[hm])
                                hs = class_metrics(yh, ph, keep)
                                hs["macro_f1_ci"] = ci([class_metrics(yh[b], ph[b], keep)[
                                    "macro_f1"] for b in boot_idx(gid[hm], args.n_boot,
                                                                  args.seed)])
                                score["human"] = {"n": int(hm.sum()), **hs}
                preds[(task, tname, vname)] = p
                res = {"task": task, "tiers": tname, "features": vname,
                       "n_train": int(tr.sum()), "n_test": int(te.sum()),
                       "n_test_glaciers": int(len(np.unique(g_te))),
                       "hparam": hp, "cv_score": round(cv, 4), **score}
                results.append(res)
                head = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in score.items()
                        if k in ("macro_f1", "bal_acc", "auroc", "spearman")}
                print(f"  {task:<11} {tname:<3} {vname:<26} {head}", flush=True)

            # paired bootstrap: student primary view minus every other feature set
            ref = f"student:{PRIMARY}"
            if (task, tname, ref) in preds:
                yt = label[te] if task != "area_change" else targets_area[te]
                for vname in order:
                    if vname == ref:
                        continue
                    pa, pb = preds[(task, tname, ref)], preds[(task, tname, vname)]
                    deltas = []
                    for b in boot_idx(g_te, args.n_boot, args.seed + 1):
                        if task == "event":
                            deltas.append(class_metrics(yt[b], pa[b], keep)["macro_f1"]
                                          - class_metrics(yt[b], pb[b], keep)["macro_f1"])
                        elif task == "retreat":
                            yb = (yt[b] == "Retreat").astype(int)
                            if len(np.unique(yb)) == 2:
                                deltas.append(roc_auc_score(yb, pa[b]) - roc_auc_score(yb, pb[b]))
                        else:
                            deltas.append(spearman(yt[b], pa[b]) - spearman(yt[b], pb[b]))
                    deltas = np.asarray([d for d in deltas if np.isfinite(d)])
                    for r in results:
                        if (r["task"], r["tiers"], r["features"]) == (task, tname, vname):
                            r["delta_vs_student_primary"] = {
                                "mean": float(deltas.mean()) if len(deltas) else float("nan"),
                                "ci": ci(deltas),
                                "p_student_not_better": float(np.mean(deltas <= 0))
                                if len(deltas) else float("nan")}

    summary = {"info": info, "label_counts": counts, "event_classes": keep,
               "tiers": args.tiers, "min_coverage": args.min_coverage,
               "n_dropped_coverage": int((~qc).sum()), "n_boot": args.n_boot, "primary": f"student:{PRIMARY}",
               "results": results}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(summary, out_dir / "REPORT.md")
    print(f"\nwrote {out_dir / 'REPORT.md'}")
    return summary


def fmt(v, ci_=None):
    if v is None or not np.isfinite(v):
        return "-"
    s = f"{v:.3f}"
    if ci_ and np.all(np.isfinite(ci_)):
        s += f" [{ci_[0]:.2f}, {ci_[1]:.2f}]"
    return s


def write_report(s: dict, path: Path) -> None:
    info = s["info"]
    L = [f"# Event probe: step {info['step']} (epoch {info['epoch']})", "",
         f"Checkpoint `{info['ckpt']}`; labels `{info['labels']}`; {info['n_glaciers']} "
         f"glaciers. Linear probes trained on train-split glaciers, scored on test-split "
         f"glaciers; 95 % CIs from {s['n_boot']} glacier-level bootstrap resamples. "
         f"Primary feature (fixed in advance): `{s['primary']}`.", "",
         "Label counts (all tiers): " + json.dumps(s["label_counts"]), "",
         f"Event classes scored: {', '.join(s['event_classes'])}. Never scored: "
         f"{', '.join(sorted(NEVER_SCORED))}. Outline-coverage QC: windows with median "
         f"coverage < {s.get('min_coverage')} dropped ({s.get('n_dropped_coverage')}).", ""]
    R = s["results"]
    for task, metric, title in (("event", "macro_f1", "Event classification (macro-F1)"),
                                ("retreat", "auroc", "Retreat vs Stable (AUROC)"),
                                ("area_change", "spearman",
                                 "Relative area change regression (Spearman)")):
        rs = [r for r in R if r["task"] == task]
        if not rs:
            continue
        tsets = sorted(set(r["tiers"] for r in rs))
        L += [f"## {title}", "",
              "| features | " + " | ".join(f"tiers {t}" for t in tsets)
              + " | student primary minus this (AB) |",
              "|---|" + "---|" * len(tsets) + "---|"]
        for f in dict.fromkeys(r["features"] for r in rs):
            cells = []
            for t in tsets:
                r = next((x for x in rs if x["features"] == f and x["tiers"] == t), None)
                cells.append(fmt(r[metric], r.get(metric + "_ci")) if r else "-")
                if r and metric == "macro_f1":
                    cells[-1] += f" (bAcc {r['bal_acc']:.2f})"
            rab = next((x for x in rs if x["features"] == f and x["tiers"] == tsets[0]), None)
            d = rab.get("delta_vs_student_primary") if rab else None
            dtxt = (fmt(d["mean"], d["ci"]) + f", p={d['p_student_not_better']:.3f}"
                    if d else "(reference)" if f == s["primary"] else "-")
            n = f" n={rs[0]['n_train']}/{rs[0]['n_test']}" if f == rs[0]["features"] else ""
            L.append(f"| `{f}`{n} | " + " | ".join(cells) + f" | {dtxt} |")
        L.append("")
        if task == "event":
            prim = next((x for x in rs if x["features"] == s["primary"]
                         and x["tiers"] == tsets[0]), None)
            if prim:
                L += [f"Primary, per class F1: {prim['per_class_f1']}", "",
                      "Confusion (rows true, cols predicted, order "
                      f"{s['event_classes']}): {prim['confusion']}", "",
                      "| subset | n | macro-F1 | bAcc |", "|---|---|---|---|"]
                for key in ("by_length", "by_zone", "by_kind"):
                    for c, v in prim.get(key, {}).items():
                        L.append(f"| {key[3:]}={c} | {v['n']} | {v['macro_f1']:.3f} | "
                                 f"{v['bal_acc']:.3f} |")
                L.append("")
    hum = [r for r in R if r["task"] == "event" and "human" in r]
    if hum:
        L += ["## Event classification scored on human-reviewed test windows", "",
              "Same probes, targets = reviewer consensus (windows where all reviewers agree).",
              "", "| features | tiers | n | macro-F1 | bAcc |", "|---|---|---|---|---|"]
        for r in hum:
            h = r["human"]
            L.append(f"| `{r['features']}` | {r['tiers']} | {h['n']} | "
                     f"{fmt(h['macro_f1'], h.get('macro_f1_ci'))} | {h['bal_acc']:.3f} |")
        L.append("")
    L += ["## How to read this", "",
          "- `meta:*` rows use no imagery (window length, + log area / lat / lon). Any "
          "image feature must beat them to show it sees the glacier change.",
          "- `pixels:*` are the raw-pixel controls; `random:*` the untrained architecture; "
          "`pretrained:*` Prithvi with untrained HPE/TET (only its `vis_diff` is "
          "meaningful).",
          "- `*:vis_diff` vs `*:ts_diff` isolates what the temporal transformer adds.",
          "- `p` = fraction of paired bootstrap resamples in which the student's primary "
          "feature is NOT better; small p = the student wins reliably.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


# =========================================================================== main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["labels", "extract", "probe", "all"])
    ap.add_argument("--batch-run", default=None, help="[labels] run_batch.py output folder")
    ap.add_argument("--labels", default="src/artifacts/labels/events_v1.jsonl")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--config", default=None, help="machine-specific keys (data root, amp)")
    ap.add_argument("--data-root", default=None, help="'project' or a path")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--models", default="student,teacher,random,pretrained")
    ap.add_argument("--pretrained-ckpt", default=None)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=12, help="timesteps per ViT forward")
    ap.add_argument("--limit-glaciers", type=int, default=None, help="debug subset")
    ap.add_argument("--features", default=None, help="[probe] event_features.pt")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--tiers", default="A,B")
    ap.add_argument("--reviewed", default=None,
                    help="[probe] ground_truth_final.jsonl from run_labeling.py "
                         "--merge-reviews: also score on human consensus labels")
    ap.add_argument("--min-coverage", type=float, default=0.2,
                    help="drop windows whose median S2 outline coverage is below this")
    ap.add_argument("--min-class", type=int, default=15,
                    help="an event class is scored only with >= this many windows in BOTH "
                         "splits (after the tier filter)")
    ap.add_argument("--Cs", default="0.001,0.01,0.1,1")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    def rel(p):
        p = Path(p)
        return p if p.is_absolute() else PROJECT_ROOT / p

    if args.stage == "labels":
        if not args.batch_run:
            ap.error("--stage labels needs --batch-run")
        export_labels(rel(args.batch_run), rel(args.labels))
        return

    kaggle = Path("/kaggle/working")
    out_root = Path(args.out_root) if args.out_root else (
        kaggle / "eval_results" if kaggle.exists() else PROJECT_ROOT / "src/artifacts/eval")
    if args.stage in ("extract", "all"):
        if not args.ckpt:
            ap.error("--ckpt is required to extract")
        import torch
        step = torch.load(args.ckpt, map_location="cpu", weights_only=False,
                          mmap=True).get("step")
        run = Path(args.ckpt).resolve().parent.name
        out_dir = out_root / (f"events_{run}__step{step}" + (f"__{args.name}" if args.name
                                                             else ""))
        args.labels = str(rel(args.labels))
        feats = extract(args, load_labels(Path(args.labels)), out_dir)
    else:
        if not args.features:
            ap.error("--stage probe needs --features")
        feats = Path(args.features)
        out_dir = feats.parent if not args.name else feats.parent.parent / (
            feats.parent.name + f"__{args.name}")
    if args.stage in ("probe", "all"):
        probe(feats, out_dir, args)


if __name__ == "__main__":
    main()
