"""Window-span regime test: does a glacier's embedding depend on how long a window spans?

For each held-out glacier with a long record, the TET is run once over the whole record
(the reference) and then over sub-windows. Drift is the mean cosine distance between a
timestamp's embedding inside the sub-window and the same timestamp's embedding in the
reference. Low drift means the representation is stable to the window; a jump at one
span means the model treats short and long windows as different regimes.

Found on the Run 4 step-1344 checkpoint (project_log 2026-12-23): drift fell from ~0.8
to ~0.05 between windows spanning 2.0 y and 2.3 y, whatever the number of timestamps,
because sparse training windows almost never spanned 2-3 y (sampler fix: sparse_span).

Conditions per glacier:
  contiguous T=k     the first k timestamps (span grows with k)
  whole-record T=k   k timestamps spread over the whole record, both ends kept
  T=8 over S slots   8 timestamps spread over the first S positions, both ends kept

Usage (Kaggle):
  python src/scripts/eval_regime.py --ckpt CK --config /kaggle/working/kaggle_local.yaml \
      --device cuda --name final
Writes regime_<run>__step<step>[__name].json and .md to the eval output root.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from glacier_ssl.config import load_config            # noqa: E402
from glacier_ssl.eval import extract as X              # noqa: E402

SPAN_BINS = [(0.0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0),
             (4.0, 99.0)]


def default_out_root() -> Path:
    kaggle = Path("/kaggle/working")
    return kaggle / "eval_results" if kaggle.exists() else ROOT / "src/artifacts/eval"


def cos_drift(a: np.ndarray, b: np.ndarray) -> float:
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return float((1.0 - (a * b).sum(1)).mean())


def conditions(n: int, rng: np.random.Generator) -> dict[str, list[int]]:
    def spread(T: int, block: int) -> list[int]:
        inner = rng.choice(np.arange(1, block - 1), size=T - 2, replace=False)
        return sorted([0, block - 1, *(int(i) for i in inner)])

    out = {}
    for T in (4, 6, 8, 9, 10, 12, 16):
        out[f"contiguous T={T}"] = list(range(T))
    for T in (4, 8, 12):
        out[f"whole-record T={T}"] = spread(T, n)
    for S in (12, 20):
        out[f"T=8 over {S} slots"] = spread(8, S)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default=None, help="machine config (data root only)")
    ap.add_argument("--data-root", default=None,
                    help="imagery root; 'project' = the repository's own data folder")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--glaciers", type=int, default=40, help="held-out glaciers to use")
    ap.add_argument("--min-timesteps", type=int, default=36,
                    help="only glaciers with at least this many timestamps")
    ap.add_argument("--backbone", default="student", choices=["student", "teacher"])
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                       if args.device == "auto" else args.device)
    amp = (dev.type == "cuda", torch.float16)
    ck = Path(args.ckpt)
    b = X.load_bundle(ck)
    cfg = b["cfg"]
    if args.config:
        root = load_config(args.config).get("data.data_root", None)
        if root is not None:
            cfg.set("data.data_root", root)
    if args.data_root:
        cfg.set("data.data_root", None if args.data_root == "project" else args.data_root)
    cfg.set("eval.workers", 0)
    bb = X.build_backbones(cfg, b, [args.backbone], dev)[args.backbone]
    step = b["step"]
    del b

    pool = X.select_sequences(cfg, ROOT, "test", limit=None)
    pool = [s for s in pool if len(s.observations) >= args.min_timesteps]
    rng_pick = np.random.default_rng(args.seed)
    if len(pool) > args.glaciers:
        idx = sorted(rng_pick.choice(len(pool), size=args.glaciers, replace=False))
        pool = [pool[i] for i in idx]
    print(f"step {step} | {len(pool)} test glaciers with >= {args.min_timesteps} timestamps",
          flush=True)

    rng = np.random.default_rng(args.seed + 1)
    per_cond: dict[str, list[tuple[float, float]]] = {}
    t0 = time.time()
    for k, item in enumerate(X.build_loader(cfg, ROOT, pool)):
        m = item["meta"]
        el = np.asarray(m["elapsed"], dtype=np.float64)
        n = len(el)
        tok = X.encode_tokens(bb, item["imgs"].unsqueeze(0), dev, amp, 6)
        ref = X.run_tet(bb, tok, m["seasons"], el, dev, amp)["timestamp_out"][0].float().cpu().numpy()
        for name, sel in conditions(n, rng).items():
            if max(sel) >= n:
                continue
            s = torch.as_tensor(sel)
            z = X.run_tet(bb, tok[:, s], [m["seasons"][i] for i in sel], el[sel] - el[sel[0]],
                          dev, amp)["timestamp_out"][0].float().cpu().numpy()
            per_cond.setdefault(name, []).append((cos_drift(z, ref[sel]),
                                                  float(el[sel[-1]] - el[sel[0]])))
        print(f"glacier {k + 1}/{len(pool)} ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    for name, v in per_cond.items():
        a = np.asarray(v)
        rows.append({"condition": name, "n": len(a), "drift_mean": float(a[:, 0].mean()),
                     "drift_median": float(np.median(a[:, 0])), "span_yr": float(a[:, 1].mean())})
    allv = np.asarray([x for v in per_cond.values() for x in v])
    bins = []
    for lo, hi in SPAN_BINS:
        sel = (allv[:, 1] >= lo) & (allv[:, 1] < hi)
        if sel.any():
            bins.append({"span_yr": f"{lo:g}-{hi:g}" if hi < 99 else f">={lo:g}",
                         "n": int(sel.sum()), "drift_mean": float(allv[sel, 0].mean())})

    run = f"regime_{ck.resolve().parent.name}__step{step}" + (f"__{args.name}" if args.name else "")
    out = Path(args.out_root) if args.out_root else default_out_root()
    out.mkdir(parents=True, exist_ok=True)
    payload = {"ckpt": str(ck), "step": step, "backbone": args.backbone,
               "n_glaciers": len(pool), "conditions": rows, "by_span": bins}
    (out / f"{run}.json").write_text(json.dumps(payload, indent=2))
    lines = [f"# Window-span regime test: step {step} ({args.backbone}, {len(pool)} glaciers)",
             "", "| condition | drift vs full record | span (yr) |", "|---|---|---|"]
    lines += [f"| {r['condition']} | {r['drift_mean']:.3f} | {r['span_yr']:.2f} |" for r in rows]
    lines += ["", "| span (yr) | windows | drift |", "|---|---|---|"]
    lines += [f"| {r['span_yr']} | {r['n']} | {r['drift_mean']:.3f} |" for r in bins]
    (out / f"{run}.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {out / run}.json/.md")


if __name__ == "__main__":
    main()
