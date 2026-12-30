"""Event-probe helpers and the probe stage on synthetic features (no checkpoint, no data)."""
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "eval_events", Path(__file__).resolve().parents[1] / "scripts" / "eval_events.py")
ev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ev)

YEARS = np.repeat(np.arange(2016, 2025), 4)          # 36 timesteps, 4 seasons per year


def test_window_indices_keeps_usable_years_inside_window():
    usable = np.ones(36, bool)
    usable[YEARS == 2018] = False                    # a fully cloudy year
    idx, ya, yb = ev.window_indices(YEARS, usable, 2018, 2021)
    assert set(YEARS[idx]) == {2019, 2020, 2021}
    assert (ya, yb) == (2019, 2021)
    assert len(idx) == 12


def test_window_indices_falls_back_when_almost_nothing_usable():
    usable = np.zeros(36, bool)
    idx, ya, yb = ev.window_indices(YEARS, usable, 2016, 2017)
    assert len(idx) == 8 and (ya, yb) == (2016, 2017)


def test_annual_mean_cancels_a_pure_seasonal_cycle():
    season = np.tile(np.array([[1.0], [-1.0], [3.0], [-3.0]]), (9, 1))   # (36,1)
    trend = (YEARS - 2016)[:, None] * 0.5
    x = season + trend
    idx = np.arange(36)
    d = ev.annual_mean(x, YEARS, idx, 2024) - ev.annual_mean(x, YEARS, idx, 2016)
    assert d == pytest.approx([4.0])                  # 8 years * 0.5, season gone


def test_pixel_views_shapes_and_zero_for_static_scene():
    thumb = np.random.default_rng(0).normal(size=(1, 6, 32, 32)).repeat(36, 0)
    valid = np.ones((36, 32, 32), bool)
    pv = ev.pixel_views(thumb, valid, YEARS, np.arange(36), 2016, 2024)
    assert pv["pix_diff"].shape == (384,) and pv["pix_stats"].shape == (18,)
    assert np.abs(pv["pix_diff"]).max() < 1e-5
    assert np.abs(pv["pix_stats"][12:]).max() < 1e-5


def synthetic_blob(n_glaciers=80, signal=3.0, seed=0):
    """4 windows per glacier; student:ts_diff carries the label, random carries nothing."""
    rng = np.random.default_rng(seed)
    classes = ["Retreat", "Stable", "Advance", "Fragmentation", "Ambiguous"]
    rows, D = [], 16
    centers = rng.normal(size=(len(classes), D)) * signal
    student, rand = [], []
    for g in range(n_glaciers):
        for w in range(4):
            c = int(rng.integers(len(classes)))
            L = int(rng.integers(2, 10))
            rows.append({"window_id": f"g{g}_w{w}", "glims_id": f"g{g}",
                         "split": "train" if g % 2 else "test", "label": classes[c],
                         "tier": "A" if w % 2 else "B", "length_years": L,
                         "area_rel_change": float(-0.05 * c + rng.normal(0, 0.01)),
                         "area_km2": 2.0, "lat": 46.0, "lon": 8.0 if g % 3 else 42.0,
                         "zone": "alps" if g % 3 else "caucasus",
                         "window_kind": "full" if w == 0 else "sub"})
            student.append(centers[c] + rng.normal(size=D))
            rand.append(rng.normal(size=D))
    f = lambda a: np.asarray(a, np.float16)
    return {"rows": rows,
            "feats": {"student": {v: f(student) for v in ev.MODEL_VIEWS},
                      "random": {v: f(rand) for v in ev.MODEL_VIEWS}},
            "pixel": {"pix_diff": rng.normal(size=(len(rows), 384)).astype(np.float32),
                      "pix_stats": rng.normal(size=(len(rows), 18)).astype(np.float32)},
            "info": {"ckpt": "synthetic", "step": 0, "epoch": 0, "models": ["student", "random"],
                     "labels": "synthetic", "n_glaciers": n_glaciers}}


def test_probe_finds_planted_signal_and_reports(tmp_path):
    torch.save(synthetic_blob(), tmp_path / "event_features.pt")
    args = Namespace(tiers="A,B", min_class=5, Cs="0.01,1", n_boot=50, seed=0,
                     min_coverage=0.2)
    s = ev.probe(tmp_path / "event_features.pt", tmp_path, args)
    res = {(r["task"], r["tiers"], r["features"]): r for r in s["results"]}
    assert s["event_classes"] == ["Retreat", "Stable", "Advance", "Fragmentation"]
    good = res[("event", "AB", "student:ts_diff")]
    bad = res[("event", "AB", "random:ts_diff")]
    assert good["macro_f1"] > 0.8 and bad["macro_f1"] < 0.45
    assert bad["delta_vs_student_primary"]["p_student_not_better"] < 0.05
    assert res[("retreat", "AB", "student:ts_diff")]["auroc"] > 0.9
    assert res[("area_change", "AB", "student:ts_diff")]["spearman"] > 0.6
    assert "by_length" in good and "by_zone" in good
    rep = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "Event classification" in rep and "student:ts_diff" in rep
    json.loads((tmp_path / "summary.json").read_text())


def test_export_labels_reads_only_finished_glaciers(tmp_path):
    g = tmp_path / "glaciers"
    for name, done in (("G1", True), ("G2", False)):
        (g / name).mkdir(parents=True)
        rec = {"window_id": f"{name}_w0", "glims_id": name, "split": "test", "region": "R",
               "start_year": 2016, "end_year": 2024, "length_years": 9, "n_valid": 9,
               "window_kind": "full", "primary_label": "Retreat", "auto_tier": "A",
               "evidence": {"area_ratio": {"rel_change": -0.1, "delta": -0.2,
                                           "significant": True}}}
        (g / name / "labels.jsonl").write_text(json.dumps(rec) + "\n")
        if done:
            (g / name / "DONE").write_text("")
    rows = ev.export_labels(tmp_path, tmp_path / "out.jsonl")
    assert [r["glims_id"] for r in rows] == ["G1"]
    assert rows[0]["label"] == "Retreat" and rows[0]["area_rel_change"] == -0.1


def test_probe_drops_low_coverage_windows(tmp_path):
    blob = synthetic_blob()
    for i, r in enumerate(blob["rows"]):
        r["outline_coverage"] = 0.05 if i % 4 == 0 else 0.8
    torch.save(blob, tmp_path / "event_features.pt")
    args = Namespace(tiers="A,B", min_class=5, Cs="1", n_boot=20, seed=0, min_coverage=0.2)
    s = ev.probe(tmp_path / "event_features.pt", tmp_path, args)
    assert s["n_dropped_coverage"] == len(blob["rows"]) // 4
    full = sum(1 for r in blob["rows"] if r["split"] == "test" and r["label"] != "Ambiguous")
    ev_res = next(r for r in s["results"] if r["task"] == "event" and r["tiers"] == "AB")
    assert ev_res["n_test"] < full


def test_probe_scores_human_consensus_labels(tmp_path):
    blob = synthetic_blob()
    torch.save(blob, tmp_path / "event_features.pt")
    rev = tmp_path / "ground_truth_final.jsonl"
    with open(rev, "w") as f:
        for r in blob["rows"]:
            if r["split"] == "test" and r["label"] != "Ambiguous":
                f.write(json.dumps({"window_id": r["window_id"], "reviews": {
                    "A": {"label": r["label"]}, "B": {"label": r["label"]}}}) + "\n")
        f.write(json.dumps({"window_id": "g1_w0", "reviews": {
            "A": {"label": "Retreat"}, "B": {"label": "Stable"}}}) + "\n")   # no consensus
    args = Namespace(tiers="A,B", min_class=5, Cs="1", n_boot=20, seed=0, min_coverage=0.2,
                     reviewed=str(rev))
    s = ev.probe(tmp_path / "event_features.pt", tmp_path, args)
    r = next(x for x in s["results"] if x["task"] == "event" and x["tiers"] == "AB"
             and x["features"] == "student:ts_diff")
    assert r["human"]["n"] > 50 and r["human"]["macro_f1"] > 0.8
    assert "human-reviewed" in (tmp_path / "REPORT.md").read_text(encoding="utf-8")
