"""Phase 12 test: a combined multi-head step runs with finite losses, gradients reach the
shared backbone, and per-loss logging works — using synthetic in-memory batches."""
import math

import torch

from _helpers import small_config
from glacier_ssl.data.sampling import CropGeometry, SpatialAug, RadiometricAug
from glacier_ssl.train.trainer import SSLTrainer


def _synthetic_batch(cfg, B=2, T=3, n_pairs=3, n_intervals=4):
    o = cfg.data.image_size
    base = torch.randn(B, T, 6, o, o)
    tmask = torch.ones(B, T, dtype=torch.bool)
    elapsed = torch.rand(B, T).sort(dim=1).values * 4
    span = elapsed[:, -1] - elapsed[:, 0]
    seasons = [["DJF", "MAM", "JJA"][:T] for _ in range(B)]

    def view(kind):
        return {"img": torch.randn(B, T, 6, o, o),
                "timestamp_mask": tmask.clone(),
                "crop_valid": torch.ones(B, T, dtype=torch.bool),
                "view_type": kind}
    dino_views = ([view("global") for _ in range(cfg.head1.num_global_student)]
                  + [view("local") for _ in range(cfg.head1.num_local_student)])

    pairs = [(0, 0, 1), (1, 1, 2), (0, 0, 2)][:n_pairs]

    intervals = []
    for k in range(n_intervals):
        intervals.append({
            "batch_index": 0, "i": 0, "j": 1, "gap_years": 1.0 + k,
            "season_i": "DJF", "season_j": "JJA",
            "view_a_img": torch.randn(2, 6, o, o), "view_a_valid": torch.ones(2, dtype=torch.bool),
            "view_b_img": torch.randn(2, 6, o, o), "view_b_valid": torch.ones(2, dtype=torch.bool),
        })
    return {"base": base, "timestamp_mask": tmask, "base_valid": tmask.clone(),
            "elapsed_years": elapsed, "span_years": span, "seasons": seasons,
            "glims_id": ["G1", "G2"], "T": [T, T], "dino_views": dino_views,
            "distance_pairs": pairs, "intervals": intervals}


def test_combined_step_finite_and_backbone_grads(tmp_path):
    cfg = small_config()
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    batch = _synthetic_batch(cfg)

    # snapshot a backbone param to confirm it updates
    p0 = next(trainer.student.vit.parameters()).clone()
    logs = trainer.train_step(batch, step=0, total_steps=4)

    for key in ("loss_total", "loss_dino", "loss_distance", "loss_change"):
        assert key in logs and torch.isfinite(torch.tensor(logs[key]))
    assert logs["n_pairs"] == 3 and logs["n_intervals"] == 4
    assert logs["backbone_grad_norm"] > 0           # gradient flows into the backbone
    p1 = next(trainer.student.vit.parameters())
    assert not torch.allclose(p0, p1)               # backbone params updated


def test_resume_restores_state_and_continues(tmp_path):
    """A 12h session cap means long runs MUST resume exactly where they stopped."""
    from glacier_ssl.train.checkpoint import load_checkpoint

    cfg = small_config()
    cfg.set("train.ckpt_every", 0)
    batches = [_synthetic_batch(cfg) for _ in range(2)]

    t1 = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    steps = t1.fit(batches, epochs=2)
    assert steps == 4                                   # 2 epochs x 2 batches

    ckpt = tmp_path / "ckpt_latest.pt"
    assert ckpt.exists(), "rolling checkpoint must be written every epoch"
    assert not (tmp_path / "ckpt_epoch0.pt").exists(), "ckpt_every=0 -> no milestones"

    # a fresh trainer starts different, then matches exactly after loading
    t2 = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    p1 = next(t1.student.vit.parameters()).detach()
    assert not torch.allclose(p1, next(t2.student.vit.parameters()).detach())

    heads = {"head1": t2.head1, "head2": t2.head2, "head3": t2.head3}
    step = load_checkpoint(ckpt, t2.student, t2.teacher, heads, t2.optimizer)
    assert step == 4
    for a, b in zip(t1.student.parameters(), t2.student.parameters()):
        assert torch.allclose(a.detach(), b.detach())
    for a, b in zip(t1.teacher.parameters(), t2.teacher.parameters()):
        assert torch.allclose(a.detach(), b.detach())

    # resuming continues the step counter instead of restarting at 0
    total = t2.fit(batches, epochs=4, start_epoch=step // len(batches), start_step=step)
    assert total == 8


def test_ckpt_every_writes_milestones(tmp_path):
    cfg = small_config()
    cfg.set("train.ckpt_every", 2)
    batches = [_synthetic_batch(cfg)]
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    trainer.fit(batches, epochs=4)
    assert (tmp_path / "ckpt_latest.pt").exists()
    # milestones at the end of epochs 1 and 3 only
    assert (tmp_path / "ckpt_epoch1.pt").exists()
    assert (tmp_path / "ckpt_epoch3.pt").exists()
    assert not (tmp_path / "ckpt_epoch0.pt").exists()
    assert not (tmp_path / "ckpt_epoch2.pt").exists()


def test_time_budget_stops_after_a_saved_epoch(tmp_path):
    """A deadline that cannot fit another epoch stops cleanly after the current one, with
    its checkpoint written; no deadline trains every epoch."""
    import time
    from glacier_ssl.train.checkpoint import load_checkpoint
    cfg = small_config()
    batches = [_synthetic_batch(cfg), _synthetic_batch(cfg)]
    trainer = SSLTrainer(cfg, output_dir=tmp_path / "a", device="cpu")
    step = trainer.fit(batches, epochs=4, deadline=time.time() - 1.0)
    assert step == len(batches)                       # stopped after epoch 0
    heads = {"head1": trainer.head1, "head2": trainer.head2, "head3": trainer.head3}
    assert load_checkpoint(tmp_path / "a" / "ckpt_latest.pt", trainer.student,
                           trainer.teacher, heads, trainer.optimizer) == len(batches)
    t2 = SSLTrainer(cfg, output_dir=tmp_path / "b", device="cpu")
    assert t2.fit(batches, epochs=2, deadline=time.time() + 3600) == 2 * len(batches)


def test_teacher_is_ema_only(tmp_path):
    cfg = small_config()
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    for p in trainer.teacher.parameters():
        assert not p.requires_grad
    t0 = next(trainer.teacher.vit.parameters()).clone()
    trainer.train_step(_synthetic_batch(cfg), step=0, total_steps=4)
    t1 = next(trainer.teacher.vit.parameters())
    assert not torch.allclose(t0, t1)               # teacher moved, but only via EMA


def test_lr_warmup_ramps_and_saturates(tmp_path):
    cfg = small_config(train={"warmup_steps": 10})
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    base = float(cfg.train.lr)
    assert trainer._apply_warmup(0) == base * 0.1
    assert trainer._apply_warmup(4) == base * 0.5
    assert trainer._apply_warmup(9) == base
    assert trainer._apply_warmup(500) == base          # clamped, never exceeds base
    assert trainer.optimizer.param_groups[0]["lr"] == base


def test_frozen_prototypes_do_not_move_then_resume(tmp_path):
    """Uniform prototype output is a zero-gradient fixed point, so the layer is held
    still early while the backbone learns something to assign."""
    cfg = small_config(head1={"freeze_last_layer_steps": 2})
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    proto = trainer.head1.student_head.last_layer.weight_v
    backbone = next(trainer.student.vit.parameters())

    before_p, before_b = proto.clone(), backbone.clone()
    trainer.train_step(_synthetic_batch(cfg), step=0, total_steps=8)
    assert torch.allclose(before_p, proto), "prototypes must be frozen at step 0"
    assert not torch.allclose(before_b, backbone), "backbone must still train"

    before_p = proto.clone()
    trainer.train_step(_synthetic_batch(cfg), step=2, total_steps=8)
    assert not torch.allclose(before_p, proto), "prototypes must train once unfrozen"


def test_grad_norm_balance_equalises_shared_gradients(tmp_path):
    """loss.balance=grad_norm: after rescaling, each head's gradient at the shared TET
    final norm is lambda_k times DINO's (head2_archi.md section 7)."""
    cfg = small_config(loss={"balance": "grad_norm", "balance_ema": 0.0})
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    logs = trainer.train_step(_synthetic_batch(cfg), step=0, total_steps=4)

    g = {k: logs[f"gnorm_shared_{k}"] for k in ("dino", "distance", "change")}
    assert all(v > 0 for v in g.values())
    for name, lam_key, w_key in (("distance", "lambda_distance", "w_distance"),
                                 ("change", "lambda_change", "w_change")):
        lam = float(cfg.loss[lam_key])
        ratio = lam * g["dino"] / g[name]
        expected = min(max(ratio, lam), trainer.balance_max_weight)
        assert abs(logs[w_key] - expected) < 1e-6 * max(1.0, expected)
        assert logs[w_key] >= lam - 1e-9                 # never cut below lambda
        # a lifted head pushes the shared layer with lambda x DINO's force
        if lam < ratio < trainer.balance_max_weight:
            assert abs(logs[w_key] * g[name] - lam * g["dino"]) < 1e-5 * g["dino"] + 1e-12
    assert torch.isfinite(torch.tensor(logs["loss_total"]))


def test_fixed_balance_uses_lambdas_and_logs_constant_baseline(tmp_path):
    cfg = small_config(loss={"balance": "fixed"})
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    logs = trainer.train_step(_synthetic_batch(cfg), step=0, total_steps=4)
    expected = (float(cfg.loss.lambda_dino) * logs["loss_dino"]
                + float(cfg.loss.lambda_distance) * logs["loss_distance"]
                + float(cfg.loss.lambda_change) * logs["loss_change"])
    assert abs(logs["loss_total"] - expected) < 1e-4
    assert "w_distance" not in logs
    # constant-guess baseline for Head 2 is logged next to its loss
    assert logs["loss_distance_const"] >= 0 and logs["mae_years_const"] >= 0


def test_backbone_calls_are_positional_for_dataparallel(tmp_path):
    """DataParallel copies plain kwargs to every GPU; with a batch smaller than the GPU
    count (last batch of an epoch, B=1) the extra replica got kwargs but no inputs and
    crashed. Every backbone call must therefore pass positional arguments only."""
    cfg = small_config()
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    calls = []

    class Spy(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, *args, **kwargs):
            calls.append(kwargs)
            return self.inner(*args, **kwargs)

    trainer._student_fwd = Spy(trainer._student_fwd)
    trainer._teacher_fwd = Spy(trainer._teacher_fwd)
    batch = _synthetic_batch(cfg, B=1, n_pairs=0)
    batch["distance_pairs"] = [(0, 0, 1), (0, 1, 2)]
    batch["glims_id"], batch["T"] = ["G1"], [3]
    logs = trainer.train_step(batch, step=0, total_steps=2)
    assert calls and all(kw == {} for kw in calls)
    assert torch.isfinite(torch.tensor(logs["loss_total"]))


def test_dino_teacher_usage_diagnostics(tmp_path):
    """Teacher entropy / prototype-usage are logged so a dominant-prototype collapse
    (dino loss -> 0, gradient -> 0) is distinguishable from real learning."""
    cfg = small_config()
    trainer = SSLTrainer(cfg, output_dir=tmp_path, device="cpu")
    logs = trainer.train_step(_synthetic_batch(cfg), step=0, total_steps=2)
    K = int(cfg.head1.num_prototypes)
    assert 0.0 <= logs["dino_teacher_entropy"] <= math.log(K) + 1e-4
    assert 1 <= logs["dino_teacher_unique"] <= logs["dino_teacher_tokens"]
    assert 1.0 - 1e-4 <= logs["dino_protos_in_use"] <= K + 1e-3

    # a teacher that sends every token to one prototype reads as ~1 prototype in use
    trainer._t_usage = None
    one_hot = torch.full((6, K), -1e4); one_hot[:, 3] = 1e4
    s = trainer._teacher_stats([one_hot], [torch.ones(6, dtype=torch.bool)])
    assert s["dino_teacher_unique"] == 1 and s["dino_protos_in_use"] < 1.01
