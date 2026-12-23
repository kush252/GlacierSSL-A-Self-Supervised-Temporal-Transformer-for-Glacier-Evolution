"""Phase 12 — Combined SSL training loop (joint three-head training).

Wires the three student-side objectives into the shared backbone and the EMA teacher:

* Head 1 (DINO): teacher backbone+head process the GLOBAL views (no grad); student
  backbone+head process ALL views; cross-view CE over valid timestamps.
* Head 2 (distance): student backbone on the base view -> timestamp_out -> sampled pairs.
* Head 3 (change): student backbone on each interval's two augmented views -> regional_out.

L_total = λ_dino·L_DINO + w_distance·L_distance + w_change·L_change. With
``loss.balance: fixed`` w = λ; with ``grad_norm`` w is rescaled each step so each head's
gradient at the shared TET final norm is at least λ times DINO's, and w >= λ
(see _loss_weights).
Each loss, gradient norm to the backbone, and valid-sample counts are logged separately
(a coefficient is not influence). Teacher = EMA only; all student paths backprop into the
shared ViT+HPE+TET.

GPU acceleration (see train/accel.py): mixed precision (AMP) and multi-GPU DataParallel
are enabled from config; both are no-ops on CPU so the CPU path is unchanged. The base
backbone modules stay unwrapped (for EMA / optimizer / checkpoint); forward passes go
through autocast+DataParallel runners that share the same parameters.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from ..backbone.backbone import GlacierBackbone
from ..backbone.vit import load_pretrained
from ..backbone.tet import seasons_to_ids
from ..config import Config
from ..heads.head1_dino import Head1DINO
from ..heads.head2_distance import Head2Distance
from ..heads.head3_change import Head3Change
from ..utils.logging_utils import get_logger, MetricLogger
from .accel import (resolve_device, use_data_parallel, amp_settings, AutocastRunner,
                    autocast_ctx, enable_tf32)
from .checkpoint import save_checkpoint


def _cosine(step, total, start, end):
    if total <= 1:
        return end
    return end - (end - start) * (1 + math.cos(math.pi * step / total)) / 2


class SSLTrainer:
    def __init__(self, config: Config, output_dir: str | Path, device: str = "cpu"):
        self.cfg = config
        self.device = resolve_device(device)
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = get_logger("trainer")
        self.metrics = MetricLogger(self.out / "metrics.jsonl")

        enable_tf32(bool(config.get("train.tf32", True)))

        # Base modules (own the parameters; used for EMA, optimizer, checkpointing).
        self.student = GlacierBackbone(config).to(self.device)
        # Pretrained spatial encoder (VIT_aarchi.md section 7). Loaded into the student
        # BEFORE the teacher copies it, so both start from the same pretrained weights.
        self.pretrained_report = None
        pretrained = config.get("vit.pretrained_ckpt", None)
        if pretrained:
            self.pretrained_report = load_pretrained(self.student.vit, str(pretrained),
                                                     config)
        self.teacher = GlacierBackbone(config).to(self.device)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad = False

        self.head1 = Head1DINO(config).to(self.device)
        self.head2 = Head2Distance(config).to(self.device)
        self.head3 = Head3Change(config).to(self.device)

        # --- acceleration: AMP + DataParallel ---
        self.amp_enabled, self.amp_dtype = amp_settings(
            config.get("train.amp", False), config.get("train.amp_dtype", "float16"),
            self.device)
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.amp_enabled)
        self.dp = use_data_parallel(config.get("train.data_parallel", "auto"), self.device)

        dtype, dtype_t = self.device.type, self.amp_dtype
        self._student_fwd = AutocastRunner(self.student, self.amp_enabled, dtype_t, dtype)
        self._teacher_fwd = AutocastRunner(self.teacher, self.amp_enabled, dtype_t, dtype)
        if self.dp:
            ids = list(range(torch.cuda.device_count()))
            self._student_fwd = nn.DataParallel(self._student_fwd, device_ids=ids)
            self._teacher_fwd = nn.DataParallel(self._teacher_fwd, device_ids=ids)
            self.log.info("DataParallel enabled across %d GPUs: %s", len(ids), ids)
        self.log.info("device=%s | amp=%s (%s) | data_parallel=%s",
                      self.device, self.amp_enabled, self.amp_dtype, self.dp)

        params = (list(self.student.parameters())
                  + list(self.head1.student_head.parameters())
                  + list(self.head2.parameters())
                  + list(self.head3.parameters()))
        base_lr, wd = float(config.train.lr), float(config.train.weight_decay)
        vit_scale = (float(config.get("vit.pretrained_lr_scale", 0.1))
                     if self.pretrained_report is not None else 1.0)
        if vit_scale == 1.0:
            # One group: identical to the original optimizer, so older checkpoints resume.
            groups = [{"params": params, "lr": base_lr, "lr_scale": 1.0}]
        else:
            # Pretrained spatial weights move slower than the freshly initialised HPE, TET
            # and heads (VIT_aarchi.md section 7), so pretraining is not overwritten early.
            vit_ids = {id(p) for p in self.student.vit.parameters()}
            groups = [
                {"params": [p for p in params if id(p) not in vit_ids],
                 "lr": base_lr, "lr_scale": 1.0},
                {"params": [p for p in params if id(p) in vit_ids],
                 "lr": base_lr * vit_scale, "lr_scale": vit_scale},
            ]
        self.optimizer = torch.optim.AdamW(groups, lr=base_lr, weight_decay=wd)
        self.grad_clip = float(config.train.grad_clip)
        self.base_lr = float(config.train.lr)
        self.warmup_steps = int(config.get("train.warmup_steps", 0))
        self.freeze_last_layer_steps = int(
            config.get("head1.freeze_last_layer_steps", 0))
        self.lambda_dino = float(config.loss.lambda_dino)
        self.lambda_distance = float(config.loss.lambda_distance)
        self.lambda_change = float(config.loss.lambda_change)
        # Loss balancing (head2_archi.md section 7: "a coefficient alone does not
        # establish how much influence a head has"). "fixed" multiplies each loss by its
        # lambda (original behaviour). "grad_norm" reads each lambda as the head's target
        # gradient size RELATIVE TO DINO at the last shared layer (TET final norm), and
        # rescales the loss each step so that ratio holds. Run 3 showed why: with fixed
        # 0.5, Head 2's weighted loss was ~0.008 against DINO's ~3.7 and it never left a
        # constant guess; a large fixed lambda (Run 1, 20) instead collapsed DINO.
        self.balance = str(config.get("loss.balance", "fixed"))
        if self.balance not in ("fixed", "grad_norm"):
            raise ValueError(f"loss.balance must be fixed|grad_norm, got {self.balance!r}")
        self.balance_ema = float(config.get("loss.balance_ema", 0.9))
        self.balance_max_weight = float(config.get("loss.balance_max_weight", 50.0))
        self._shared_params = list(self.student.tet.norm.parameters())
        self._gnorm_ema = {}                 # head -> EMA of ||dL_head/d shared||
        # Head 2 constant-guess baseline: the best single prediction (running mean of the
        # log1p targets) scored with the same loss. Head 2 must beat it to be learning.
        self._h2_const = None
        self._h2_ema = {}                    # smoothed loss / const for the log line
        self.n_global = int(config.head1.num_global_teacher)
        # Temporal firewall: heads whose target is a temporal quantity read a time-blind
        # TET pass, so the answer is not handed to them through the elapsed-time/season
        # encodings. Absent keys (older configs) keep the original time-aware behaviour.
        self.blind_h1 = bool(config.get("head1.time_blind", False))
        self.blind_h2 = bool(config.get("head2.time_blind", False))
        self.blind_h3 = bool(config.get("head3.time_blind", False))
        # Uniform output over K prototypes gives a DINO loss of exactly log(K). A loss
        # pinned there means the backbone emits a constant embedding regardless of input
        # (representational collapse); training never recovers on its own.
        self._dino_chance = math.log(int(config.head1.num_prototypes))
        self._collapse_strikes = 0
        # The OTHER DINO collapse: every input mapped to the same prototype. The loss then
        # falls towards 0 (not log K) and the backbone gradient vanishes, so it looks like
        # fast learning. Tell them apart with the teacher's prototype usage over time: an
        # EMA (~100 steps) of the mean teacher distribution; exp(its entropy) is the
        # effective number of prototypes in use. Healthy: many; collapsed: ~1.
        self._t_usage = None
        self._dominance_strikes = 0

    # -- EMA ---------------------------------------------------------------------
    @torch.no_grad()
    def _ema_update(self, momentum: float):
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)
        for bs, bt in zip(self.student.buffers(), self.teacher.buffers()):
            bt.copy_(bs)
        self.head1.ema_update_head(momentum)

    @staticmethod
    def _backbone(runner, imgs, tmask, elapsed, span, season_ids, time_blind: bool):
        """Call a (possibly DataParallel) backbone runner with POSITIONAL arguments only.

        DataParallel scatters keyword arguments separately: a plain value such as
        ``time_blind`` is copied to every GPU, and when the batch has fewer samples than
        GPUs (the last batch of an epoch: 671 glaciers / batch 2 -> 1) the surplus replica
        receives the kwargs but no inputs and crashes ("forward() missing 5 required
        positional arguments"). Positional values are zipped with the tensor chunks, so
        surplus replicas are simply not run. Order = GlacierBackbone.forward's signature.
        """
        return runner(imgs, tmask, elapsed, span, season_ids, None, time_blind)

    # -- per-head loss computation ----------------------------------------------
    def _dino_loss(self, batch, elapsed, span, season_ids):
        views = batch["dino_views"]
        global_view_indices = [v for v, vw in enumerate(views)
                               if vw["view_type"] == "global"]
        # student logits for every view
        student_logits, student_valid, student_global_index = [], [], []
        for v, vw in enumerate(views):
            img = vw["img"].to(self.device, non_blocking=True)
            tmask = vw["timestamp_mask"].to(self.device)
            out = self._backbone(self._student_fwd, img, tmask, elapsed, span,
                                 season_ids, self.blind_h1)
            ts = out["timestamp_out"]                           # (B,T,D)
            B, T, D = ts.shape
            logits = self.head1.student_head(ts.reshape(B * T, D))
            valid = (tmask & vw["crop_valid"].to(self.device)).reshape(B * T)
            student_logits.append(logits)
            student_valid.append(valid)
            student_global_index.append(v)

        # teacher logits for global views only (no grad)
        teacher_logits, teacher_valid, teacher_is_global = [], [], []
        with torch.no_grad():
            for v in global_view_indices:
                vw = views[v]
                img = vw["img"].to(self.device, non_blocking=True)
                tmask = vw["timestamp_mask"].to(self.device)
                out = self._backbone(self._teacher_fwd, img, tmask, elapsed, span,
                                     season_ids, self.blind_h1)
                ts = out["timestamp_out"]
                B, T, D = ts.shape
                logits = self.head1.teacher_head(ts.reshape(B * T, D))
                valid = (tmask & vw["crop_valid"].to(self.device)).reshape(B * T)
                teacher_logits.append(logits)
                teacher_valid.append(valid)
                teacher_is_global.append(v)

        loss = self.head1.loss(student_logits, teacher_logits, student_valid,
                               teacher_valid, teacher_is_global, student_global_index)
        stats = self._teacher_stats(teacher_logits, teacher_valid)
        self.head1.loss.update_center(teacher_logits, teacher_valid)
        n_valid = int(sum(v.sum() for v in student_valid))
        return loss, {"n_dino_valid": n_valid, **stats}

    @torch.no_grad()
    def _teacher_stats(self, teacher_logits, teacher_valid) -> dict:
        p = self.head1.loss.teacher_probs_valid(teacher_logits, teacher_valid)
        if p is None:
            return {}
        ent = float(-(p * torch.log(p.clamp_min(1e-12))).sum(-1).mean())
        uniq = int(p.argmax(-1).unique().numel())
        mean_p = p.mean(0)
        self._t_usage = mean_p if self._t_usage is None else (
            0.99 * self._t_usage + 0.01 * mean_p)
        u = self._t_usage / self._t_usage.sum()
        eff = float(torch.exp(-(u * torch.log(u.clamp_min(1e-12))).sum()))
        return {"dino_teacher_entropy": ent, "dino_teacher_unique": uniq,
                "dino_teacher_tokens": int(p.shape[0]), "dino_protos_in_use": eff}

    def _distance_loss(self, batch, base_out):
        pairs = batch.get("distance_pairs", [])
        if not pairs:
            z = base_out["timestamp_out"]
            return z.sum() * 0.0, {"n_pairs": 0}
        ts = base_out["timestamp_out"]                          # (B,T,D)
        elapsed = batch["elapsed_years"]                        # (B,T) dates-derived (CPU ok)
        # head2_archi.md section 11.5: invalid timestamps (mostly cloud/nodata) must not
        # enter a pair; the sampler draws over every observation in the window.
        valid = batch.get("base_valid")
        if valid is not None:
            pairs = [(b, i, j) for (b, i, j) in pairs
                     if bool(valid[b, i]) and bool(valid[b, j])]
        if not pairs:
            return ts.sum() * 0.0, {"n_pairs": 0}
        zi, zj, targets = [], [], []
        for (b, i, j) in pairs:
            zi.append(ts[b, i]); zj.append(ts[b, j])
            targets.append(abs(float(elapsed[b, j] - elapsed[b, i])))
        zi = torch.stack(zi); zj = torch.stack(zj)
        target = torch.tensor(targets, device=self.device, dtype=torch.float32)
        pred = self.head2(zi, zj)
        loss, m = self.head2.compute_loss(pred, target)
        m["n_pairs"] = len(pairs)
        m.update(self._distance_constant_baseline(target))
        return loss, m

    @torch.no_grad()
    def _distance_constant_baseline(self, target: torch.Tensor) -> dict:
        """Score a constant prediction (running mean of log1p targets, updated AFTER
        scoring, so apart from the very first batch it never sees the batch it scores)
        with Head 2's own loss."""
        yt = torch.log1p(target.float())
        if self._h2_const is None:
            self._h2_const = float(yt.mean())
        const = torch.full_like(yt, self._h2_const)
        kind = self.head2.loss_kind
        if kind == "mae":
            c_loss = (const - yt).abs().mean()
        elif kind == "mse":
            c_loss = ((const - yt) ** 2).mean()
        else:
            c_loss = torch.nn.functional.smooth_l1_loss(const, yt)
        c_mae = (torch.expm1(const) - target.float()).abs().mean()
        self._h2_const = 0.99 * self._h2_const + 0.01 * float(yt.mean())
        return {"loss_distance_const": float(c_loss), "mae_years_const": float(c_mae)}

    def _change_loss(self, batch):
        intervals = batch.get("intervals", [])
        usable = [iv for iv in intervals
                  if bool(iv["view_a_valid"].all()) and bool(iv["view_b_valid"].all())]
        if len(usable) < 2:                                     # InfoNCE needs >=2 negatives
            dummy = next(self.head3.parameters())
            return dummy.sum() * 0.0, {"n_intervals": len(usable)}

        def run_view(key):
            imgs = torch.stack([iv[f"{key}_img"] for iv in usable]).to(
                self.device, non_blocking=True)                 # (N,2,6,o,o)
            N = imgs.shape[0]
            tmask = torch.ones(N, 2, dtype=torch.bool, device=self.device)
            gaps = torch.tensor([iv["gap_years"] for iv in usable], device=self.device)
            elapsed = torch.stack([torch.zeros(N, device=self.device), gaps], dim=1)
            span = gaps
            seasons = [[iv["season_i"], iv["season_j"]] for iv in usable]
            season_ids = seasons_to_ids(seasons, 2, self.device)
            out = self._backbone(self._student_fwd, imgs, tmask, elapsed, span,
                                 season_ids, self.blind_h3)
            reg = out["regional_out"]                           # (N,2,64,D)
            return reg[:, 0], reg[:, 1]

        r_i_a, r_j_a = run_view("view_a")
        r_i_b, r_j_b = run_view("view_b")
        loss, m = self.head3(r_i_a, r_j_a, r_i_b, r_j_b)
        m["n_intervals"] = len(usable)
        return loss, m

    # -- one step ----------------------------------------------------------------
    def train_step(self, batch, step, total_steps):
        self.student.train(); self.head1.train(); self.head2.train(); self.head3.train()
        self.optimizer.zero_grad(set_to_none=True)
        lr = self._apply_warmup(step)

        elapsed = batch["elapsed_years"].to(self.device)
        span = batch["span_years"].to(self.device)
        T = batch["base"].shape[1]
        season_ids = seasons_to_ids(batch["seasons"], T, self.device)

        with autocast_ctx(self.device.type, self.amp_dtype, self.amp_enabled):
            # base-view backbone pass (shared by Head 2); kept with grad.
            base_out = self._backbone(
                self._student_fwd, batch["base"].to(self.device, non_blocking=True),
                batch["timestamp_mask"].to(self.device), elapsed, span, season_ids,
                self.blind_h2)

            logs = {}
            l_dino, m1 = self._dino_loss(batch, elapsed, span, season_ids); logs.update(m1)
            l_dist, m2 = self._distance_loss(batch, base_out); logs.update(m2)
            l_change, m3 = self._change_loss(batch); logs.update(m3)

        w_dino, w_dist, w_change = self._loss_weights(
            {"dino": l_dino, "distance": l_dist, "change": l_change}, logs)
        total = w_dino * l_dino + w_dist * l_dist + w_change * l_change

        self.scaler.scale(total).backward()
        self.scaler.unscale_(self.optimizer)
        self._freeze_prototypes(step)
        all_params = [p for g in self.optimizer.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(all_params, self.grad_clip)
        bb_grad_norm = self._backbone_grad_norm()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        momentum = _cosine(step, total_steps, float(self.cfg.head1.ema_momentum_start),
                           float(self.cfg.head1.ema_momentum_end))
        self._ema_update(momentum)

        logs.update({
            "loss_total": float(total.detach()), "loss_dino": float(l_dino.detach()),
            "loss_distance": float(l_dist.detach()), "loss_change": float(l_change.detach()),
            "backbone_grad_norm": bb_grad_norm, "ema_momentum": momentum, "lr": lr,
        })
        self.metrics.log(step, **logs)
        return logs

    def _loss_weights(self, losses: dict, logs: dict):
        """Return (w_dino, w_distance, w_change).

        fixed:     the configured lambdas.
        grad_norm: w_k = clamp(lambda_k * G_dino / G_k, lambda_k, max_weight), where G is
                   an EMA of the gradient norm each loss sends to the shared TET final
                   norm. A head whose push on the backbone falls below lambda_k times
                   DINO's is lifted back to it; a head is never weighted below lambda_k.
                   Weights are constants (detached); only the head losses carry gradient.
        """
        lam = {"dino": self.lambda_dino, "distance": self.lambda_distance,
               "change": self.lambda_change}
        if self.balance == "fixed":
            return lam["dino"], lam["distance"], lam["change"]

        scale = float(self.scaler.get_scale()) if self.amp_enabled else 1.0
        for name, loss in losses.items():
            if not loss.requires_grad:
                continue
            grads = torch.autograd.grad(loss * scale, self._shared_params,
                                        retain_graph=True, allow_unused=True)
            grads = [g for g in grads if g is not None]
            if not grads:
                continue                     # e.g. Head 3 dummy loss (too few intervals)
            g = float(torch.norm(torch.stack([x.float().norm() for x in grads]))) / scale
            if not math.isfinite(g) or g <= 0.0:
                continue                     # fp16 overflow step, or an empty-pair batch
            logs[f"gnorm_shared_{name}"] = g
            prev = self._gnorm_ema.get(name)
            self._gnorm_ema[name] = g if prev is None else (
                self.balance_ema * prev + (1 - self.balance_ema) * g)

        g_dino = self._gnorm_ema.get("dino")
        w = {"dino": lam["dino"]}
        for name in ("distance", "change"):
            g_k = self._gnorm_ema.get(name)
            if g_dino is None or g_k is None:
                w[name] = lam[name]          # nothing measured yet: fall back to lambda
            else:
                # Floor at lambda: balancing only LIFTS a head whose gradient falls behind
                # DINO's; it never cuts one. Early on DINO sits near log(K) and sends
                # almost no gradient, so an unfloored ratio muted Heads 2 and 3 (Run 4
                # attempt 1: w_dist ~0.1, w_change 0.01). With the floor, early training
                # is Run 3's fixed weighting and Head 2 is boosted once DINO's grows.
                w[name] = min(max(lam[name] * g_dino / g_k, lam[name]),
                              max(self.balance_max_weight, lam[name]))
        logs["w_distance"], logs["w_change"] = w["distance"], w["change"]
        return w["dino"], w["distance"], w["change"]

    def _apply_warmup(self, step: int) -> float:
        if self.warmup_steps <= 0:
            return self.base_lr
        lr = self.base_lr * min(1.0, (step + 1) / self.warmup_steps)
        for group in self.optimizer.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        return lr

    def _freeze_prototypes(self, step: int) -> None:
        """Reference DINO cancels last-layer grads early; uniform prototype output is a
        zero-gradient fixed point, so the layer must not race ahead of the backbone."""
        if step >= self.freeze_last_layer_steps:
            return
        for p in self.head1.student_head.last_layer.parameters():
            p.grad = None

    def _check_collapse(self, dino_loss: float) -> None:
        if dino_loss < self._dino_chance - 0.01:
            self._collapse_strikes = 0
            return
        self._collapse_strikes += 1
        if self._collapse_strikes == 3 or self._collapse_strikes % 20 == 0:
            self.log.warning(
                "COLLAPSE: dino %.4f is at chance log(K)=%.4f for %d consecutive logs. "
                "The backbone is emitting a constant embedding. Stop and resume from a "
                "pre-collapse checkpoint; continuing will not recover.",
                dino_loss, self._dino_chance, self._collapse_strikes)

    def _smooth_head2(self, logs: dict) -> None:
        """Running averages of Head 2's loss and its constant-guess loss over batches
        that had pairs. 'head2 avg' must drop below 'const' for Head 2 to be learning;
        equal values mean it is outputting one number for every pair (Run 3)."""
        if not logs.get("n_pairs") or "loss_distance_const" not in logs:
            return
        for key, val in (("loss", logs["loss_distance"]),
                         ("const", logs["loss_distance_const"])):
            prev = self._h2_ema.get(key)
            self._h2_ema[key] = val if prev is None else 0.98 * prev + 0.02 * val

    def _check_dominance(self, step: int, protos_in_use) -> None:
        if protos_in_use is None or step < 200:     # usage EMA needs ~100 steps to fill
            return
        if protos_in_use >= 4.0:
            self._dominance_strikes = 0
            return
        self._dominance_strikes += 1
        if self._dominance_strikes == 3 or self._dominance_strikes % 20 == 0:
            self.log.warning(
                "COLLAPSE (dominant prototype): the teacher has used only %.1f effective "
                "prototypes over the last ~100 steps. A falling dino loss here is NOT "
                "learning: every input maps to the same output. Stop and resume from an "
                "earlier checkpoint.", protos_in_use)

    @torch.no_grad()
    def _backbone_grad_norm(self) -> float:
        grads = [p.grad.detach().norm() for p in self.student.parameters()
                 if p.grad is not None]
        if not grads:
            return 0.0
        return float(torch.norm(torch.stack(grads)))

    # -- epoch loop --------------------------------------------------------------
    def fit(self, loader, epochs: int, start_epoch: int = 0, start_step: int = 0,
            deadline: float | None = None):
        """``epochs`` is always the TOTAL target, so the EMA/momentum schedule stays on
        the same curve when a run is resumed partway through.

        ``deadline`` (a ``time.time()`` value) stops training cleanly after the last epoch
        that fits: after each saved epoch, the next one starts only if the slowest epoch so
        far (plus 10%) still ends before the deadline. Used for Kaggle commit runs, which
        are killed at 12 h; the run is then resumed from ``ckpt_latest.pt``."""
        total_steps = max(1, epochs * len(loader))
        step = start_step
        slowest = 0.0
        for epoch in range(start_epoch, epochs):
            t_epoch = time.time()
            dataset = getattr(loader, "dataset", None)   # plain iterables are fine too
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch)
            for batch in loader:
                logs = self.train_step(batch, step, total_steps)
                self._smooth_head2(logs)
                if step % int(self.cfg.train.log_every) == 0:
                    self.log.info(
                        "step %d | total %.4f | dino %.4f dist %.4f change %.4f | "
                        "gnorm %.3f | pairs %d intervals %d | w_dist %.2f w_change %.2f | "
                        "head2 avg %.4f vs const %.4f | t_ent %.2f protos %.0f",
                        step, logs["loss_total"], logs["loss_dino"],
                        logs["loss_distance"], logs["loss_change"],
                        logs["backbone_grad_norm"], logs.get("n_pairs", 0),
                        logs.get("n_intervals", 0),
                        logs.get("w_distance", self.lambda_distance),
                        logs.get("w_change", self.lambda_change),
                        self._h2_ema.get("loss", float("nan")),
                        self._h2_ema.get("const", float("nan")),
                        logs.get("dino_teacher_entropy", float("nan")),
                        logs.get("dino_protos_in_use", float("nan")))
                    self._check_collapse(logs["loss_dino"])
                    self._check_dominance(step, logs.get("dino_protos_in_use"))
                step += 1
            # A checkpoint is ~3 GB (student + teacher + heads + AdamW moments), so one
            # per epoch would exceed a 20 GB working disk well before 20 epochs. Always
            # refresh a single rolling `ckpt_latest.pt` for resumption, and keep numbered
            # milestones only every `ckpt_every` epochs (0 = latest only).
            heads = {"head1": self.head1, "head2": self.head2, "head3": self.head3}
            save_checkpoint(self.out / "ckpt_latest.pt", step, self.student, self.teacher,
                            heads, self.optimizer, self.cfg, extra={"epoch": epoch})
            every = int(self.cfg.get("train.ckpt_every", 0))
            if every > 0 and (epoch + 1) % every == 0:
                save_checkpoint(self.out / f"ckpt_epoch{epoch}.pt", step, self.student,
                                self.teacher, heads, self.optimizer, self.cfg,
                                extra={"epoch": epoch})
            self.log.info("epoch %d done (step %d) -> ckpt_latest.pt", epoch, step)
            slowest = max(slowest, time.time() - t_epoch)
            if (deadline is not None and epoch + 1 < epochs
                    and time.time() + 1.1 * slowest > deadline):
                self.log.info("time budget reached: stopping after epoch %d (step %d); "
                              "resume from ckpt_latest.pt to continue (%d epochs left)",
                              epoch, step, epochs - epoch - 1)
                break
        self.metrics.close()
        return step
