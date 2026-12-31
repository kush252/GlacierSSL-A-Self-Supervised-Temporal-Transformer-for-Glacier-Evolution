# Project log

A running record of what was built, run, found and fixed, so the project can be picked up
without the conversations it came from. When something breaks, start with
[§6 Troubleshooting index](#6-troubleshooting-index). Add new entries to §3 (newest at the
bottom) and update §1.

Related docs:
- [`architecture_review.md`](architecture_review.md): design diagnosis and fixes, Nov 2026
- [`decision_ledger.md`](decision_ledger.md): every deviation from the spec, with config keys
- [`../README.md`](../README.md): how to run everything
- `../../DOCS/`: the original architecture spec
- `../../pipelines/event_labeling/README.md`: event ground truth
- `../../../research/evaluation_plan/README.md`: the paper's evaluation plan

---

## 1. Current state (2026-12-06)

| Item | State |
|---|---|
| Trained checkpoint | Run 3 (`glacier-ssl-checkpoints-non-collapse-actual`, step 6720, epoch 19). Trained **before** the architecture review, so none of the review's changes apply to it |
| Its evaluation | Done on all 370 held-out glaciers: `full36` and `window8` (§5). Verdict: learned little; Head 2 is a constant predictor |
| Architecture review | Implemented, tested and pushed (`8a96631`). Every change is a config flag |
| Head 2 starvation fix | Done 2026-12-06: `loss.balance: grad_norm` (default) + constant-guess logging (§3, §7 item 1). Tested on CPU only; first GPU run is Run 4 |
| Next run (Run 4) | **Not started.** Retrain from scratch in a fresh notebook (README Kaggle flow): Prithvi weights, no `--resume` from Run 3, save to a new checkpoint dataset |
| Event labels | Pipeline built (`pipelines/event_labeling/`), sample labels exist; full labelling not done |
| Git | `main` = `origin/main`. History rewritten on 2026-11-10 to remove Claude co-author lines (§4) |

---

## 2. Reference facts

**Dataset**
- 1041 glaciers: **671 train / 370 test**. The split comes from the DB's region assignment and
  is enforced by glacier identity.
- 36 observations per glacier: 4 seasons (DJF/MAM/JJA/SON) × 2016–2024, so 37,476
  observations in total.
- 6 bands (B02 B03 B04 B08 B11 B12) + SCL, 512×512, masked to the GLIMS outline and
  anisotropically resized. **Never measure areas on these tiles.**
- About 33 GB on disk, in 262k files.
- The manifest's `region` field holds glacier names, not regions. The eval uses k-means
  geographic clusters instead.
- 168 folder names were sanitised for Kaggle. The mapping is logged in
  `src/artifacts/kaggle_sanitize/renames.json`, and `sanitize_for_kaggle.py --revert` undoes it.
- The SQLite DB still has the **old** names. Don't rebuild the manifest from it without
  re-sanitising.

**Model**
- ViT-B/16 → HPE (64 regions) → TET (8 blocks), with 3 heads. About 167M params.
- Default loss weights: `lambda_dino 1.0`, `lambda_distance 0.5`, `lambda_change 0.5`.
- Chance levels:
  - **DINO:** `log(8192) = 9.0109`. A DINO loss pinned at this value means the backbone has collapsed.
  - **InfoNCE:** `log(n_intervals)`.

**Kaggle**
- User `thorfromasgard`. Hardware: 2× T4. Internet must be ON.
- Paths:
  - code at `/kaggle/working/glacier` (git clone)
  - config at `/kaggle/working/kaggle_local.yaml`, written by Cell 2
  - data at `/kaggle/input/datasets/thorfromasgard/glacier-custom-v1`
- Datasets:
  - `glacier-ssl-checkpoints`: early runs, collapsed
  - `glacier-ssl-checkpoints-non-collapse-actual`: Run 3
  - `glacier-ssl-eval`: evaluation results, created 2026-11-10
- Speed: about 6.4 s/step, 336 steps/epoch (~36 min/epoch), 6720 steps for 20 epochs.
- Sessions are capped at 12 h. `/kaggle/working` is wiped when a session ends, and its
  disk is capped at 20 GB. A checkpoint is ~3 GB.
- A notebook stays on the dataset **version** it was attached with. After pushing a new
  version, update the input in the side panel.

**Local**
- Windows. Use `venv/` for everything.
- No GPU locally: CPU-only torch.
- Eval runs with `--workers 0` locally, because DataLoader workers crash on Windows spawn.

**Git rules**
- No Claude co-author or attribution lines in commits or PRs.
- Repo root is `implementation/`. Remote:
  `github.com/kush252/GlacierSSL-A-Self-Supervised-Temporal-Transformer-for-Glacier-Evolution`.

---

## 3. Timeline

### 2026-07-08 → 2026-07-25: data
- Built the Sentinel-2 download pipeline (Planetary Computer → GeoTIFF + SQLite state
  store) and the data notebooks.
- Made `requirements.txt` Kaggle-compatible.

### 2026-10-11 → 2026-10-13: build and Kaggle preparation
- Built the full SSL system from `DOCS/` in phases (`2817344`).
- Wrote the phase-0 docs: discrepancy report, decision ledger, tensor contract.
- Tidied the repo:
  - `glacier_evolution_pipeline/` → `pipelines/evolution/`
  - data scripts → `pipelines/data_installation/`
  - notebooks → `notebooks/`
  - GLIMS → `assets/glims/`
- Added GPU support: AMP, DataParallel, fused SDPA.
- **Kaggle upload failed** on forbidden characters in 128 region folder names (168 renames
  in all). Fixed with `sanitize_for_kaggle.py`, which is reversible.
- **Upload was slow.** It was first blamed on file count, but the real limit was the
  home upload bandwidth. The data went up as one zip.

### 2026-11-04: first training attempts (Kaggle)
- Added the pre-training audit `verify_system.py` (`0391b55`). It now reports 59/59.
- Fixed a NaN/Inf gradient bug (`ef6df3a`).
- **OOM at `max_length 4`.** All 7 backbone calls per step keep their activations until
  backward. Fixed with gradient checkpointing, which is bit-exact (`3a9129c`).
- Added `--resume`. `ckpt_every 0` keeps only `ckpt_latest.pt` (`3ef5668`).
- **Run 1:** `lambda_distance 20` (`8adcb90`). It collapsed at step ~875.
- **Run 2:** `lambda_distance 0.5` (`fc540ba`). It also collapsed, at step ~1030. Resuming a
  collapsed checkpoint can't recover: uniform output is an exact zero-gradient fixed point.
- Added the DINO **LR warmup** and `freeze_last_layer`, plus the `COLLAPSE:` log warning,
  and lowered `lr` to 2e-4 (`f8250d7`).
- **Run 3** started from scratch.

### 2026-11-05 → 2026-11-07: Run 3 completes
- At step ~2635, `dino` was 3.7–6.3, far below 9.01, so there was no collapse.
- Finished at step 6720, epoch 19. Saved to `glacier-ssl-checkpoints-non-collapse-actual`.

### 2026-11-07 → 2026-11-09: evaluation suite and first local evaluation
- Built the label-free eval suite (`4980c1e`):
  - library code in `src/glacier_ssl/eval/`
  - entry point `src/scripts/evaluate.py`
  - tests in `tests/test_eval.py`
  - results in `src/artifacts/eval/<run>/`
- Ran it locally on Run 3, 40 test glaciers: `output__step6720__20261109_103531__full`.
  Robustness was stopped part-way, so 4 of 5 tests are complete.

### 2026-11-09: architecture review (`8a96631`)
Four causes were found and fixed; full detail is in `architecture_review.md`:
1. **Temporal firewall.** Heads 2 and 3 now read a time-blind TET pass.
2. **Sentinel-2 processing baseline ≥04.00 adds +1000 DN** to 33% of scenes. Fetched each
   scene's baseline from STAC with `fetch_processing_baselines.py`, set
   `harmonize_baseline: true`, and refit the normalisation stats
   (`train_stats_harmonized.json`).
3. **Sparse multi-year windows** (`sparse_prob 0.5`). Training windows previously spanned
   ≤1.75 yr.
4. **Pretrained ViT.** `load_pretrained` had never been called. It's rewritten and wired in
   with Prithvi-EO-1.0-100M at a 0.1× learning rate.

Also: Head 2 pairs now skip invalid timestamps, and the eval gained a `pretrained`
baseline. Tests: 77 pass. Old checkpoints still evaluate with their original behaviour.

In parallel (separate conversation), the event-labelling pipeline was built in
`pipelines/event_labeling/`, along with the paper evaluation plan.

### 2026-11-10: git cleanup, docs, full Kaggle evaluation
- VSCode showed 743 pending files: 612 were the event-labelling download cache. Added
  `.gitignore` rules for `pipelines/event_labeling/cache/` and
  `src/artifacts/manifests/*.bak`, then committed the event-labelling pipeline and the
  first eval results (`a859f37`).
- Rewrote history to remove the Claude co-author lines and force-pushed (§4).
- README: git-based Kaggle flow, Prithvi download step, eval baselines, git hygiene
  (`b75c4c7`).
- External novelty report (`GlacierSSL_Novelty_Publishability_Assessment.md`, kept outside
  the repo; the first report is `research/glacier_ssl_novelty_report.md`), score 6/10. It
  flagged the Head 2 time-encoding shortcut because it read `DOCS/`, which doesn't
  describe the firewall. The code already has the fix.
- Kaggle evaluation of Run 3 on all 370 test glaciers, `full36` and `window8` (§5).
- **Eval upload failed:** first a 403, then "Path must be unique". Fixed by uploading from
  a clean folder (§6). README step 7 and the probe-convergence fix were committed as
  `e8e2db1`.
- Analysed both runs. **Head 2 is a constant predictor.** This corrects the review's
  shortcut explanation for Head 2 (§8).

### 2026-12-06: Head 2 gradient-starvation fix
- Reviewed the Kaggle notebook used for Run 3 (`temp/glacier-ssl-train.ipynb`, not in
  git). Everything in it matches this log. Its last cell's "Invalid folder" came from a
  later session after `/kaggle/working` was wiped; the upload had already succeeded.
- New `loss.balance` (`trainer._loss_weights`). `grad_norm` (now the default) measures
  each loss's gradient norm at the shared TET final norm, EMA-smoothed (`balance_ema`
  0.9), and sets `w_k = lambda_k * G_dino / G_k`, capped at `balance_max_weight` 50. So
  each lambda now means "this head's push on the backbone relative to DINO's".
  `fixed` = Runs 1–3. Cost: one small `autograd.grad` per head per step, down to that
  norm only.
- Head 2 constant-guess baseline: `loss_distance_const` / `mae_years_const` in
  `metrics.jsonl`; the log line prints `head2 avg X vs const Y` (running averages).
  Head 2 is learning only if X stays clearly below Y.
- CPU sanity (small config): `w_distance` ≈ 9, `w_change` ≈ 0.2. Head 3, not DINO, was
  the largest push on the shared layer. 79/79 tests, verify_system 59/59 on CPU.
- **Untested:** the AMP + DataParallel path of the balancer (needs GPU). Watch the first
  Run 4 log lines for `w_dist`/`w_change` being finite and not pinned at 50.

### 2026-12-06: Run 4 attempt 1 stopped at step ~90; balancer floored at lambda
- Prithvi 149/149 loaded; AMP + DataParallel balancer ran fine (finite weights).
- But the unfloored ratio **cut** the heads: `w_dist` ~0.1, `w_change` 0.01. Early on
  DINO sits near log(K) and sends little gradient, so `lambda * G_dino / G_k` is small.
  Backbone gnorm fell 2.57 → ~0.45 as Head 3 was muted. Head 2's gradient at the shared
  norm was ~4× DINO's at this stage: its starvation is a LATE-training effect (DINO
  grows), consistent with Run 3's end-of-run loss sizes.
- Fix: `w_k = clamp(lambda_k * G_dino / G_k, lambda_k, max)`. Balancing only lifts a head
  that falls behind; early training equals Run 3's fixed weighting.
- Restart Run 4 from scratch (fresh clone). Expect `w_dist 0.50 w_change 0.50` early;
  `w_dist` should rise above 0.50 as dino drops.

### 2026-12-06: Run 4 attempt 2 crashed at the end of epoch 0 (step ~335)
- `TypeError: GlacierBackbone.forward() missing 5 required positional arguments` in
  DataParallel replica 1. Cause: 671 train glaciers / batch 2 → the last batch has
  B=1. `nn.DataParallel` scatters kwargs separately; the plain `time_blind=` kwarg is
  copied to both GPUs, so the second replica got kwargs but no inputs. Run 3 never hit
  it because `time_blind` was added after Run 3. No checkpoint was written (the crash
  came before the end-of-epoch save).
- Fix: every backbone call goes through `SSLTrainer._backbone`, which passes all
  arguments positionally (positional values are zipped with the tensor chunks, so the
  surplus replica just isn't run). Regression test: B=1 batch + no-kwargs spy.
- Epoch 0 observations: weights stayed at the 0.50 floor (dino only reached ~8.3–8.8);
  backbone gnorm 1–3; `head2 avg` stayed slightly ABOVE `const` all epoch
  (0.148 vs 0.143 at step 330). Head 2 is not learning yet. Recheck after epoch 2–3.

### 2026-12-06 → 12-08: Run 4 attempt 3 (stopped by hand at step 630) and DINO diagnostics
- Crash fix confirmed: `epoch 0 done (step 336)` written. Balancer lifted `w_dist` to
  0.6–2.9 once DINO's gradient grew (from step ~355).
- DINO left chance at ~step 380 and swung between ~1 and ~8.6 per batch (0.95 at 595,
  1.09 with gnorm 0.030 at 605). Ambiguous: sharp-teacher learning, or the start of a
  dominant-prototype collapse (loss → 0, gradient → 0), which the old detector (pinned at
  log K) cannot see.
- Head 2 stayed 2–4% above the constant guess through step 630, even while boosted.
  Run 3's window8 eval already showed why this is likely the task, not a bug: a ridge
  probe on appearance-only features (pre-TET `visual_pool`, student or random weights)
  matches the median-gap guess (0.357 vs 0.366 yr), while date-visible features give
  0.061. No Head 2 change made; Run 4's eval (with the `pretrained` baseline) decides.
- Added: teacher entropy (`dino_teacher_entropy`), distinct argmax prototypes per batch,
  and `dino_protos_in_use` = exp(entropy of a ~100-step EMA of mean teacher probs). Log
  line shows `t_ent` and `protos`; a `COLLAPSE (dominant prototype)` warning fires when
  protos < 4 for 3 consecutive logs after step 200.

### 2026-12-08 → 12-21: Run 4 checkpoint after 4 epochs (step 1344)
- Trained at commit `3429653` from Prithvi; 4 epochs in one clean stretch (no gaps in
  `metrics.jsonl`). Later sessions kept timing out on inactivity, so training paused here.
  Local copy: `src/output/kaggleoutput/checkpoint4/` (`step` 1344, 2 param groups).
- Stable: no NaN, no collapse warning, LR reached 2e-4, backbone grad norm 2.1 → 0.7.
- DINO: 8.87 (ep 0) → 6.05 → 5.42 → 5.47, so it plateaued from epoch 2. `protos` fell from
  ~7700 to ~400 and held there: a healthy number of prototypes over ~200 glaciers. Per batch
  (2 glaciers, ~18 teacher tokens) the teacher picks 1.5–3.7 distinct prototypes, as
  expected when views of one glacier agree. Teacher entropy is bimodal: about 19% of batches
  are sharp (entropy ~1.4, loss < 3) and 35% near uniform (entropy ~8, loss > 7).
- Head 2 = constant guess: loss / const ≈ 1.00 in every epoch (MAE 0.986 vs 0.9997 yr).
  This matches Run 3's evidence that elapsed time is hard to decode without dates.
- Head 3: InfoNCE loss 0.63 → 0.49 (0.42 in the last 112 steps), accuracy 0.75 → 0.77.
  Accuracy was already 0.88 at step 0, so the in-batch task is easy.
- Balancer: `w_distance` peaked ~1.1 and is back at the 0.5 floor; `w_change` stayed at 0.5.
- Next: evaluate this checkpoint (full36 + window8, with the `pretrained` baseline) before
  spending ~14 h on the remaining 16 epochs.

### 2026-12-21 → 12-23: Run 4 (step 1344) evaluation, Kaggle commit run
- Notebook `src/notebooks/kaggle_eval_run4.ipynb` (Save & Run All). Headlines:
  `src/artifacts/eval/kaggle_run4/results_index.jsonl` (zips with figures still on Kaggle).
- **Head 2 has no signal, for any encoder.** Probes on the time-blind features give the same
  MAE for the student, random weights and Prithvi: 0.354/0.354/0.352 yr (window8) and
  1.69/1.69/1.68 yr (full36). Head 2 predicts about a constant: Spearman 0.03 (window8) and
  0.02 (full36). Even raw-pixel change between same-season scenes barely tracks the gap
  (ρ = 0.07). Run 3's Spearman of 0.48 came from the time encodings it could still see
  before the firewall. Conclusion: elapsed time is not visible in appearance at this scale.
  More epochs will not fix it.
- **Embeddings organise by state/season, not glacier identity.** Same-season state
  retrieval, full36 top-1: student 0.65, Run 3 0.51, random 0.32, Prithvi 0.02, raw pixels
  0.73. Identity P@1: student 0.11, random 0.13, Run 3 0.39, raw pixels 0.95. The
  `pretrained`/`random` baselines are dominated by the date encodings passing through an
  untrained TET (gap Spearman 0.97/0.61), so they are not clean appearance baselines.
- Geographic / latitude probes: best of all models at window8 (0.82 / 0.75), below the
  baselines at full36 (0.64 / 0.65). Robustness is much better than Run 3: drift with 75%
  of timestamps dropped is 0.02 vs 0.17.
- **Context-span regime jump (full36 sequence-length test):** windows of 2–8 contiguous
  timestamps give drift ≈ 0.8–1.1 against the full-sequence embedding; 12+ give ≈ 0.01.
  The eval code treats all lengths alike.
- **Controlled test (CPU, 6 test glaciers, step-1344 student):** the switch depends on the
  time SPAN, not the number of timestamps. Drift vs full36: 4 timestamps over the whole
  record 0.02; 8 over 12 slots (2.75 y) 0.005; 9 contiguous (1.99 y) 0.76; 10 contiguous
  (2.31 y) 0.05. The switch is at about 2 years.
- Cause: `_sample_window_indices` drew sparse windows from the WHOLE record. A window of
  6–8 timestamps spanned 2–3 years in only 0.1% of draws (real manifest, 6000 draws), so
  the TET learned two regimes: contiguous (< ~2 y) and spread-out.

### 2026-12-23: sampler fix + time-budgeted training for Kaggle commit runs
- `sampling.window.sparse_span: subrange` (new default): a sparse window covers a random
  block of the record, sized uniformly from the window length to the whole record, with
  both block ends kept. Windows of 6–8 timestamps spanning 2–3 y: 0.1% → 5.4%; spanning
  1.8–4 y: 7% → 19%. `full` keeps the Run 4 behaviour as an ablation row.
- `train.py --time-budget-hours H`: after each saved epoch, the next one starts only if
  1.1× the slowest epoch still fits, so a Kaggle commit run (killed at 12 h) always ends
  on a saved checkpoint. A checkpoint already at the final epoch exits without training.
- Notebooks: `src/notebooks/kaggle_train_run4.ipynb` (resume the newest Run 4 checkpoint
  among the inputs; two commits for the remaining 16 epochs) and
  `src/notebooks/kaggle_eval_run4.ipynb`.
- Tests: 84 passed; verify_system 59/59 on CPU.
- Run 4 continues from step 1344 with the new sampler, so epochs 0–3 used `full` and
  epochs 4+ use `subrange`. Record this in the paper's training details.

### 2026-12-24 → 12-26: Run 4 commit 1 (epochs 4–14, step 1344 → 5040)
- Ran in 10.25 h (~53 min/epoch); the time budget stopped it cleanly after epoch 14.
  5 epochs left (15–19). The epoch-14 checkpoint is kept in this Kaggle version's Output.

| epoch | dino | t_ent | protos | head2/const | change | infonce_acc |
|---|---|---|---|---|---|---|
| 4 | 6.93 | 6.71 | 2475 | 1.000 | 0.455 | 0.784 |
| 5 | 7.59 | 7.38 | 4809 | 1.004 | 0.440 | 0.786 |
| 6 | 7.15 | 6.95 | 4073 | 1.000 | 0.419 | 0.787 |
| 7 | 6.39 | 6.16 | 2345 | 0.993 | 0.415 | 0.790 |
| 8 | 5.43 | 5.17 | 1016 | 0.996 | 0.405 | 0.806 |
| 9 | 4.83 | 4.56 | 526 | 0.981 | 0.395 | 0.806 |
| 10 | 4.54 | 4.25 | 385 | 0.993 | 0.379 | 0.818 |
| 11 | 4.35 | 4.02 | 327 | 0.971 | 0.367 | 0.828 |
| 12 | 4.14 | 3.84 | 283 | 0.967 | 0.349 | 0.842 |
| 13 | 3.98 | 3.66 | 245 | 0.972 | 0.339 | 0.838 |
| 14 | 3.82 | 3.51 | 219 | 0.980 | 0.330 | 0.847 |

- The sampler switch at epoch 4 pushed DINO back up (protos 440 → 4809 at epoch 5), then it
  re-sharpened steadily. Teacher entropy is no longer bimodal. DINO loss minus teacher
  entropy (the student–teacher KL) stays ~0.3, so the student tracks the teacher.
- **Watch:** prototype use is still falling (219, below epoch 3's 440). This is not a
  full collapse (exp(3.5) ≈ 33 effective prototypes per sample), but if the final
  evaluation is worse than step 1344, also evaluate the epoch-14 checkpoint.
- Head 2 is below the constant for the first time (0.97–0.98), but only by 2–3%.
- Head 3 improves steadily: change loss 0.455 → 0.330, InfoNCE acc 0.78 → 0.85.

### 2026-12-26 → 12-28: Run 4 commit 2 (epochs 15–19, step 5040 → 6720): training complete

| epoch | dino | t_ent | protos | head2/const | change | infonce_acc |
|---|---|---|---|---|---|---|
| 15 | 3.73 | 3.41 | 200 | 0.957 | 0.478 | 0.756 |
| 16 | 3.70 | 3.35 | 184 | 0.969 | 0.463 | 0.771 |
| 17 | 3.65 | 3.34 | 189 | 0.957 | 0.431 | 0.774 |
| 18 | 3.60 | 3.30 | 185 | 0.978 | 0.433 | 0.785 |
| 19 | 3.64 | 3.33 | 178 | 0.958 | 0.430 | 0.786 |

- **Restart dip in Head 3:** change loss 0.330 → 0.478 and InfoNCE acc 0.847 → 0.756 across
  the epoch 14 → 15 restart, recovering only to 0.430 / 0.786 by epoch 19. DINO continued
  smoothly. Not explained by the checkpoint: models, heads (incl. the DINO center),
  optimizer and step are all restored, and data windows are seeded by epoch. Only the
  grad-norm EMA and the AMP GradScaler reset, and both recover within tens of steps. No
  dip at the first restart (epoch 3 → 4). Open: inspect the per-step logs of both commits
  (bundled by the final eval notebook) around step 5040.
- Head 2 settles at 0.96–0.98 of the constant. Prototypes in use flatten at ~180.
- Both epoch 14 (step 5040) and epoch 19 (step 6720) are evaluated, since Head 3 was
  better at epoch 14.
- New: `src/scripts/eval_regime.py` (the window-span regime test as a script, replacing the
  scratch version) and `src/notebooks/kaggle_eval_final.ipynb` (full suite on every new
  Run 4 checkpoint attached; regime test on all of them incl. step 1344; bundles the
  training logs).

### 2026-12-28: final Run 4 evaluation (step 6720, epoch 19) vs step 1344
Results in `src/artifacts/eval/kaggle_final/` (epoch 14 was not attached, so not evaluated).

| metric (student) | step 1344 | step 6720 | raw pixels / best baseline |
|---|---|---|---|
| Head 2 Spearman, window8 / full36 | 0.03 / 0.02 | 0.06 / 0.03 | n/a |
| time-blind ridge probe MAE, full36 (yr) | 1.69 | 1.69 | random 1.69 |
| same-season state retrieval top-1, window8 / full36 | 0.46 / 0.65 | 0.50 / 0.69 | |
| identity P@1, full36 | 0.11 | 0.14 | random 0.13 |
| embedding distance vs pixel change (same season, ρ), full36 | 0.72 | 0.76 | |
| geographic probe, window8 / full36 | 0.82 / 0.64 | 0.73 / 0.60 | random 0.77 / 0.69 |
| effective rank, full36 | 19.9 | 16.8 | random 61 |
| η² season within glacier / year within glacier, full36 | 0.41 / 0.02 | 0.45 / 0.01 | |

- Five times more training changed little: slightly better state retrieval and
  pixel-change tracking; worse geography probes and lower rank. The embedding is
  organised by season (η² 0.45), with almost no year-to-year component (0.01).
- Head 2 still carries no time signal. Raw same-season pixel change vs gap is also only
  ρ 0.07, so elapsed time over a few years may simply not be recoverable from these tiles.
- **Regime test (40 glaciers):** the fix **softened** the 2-year switch but did not remove it.

| span (yr) | 0–1 | 1–1.5 | 1.5–2 | 2–2.5 | 2.5–3 | 3–4 | ≥4 |
|---|---|---|---|---|---|---|---|
| drift, step 1344 (old sampler) | 0.98 | 0.85 | 0.77 | 0.28 | 0.005 | 0.013 | 0.023 |
| drift, step 6720 (subrange from epoch 4) | 0.84 | 0.75 | 0.64 | 0.47 | 0.089 | 0.008 | 0.023 |

  The cliff at 2.0–2.3 y became a slope over 2–3 y; windows under 2 y still embed very
  differently from the full record.
- Restart dip: Head 3 is already at 0.47 in the first 20 steps after the restart (epoch-14
  mean 0.33), so the change happens at the moment of restart, not gradually. Head 3 has no
  unsaved state (temperature is config; all layers are in the state dict). Still unexplained.
  The run-1 per-step log was not attached, so the two sides cannot be compared.
- LR is warmup then constant (0.0002 on Kaggle); there is no cosine decay.

### 2026-12-28: scaling the event labels (7 → 670 glaciers)
- State before: `pipelines/event_labeling/output/run_final` had 7 glaciers / 28 windows
  (Retreat 12, Ambiguous 8, Stable 5, Insufficient 2, Fragmentation 1; tier A only 2).
- Timing pilot (4 new test glaciers, `output/pilot_timing`): ~3.3 min per glacier
  (download-bound). 6 of 16 windows were Ambiguous (opposite significant votes): watch this rate.
- New `pipelines/event_labeling/run_batch.py`: resumable (per-glacier DONE/FAILED; rerun to
  resume), zone-stratified sampling, per-glacier seeded windows (full record + 3 random),
  `--prune-cache` (cache −87 %), label-stratified blind review sample.
- Running: `output/batch_v1`, all 370 test glaciers, then 300 train glaciers (zone-stratified:
  Alps 214, Caucasus 86). Logs: `output/batch_v1_test.log`, `output/batch_v1_train.log`.
  Resume after any stop with the same command:
  `../../venv/Scripts/python.exe run_batch.py --run output/batch_v1 --split test --prune-cache`
  (then `--split train --limit 300`).
- Next: GLIMS validation summary; blind review of ~150 windows by 2 reviewers (Cohen's κ);
  optionally WGMS front variations as a 4th evidence family; then the frozen-embedding
  event probe (student vs raw pixels, random, Prithvi).

### 2026-12-30: labelling robustness fixes + the event probe built (not yet run)
- **Connection drops** were the only cause of failures: 218 failed glaciers, all `getaddrinfo
  failed` / `Max retries exceeded` (plus 1 server read error), in runs of 18–61 consecutive
  glaciers at 10 s each. `run_batch.py` now waits for `planetarycomputer.microsoft.com` to
  be reachable again (up to `--net-wait-hours 6`) and retries the glacier (`--net-retries 3`).
- **Silent partial downloads** (found while reading `acquire.py`): a scene that fails to
  download is recorded as `fetch_error` and the glacier goes on, so 9 "done" glaciers had been
  labelled from part of their imagery (up to 63 of ~65 scenes missing). Now a glacier with
  fetch errors raises `IncompleteDownload` (treated as a network error -> wait + retry); only
  the last retry accepts them, flagged `fetch_errors(n)` on every window.
  `--redo-incomplete` sends already-finished glaciers with fetch errors back for redo.
- **Low outline coverage** (window QC, decided before any probe result): 17 % of windows
  (392 of 2264 at the time) come from glaciers whose S2 ice mask sees < 20 % of the GLIMS
  outline (debris cover / ice already gone). Their labels are 42 % Stable and hold 30 of the
  110 Advance windows, i.e. mostly noise. The label export stores each window's median
  `outline_coverage`; the probe drops windows < 0.2 by default (`--min-coverage`).
- `pipelines/event_labeling/progress.py`: live progress display (read-only).
- **Event probe** `src/scripts/eval_events.py` (+ `notebooks/kaggle_eval_events.ipynb`,
  `tests/test_eval_events.py`):
  - `--stage labels` exports `src/artifacts/labels/events_v1.jsonl` (committed, so the Kaggle
    clone has it). `--stage extract` (GPU): each window [y0, y1] = the SSL timesteps of
    those years (usable only, as the training mask; T = 8..36, variable), frozen
    student / teacher / random / pretrained. `--stage probe` (CPU).
  - Views: `ts_diff` (annual-mean timestamp_out, last minus first usable year: the
    4-season annual mean cancels the seasonal cycle; **primary, fixed in advance**), `seq`,
    `ts_mean`, `vis_diff` (pre-TET, so `ts_diff − vis_diff` = what the TET adds). Controls:
    raw-pixel thumbnails (`pix_diff`, `pix_stats`) and metadata only (window length; + area,
    lat, lon), which catches "longer windows retreat more".
  - Tasks: 4-class event (Retreat / Stable / Advance / Fragmentation; Disappearance too rare),
    Retreat vs Stable AUROC, relative area-change regression. Train-split glaciers -> test-
    split glaciers; tiers A+B (C also reported); glacier-level bootstrap CIs, paired
    deltas vs the student primary; breakdowns by window length, zone, full/sub window.
  - Smoke-tested on CPU (step 1344, 6 glaciers, ~2 min per glacier per model on CPU) and on
    synthetic features; unit tests check it recovers a planted signal and not noise.
  - `--reviewed ground_truth_final.jsonl` also scores the fitted probes on reviewer-consensus
    labels. The review sample (`finalize`) is now drawn from QC-passing TEST windows only.

### 2026-12-31: event labels complete (`batch_v1`, 670 glaciers, 2680 windows)
- All 370 test + 300 train glaciers done, 0 failed. Overnight outages of > 6 h and ~3 h were
  ridden out by the wait-and-retry logic (one glacier exceeded the 6 h limit; retried after).
  16 windows (4 glaciers) carry `fetch_errors(n)` (1–3 scenes of ~65 unfetchable).
  Fixed: a glacier that succeeded on a retry kept its stale FAILED marker.
- Labels (all tiers): Stable 778, Retreat 688, Ambiguous 560 (21 %), Fragmentation 433,
  Advance 113, Insufficient 90, Disappearance 18. Tiers A 470, B 1338, C 782.
  Full-record (2016–2024) windows: Retreat 268, Fragmentation 149, Stable 137, Ambiguous 90.
- GLIMS outline validation: n = 465, median IoU 0.683.
- Probe input after coverage QC (2215 of 2680 windows) and tiers A+B:
  train (244 glaciers) Retreat 218, Stable 196, Fragmentation 195, Advance 34;
  test (324 glaciers) Stable 391, Retreat 268, Fragmentation 189, Advance 21, Disappearance 2
  (Disappearance not scored).
- Exported to `src/artifacts/labels/events_v1.jsonl` (committed). Review sheet:
  `pipelines/event_labeling/output/batch_v1/review_blind.html`, 150 test windows,
  label-stratified (~25 per class incl. Ambiguous / Insufficient).
- Next: Kaggle `notebooks/kaggle_eval_events.ipynb` on step 6720; blind review by 2 people,
  then `run_labeling.py --run output/batch_v1 --merge-reviews ...` and the probe with
  `--reviewed`.

---

## 4. Git history rewrite (2026-11-10)

All commits had their `Co-Authored-By: Claude` lines stripped (`git filter-branch
--msg-filter`) and were force-pushed. File contents are identical. Commit hashes changed
from `8adcb90` onward:

| Old | New | Commit |
|---|---|---|
| 69683cc | 8adcb90 | Raise lambda_distance to 20 |
| ce0b047 | fc540ba | Revert lambda_distance=20; collapse guard |
| 0d0ce6d | f8250d7 | DINO LR warmup + freeze_last_layer |
| 57e6ad3 | 4980c1e | Evaluation suite |
| a7bfa57 | 532d6ed | new run changes |
| 75e930f | 8a96631 | Architecture review |
| c651815 | a859f37 | Event-labelling pipeline + first eval results |

- A local branch, `backup-before-rewrite`, keeps the old history.
- Any Kaggle clone made before the rewrite needs a one-time
  `git fetch && git reset --hard origin/main`.
- Eval `run_manifest.json` files written before the rewrite record the old hashes.

---

## 5. Training and evaluation runs

**Training**

| Run | Config | Outcome |
|---|---|---|
| 1 | lambda_distance 20, lr 5e-4 | Collapsed at step ~875 (dino pinned at 9.0109, gnorm 0) |
| 2 | lambda_distance 0.5, lr 5e-4 | Collapsed at step ~1030 |
| 3 | + LR warmup + freeze_last_layer, lr 2e-4, max_length 8, batch 2, from-scratch ViT | Healthy, 6720 steps. Final per-step dino ~3.7, Head 2 train MAE flat at ~0.22 yr from step 3696 on, InfoNCE accuracy ~0.75 |
| 4 | Architecture-review config + Prithvi | Pending |

**Evaluation of Run 3** (all under `src/artifacts/eval/`)

| Run folder | Scope | Head 2 MAE | Median-gap guess | Metadata linear | Eff. rank (trained / random) |
|---|---|---|---|---|---|
| `output__step6720__20261109_103531__full` | 40 glaciers, local, 4/5 tests | 2.64 | 1.70 | 0.087 | 22.4 / 50.8 |
| `glacier-ssl-checkpoints-non-collapse-actual__step6720__20261110_163539__full36` | 370 glaciers, 36 timestamps | 2.609 | 1.688 | 0.085 | 24.2 / 58.9 |
| `glacier-ssl-checkpoints-non-collapse-actual__step6720__20261110_172719__window8` | 370 glaciers, first 8 timestamps (training length) | **0.368** | **0.366** | 0.095 | 15.5 / 48.5 |

Other results (full36 unless noted):
- **Identity retrieval P@1:** trained 0.39, random 0.14, raw pixels 0.95.
- **Same-season retrieval within a glacier:** trained 0.51, random 0.28, raw pixels 0.68.
- **Temporal structure (window8):** embedding distance doesn't grow with time (Spearman −0.08,
  random 0.18), and chronological order is no smoother than random order (path ratio 1.05).
- **Season dominates short windows:** seasonal-over-annual ratio 9.6, random 2.0.
- **Pixel change within 8-season windows doesn't grow with time** (−0.04; full36 0.33).
  There is almost no real change to learn inside a short window.
- **Sequence re-identification is at chance.** `sequence_out` isn't trained by any loss.
- **Robustness looks flat but can't be claimed.** A constant Head 2 is trivially robust.

---

## 6. Troubleshooting index

| Symptom | Cause | Fix |
|---|---|---|
| Kaggle upload: "forbidden character in name" | Apostrophes, accents or parentheses in region folders | `sanitize_for_kaggle.py --apply --manifest`; revert with `--revert` |
| Upload of 33 GB very slow | Home upload bandwidth | One zip; let it run, or regenerate the data in the cloud |
| CUDA OOM even at `max_length 4` | 7 backbone calls keep their activations until backward | `vit/tet.grad_checkpoint: true` (bit-exact) |
| `gnorm nan` on an occasional step | AMP overflow, which GradScaler skips | Normal if rare |
| `dino` pinned at 9.0109, gnorm 0.000, `COLLAPSE:` warning | Uniform-prototype fixed point | Stop. Retrain **from scratch** (resuming can't recover); warmup + freeze_last_layer are on by default |
| Big `lambda_distance` → collapse | Weights were reasoned from loss *size*; DINO near log(K) has small gradients | Don't set loss weights from loss values; compare gradient norms |
| `git pull`: "not a git repository" on Kaggle | Ran from `/kaggle/working` | `cd /kaggle/working/glacier && git pull` |
| `git pull` refuses after the rewrite | History rewritten (§4) | `git fetch && git reset --hard origin/main` |
| Eval on Windows: "DataLoader worker exited unexpectedly" | Spawn workers inherit the checkpoint | `--workers 0` (the default) |
| Eval can't find images locally | The checkpoint's config has the Kaggle `data_root` | `--data-root project` |
| Flood of sklearn `ConvergenceWarning` | Many-class probes hit lbfgs `max_iter 300` | Fixed in `e8e2db1`: `max_iter 2000`, and `unconverged_folds` is recorded |
| `kaggle datasets create`: "Path must be unique" | `--zip` writes `<run>.zip` next to `<run>/`, and `--dir-mode zip` zips the folder again | Upload from a clean `eval_upload/` holding only the zips and the index (README step 7) |
| `kaggle datasets status`/`version`: 403 | Dataset doesn't exist yet (Kaggle answers 403), or the API key is for another account | Create it first; check `kaggle config view`; set `KAGGLE_USERNAME`/`KAGGLE_KEY` from notebook Secrets |
| VSCode shows hundreds of pending files | Untracked caches | `.gitignore` (see README "What is and is not in git") |
| A SWIR brightness step in 2022 | S2 baseline ≥04.00 offset of +1000 DN | `data.harmonize_baseline: true` + harmonised norm stats |
| Prithvi weights not loading | Missing file or wrong path | Training raises an error; check `Pretrained ViT from …: N/N tensors loaded` in the log |

---

## 7. Open issues and next steps (as of 2026-11-10)

1. **Head 2 gradient starvation. FIXED 2026-12-06 (`loss.balance: grad_norm`, §3).** Was: Head 2's weighted loss is about
   0.5 × 0.016 against DINO's 1.0 × 3.7, and in Run 3 it never moved off a constant guess.
   The firewall makes its task harder, not easier.
   - Options: a moderate `lambda_distance`, loss scaled by the target spread, or automatic
     loss balancing based on **gradient norms**. Run 1 shows that a large fixed weight can
     collapse training.
   - Also log the error of a "constant guess" next to Head 2's error during training, so a
     dead Head 2 is visible within the first epoch.
2. **Update the `architecture_review.md` §3A wording for Head 2** to match §8 below.
3. **Run 4:** retrain from scratch with the review config and Prithvi, then evaluate with
   the `random` and `pretrained` baselines.
4. **Sequence-level readout.** Event classification is a sequence task, but `sequence_out`
   is untrained. Use pooled `timestamp_out` or add a trained readout.
5. **`DOCS/head2_archi.md` and `head3_archi.md`** don't mention the firewall. Outside
   readers (like the novelty report) flag the shortcut because of it.
6. **Paper package:**
   - ablation grid (`architecture_review.md` §7)
   - external baselines (AlphaEarth, TESSERA, Prithvi-EO-2.0, U-Net from scratch)
   - 3 seeds
   - event labels, validated
   - see `research/evaluation_plan/README.md`

---

## 8. Corrections: beliefs that later changed

| Date | Earlier belief | Revised by | Now |
|---|---|---|---|
| 2026-10-13 | Slow upload is due to file count | User had already uploaded one big zip | Bandwidth-bound |
| 2026-11-04 | Head 2 needs `lambda_distance 20`, reasoning from loss size | Run 1 collapsed | Loss size ≠ gradient size; DINO near log(K) has small gradients |
| 2026-11-04 | The lambda override caused the collapse | Run 2 collapsed at 0.5 too | Root cause was the uniform-prototype fixed point; fixed with warmup + freeze_last_layer |
| 2026-11-09 | Head 2 exploited the date-encoding shortcut, and its ~0.015 loss was the shortcut at work | window8 eval, 2026-11-10: Head 2 MAE 0.368 = median guess 0.366; training *removed* the date signal from `timestamp_out` (probe 0.357 vs 0.061 on random weights) | Head 2 was **gradient-starved** and learned a constant; 0.015 is the constant-guess level. The firewall is still right (the leak is real), but it isn't what failed in Run 3. Head 3 (InfoNCE acc 0.75 vs ~0.14 chance) did learn; whether from change or from the date encodings is untested |
