# Experiment Protocol (pre-registered)

This protocol is fixed before any Ditto or extension model is trained. Changes go into the log in §9, with the date and the reason. Analyses not listed here are reported as *exploratory*.

## 0. Prerequisites (gates)

| Gate | Condition | Status |
|---|---|---|
| G1-data | Files, splits and leakage are as expected; the 100%-unseen test set has no product overlap with training | **Passed** (`dataset_audit.json`, `preprocessing_summary.json`, 2026-12-16) |
| G1-extractor | Share of training *matches* with ≥ 1 attribute conflict ≤ 10% | **Failed with v1 (26.6%)**. Extractor v2 written; re-run notebook 02. *Needed only for Exp. 4–5* |
| G2-ditto-config | How WDC Products ran Ditto is verified, or assumptions are recorded | **Passed** (round 4): RoBERTa-base, delete-operator augmentation, batch 64, learning rate 5e-5 with warmup, 50 epochs, best validation F1, mean of 3 runs. Assumptions A1–A8 in `methodology.md` A.7 |

## 1. Data

| Role | WDC Products file (80% corner cases) |
|---|---|
| Train | `wdcproducts80cc20rnd000un_train_medium` (6,000 pairs; 1,500 matches) |
| Validation (model selection, threshold) | `wdcproducts80cc20rnd000un_valid_medium` (3,500 pairs; 500 matches) |
| Test (final evaluation only) | `..._gs` at 0%, 50% and 100% unseen (4,500 pairs each; 500 matches) |
| Tier 2–3 | the small and large development sets (published Ditto targets exist for both, §2) |

Test data is never used for training, threshold tuning, model selection, extractor rules or lexicons.

## 2. Experiments

### Exp. 1 — Baselines (notebook 03; running)

B1 Word-Cooc + LinearSVM · B2 TF-IDF features + LR · B3 character TF-IDF cosine · B4 SBERT zero-shot cosine.

### Exp. 2 — Reproduction (main experiment; notebook 04)

| Run | Model | Published F1 [V] (seen / 50% / 100%), 80% corner cases |
|---|---|---|
| **R-Ditto-M** | Ditto, configured as WDC Products ran it, medium | **74.07 / 72.78 / 69.49** |
| R-RoBERTa-M | plain RoBERTa-base cross-encoder, medium | 72.18 / 72.05 / 70.13 |
| R-Ditto-S (Tier 2) | Ditto, small | 58.33 / 58.97 / 57.16 |
| R-Ditto-L (Tier 3) | Ditto, large | 79.46 / 68.81 / 67.94 |
| R-Ditto-orig (optional) | Ditto on Abt-Buy, as in the original paper | **89.33** (Ditto full, mean of 5 runs, Ditto Table 5) [V] |

**Faithfulness rule (fixed in advance).** For each test set, the result is **reproduced** if our 3-seed mean F1 is within **±3.0 F1 points** of the published value, **or** the published value lies inside our 95% bootstrap CI (seed-averaged). Otherwise it is **not reproduced**, and the report gives the most likely causes:
- configuration differences (G2);
- library versions;
- a smaller batch size;
- random variance.

The **ordering** claims of Table 3 are checked separately:
- Ditto drops little from seen to unseen;
- at medium, Ditto ≥ RoBERTa on seen.

### Exp. 3 — Component analysis (medium, 3 seeds)

WDC Products ran Ditto with **augmentation only**: no DK, no summarization [V]. The analysis follows that configuration.

1. **A-noDA:** Ditto without augmentation, still 50 epochs and best-validation selection. This isolates MixDA. The comparison with R-RoBERTa-M separates augmentation from early stopping.
2. **A-title-only:** the title as the only serialized attribute. This tests assumption A2: how much the result depends on which attributes are serialized.
3. **Ditto's own DK** is not part of the reproduced configuration. Its role is covered by the extension comparison (X-span vs X-col, Exp. 4).

### Exp. 4 — Extension: attribute-aware domain knowledge (medium, 3 seeds; requires G1-extractor)

| Run | Description |
|---|---|
| X-col | R-Ditto-M + AttrDK-col (main) |
| X-col-none | the AttrDK-col format with every value set to `none` (control for length and format) |
| X-span | R-Ditto-M with Ditto's DK replaced by AttrDK-span |
| X-hint (Tier 3) | R-Ditto-M + AttrDK-hint |

### Exp. 5 — Robustness and variant sensitivity (evaluation only)

- Variant-swap set and identity-preserving perturbations (`methodology.md` C.1).
- Models: B4, R-RoBERTa-M, R-Ditto-M, X-col.

### Exp. 6 — Error analysis

- Sample 100 errors on the 100%-unseen test set for each of R-Ditto-M and X-col (50 false positives, 50 false negatives).
- Label each error:
  - (a) missed attribute conflict;
  - (b) extractor error;
  - (c) a conflict that does not change identity;
  - (d) a different product line with no extractable attribute;
  - (e) accessory or bundle;
  - (f) likely wrong gold label;
  - (g) other.
- Also report F1 on the benchmark's own corner cases, using the `is_hard_negative` column.

## 3. Hypothesis tests

| Hypothesis | Comparison | Metric | Test |
|---|---|---|---|
| R1 | R-Ditto-M vs published | F1 on each test set | faithfulness rule (§2) |
| H2 | R-Ditto-M vs A-noDA (effect of MixDA); R-Ditto-M vs A-title-only | F1 and precision; 100%-unseen and corner cases | paired bootstrap |
| H3 | gap (seen − unseen): R-Ditto-M vs published R-SupCon gap and vs R-RoBERTa-M | ΔF1 | gaps compared descriptively against published numbers; bootstrap CI on our gaps |
| H4 | X-col vs R-Ditto-M; X-col vs X-col-none | F1, **precision**, FPR on 0% and 100% unseen | paired bootstrap, Holm within the family |
| H5 | X-col vs R-Ditto-M on the variant-swap set | variant sensitivity | paired bootstrap |

**Bootstrap procedure:** 10,000 resamples of the test pairs. In each resample, average the metric over seeds for each model, then take the difference. α = 0.05. "Not significant" is reported as such.

## 4. Metrics

All metrics are for the class MATCH, at the threshold tuned on validation (never tuned on test):

- precision, recall, F1;
- FPR and FNR;
- ROC-AUC and PR-AUC.

**Efficiency**, measured on a T4 and recorded:
- training time;
- inference latency per pair (batch 1 and batch 64);
- number of parameters;
- peak GPU memory.

**Demo pipeline:** Recall@K of the blocking step, and end-to-end F1 on test catalogs.

## 5. Seeds and tuning budget

- **Seeds:** 13, 42 and 2026 for every neural run.
- **Reproduction runs use no tuning:** they take the configuration verified in G2, otherwise the Ditto defaults.
- **Extension runs** use the same configuration as R-Ditto-M. Only the input changes.

## 6. Reproducibility and logging

- One YAML/JSON config per run, saved with its outputs.
- `results/metrics/runs.jsonl`: one line per run per test set.
- `results/predictions/*.npz`: the test scores.
- Checkpoints on Drive; only the best validation checkpoint is kept.
- Every patch to the Ditto code is listed in `results/metrics/ditto_patches.md`.

## 7. Compute plan (T4)

| Tier | Runs | Purpose |
|---|---|---|
| 1 (must) | Exp. 1; R-Ditto-M × 3; R-RoBERTa-M × 3; X-col × 3 | reproduction + main extension |
| 2 (should) | A-noDA × 3; A-title-only × 3; X-col-none × 3; X-span × 3; R-Ditto-S × 3; Exp. 5–6 | analysis |
| 3 (if time) | R-Ditto-L; X-hint; R-Ditto-orig; R-SupCon (official code) | completeness |

## 8. Deliverables mapped to the report

- **Chapter 5.2:** reproduction table (ours vs published, with Δ and the verdict per test set).
- **5.3:** ablation table.
- **5.4:** extension table, with significance results.
- **5.5:** robustness figure, variant sensitivity and an error taxonomy table.
- **5.6:** demo screenshots, plus blocking Recall@K.

## 9. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-16 | Topic changed from ACEM (contrastive) to a Ditto reproduction with an AttrDK extension. The ACEM documents are archived in `archive_acem/` | Course requirement: reproduce and check the faithfulness of a published paper. Ditto can be reproduced on a T4 without changing the method; R-SupCon needs batch 1024 |
| 2026-12-16 | Extractor v2 (model codes from the title only; agreement if a value appears in the other title; company suffixes stripped from brands) | G1-extractor failed with v1 (26.6% of matches showed a conflict) |
| 2026-12-16 | G2 resolved (round 4). Exp. 3 changed: ablations follow the WDC configuration (augmentation only), so A-noDA and A-title-only replace the DK/summarization ablations. The Abt-Buy target (89.33) is added | Verified Ditto settings in WDC Products §5.1 |
| 2026-12-16 | Baselines (Exp. 1) completed: B1–B4 on 80% corner cases, medium | notebook 03 |
