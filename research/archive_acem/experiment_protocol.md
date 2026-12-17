# Stage 2 — Experiment Protocol (pre-registered)

**Rule:** this protocol is fixed **before** any ACEM result is seen. If it changes later, the change is logged in §10 with the date and the reason. Any analysis not listed here is reported as *exploratory*.

---

## 0. Gates and decision rules

Stage 3 starts only after both gates are resolved.

### G1. Dataset audit (`01_dataset_audit.ipynb` → `dataset_audit.json`)

| Audit result | Decision |
|---|---|
| Files, schema and cluster IDs as expected | Proceed |
| Entity overlap between 100%-unseen test and training > 0 | Stop. Report it as a dataset issue and contact the maintainers. H3 uses only splits that are verified clean |
| **Share of training negatives with title similarity > 0.5 that show ≥ 1 attribute conflict** (the `any_conflict_frac_of_hard_neg` field) **≥ 15%** | Proceed with arm A as designed |
| Same share **5–15%** | Proceed. Widen $K$ with *generation/version* tokens and *pack quantity*. Report arm A as limited in power |
| Same share **< 5%** | H2b and H5 become the **main** test only on the variant-swap set (§6). The WDC result for arm A is reported as underpowered. The paper's focus moves to the guard (C3) and the variant-swap evaluation (C4) |
| Conflicts in *positive* pairs (`any_conflict_frac_of_pos`) **> 10%** | The extractor is too noisy. Fix the rules and re-audit before Stage 4 |
| No source or URL column | Drop "unseen sources" from Exp. 6, and say so in the paper |
| License text forbids derivatives | Release only the generation scripts for the variant-swap set, never the data |

### G2. Novelty search for 2023–2026 (Google Scholar or Semantic Scholar; check "Cited by" for WDC Products and R-SupCon)

| Finding | Decision |
|---|---|
| Nothing on attribute-based negatives for EM | The novelty statement stands |
| A paper selects negatives by attribute disagreement, but does **not** compare it against similarity-matched negatives or on unseen entities | Cite it. C1 is reframed as the first *controlled* comparison. C2–C4 stand |
| A paper already compares attribute-based with similarity-based negatives on unseen entities | Fallback: the contribution becomes C3 + C4, and C1–C2 are run as a replication |

## 1. Data configuration

| Role | WDC Products split |
|---|---|
| Training (contrastive pool, pair head, cross-encoders) | 80% corner cases, **medium**, train |
| Model selection (threshold, $\lambda$, early stopping, choosing between head and cosine) | 80% corner cases, medium, **valid** |
| Final test | 80% corner cases, test at **0% / 50% / 100% unseen** |
| Secondary, only if Tier 3 compute is left (§9) | development size large; 50% corner-case tests (comparable with the published "25% drop" [V]) |

- **Clusters.** Cluster IDs come directly from the WDC Products files; no correspondence graph is built.
- **Deviation from R-SupCon, which pretrains on train + valid [V].** All our contrastive models pretrain on **train only**, so that validation stays clean for model selection. This applies to our R-SupCon reimplementation as well.
- **Test data is never used** for mining, tuning, extractor rules or lexicons. The brand lexicon and the attribute vocabulary for variant swaps come from training offers.

## 2. Models

### Baselines

| ID | Model | Notes |
|---|---|---|
| B1 | Word (Co-)Occurrence + LinearSVM | as in WDC Products [V]; grid search over C |
| B2 | TF-IDF features + Logistic Regression | features: word and character TF-IDF cosine, Jaccard on tokens, length difference |
| B3 | TF-IDF character cosine + tuned threshold | unsupervised lexical baseline |
| B4 | SBERT zero-shot (`all-mpnet-base-v2`) cosine + tuned threshold | "semantic similarity" baseline for H4 |
| B5 | RoBERTa-base cross-encoder | the serialization of §2 in the methodology |
| B6 | Ditto, official code | if it does not run on Colab within 2 working days, replace it with "Ditto-style" (B5 + span typing + TF-IDF summarization), **named as such** |
| B7 | R-SupCon reimplementation | semantic-only representation, random in-batch negatives, frozen encoder + head on (u, v, \|u−v\|, u∗v), batch per methodology §6.4 |

### Main factorial design (Exp. 2 and 3)

There are 2 representations × 3 mining arms:

| | R | S | A |
|---|---|---|---|
| **semantic-only** | M-sem-R | M-sem-S | M-sem-A |
| **gated fusion** | M-fus-R | M-fus-S | M-fus-A |

The guard $G$ is on for every cell. $\mathcal{L}_{\text{att}}$ is off ($\lambda = 0$) in the factorial design, so the cells isolate representation and mining.

**ACEM-full** = M-fus-A + $\mathcal{L}_{\text{att}}$ (with $\lambda$ chosen on validation) + head with $\rho$, if validation prefers the head.

### Ablations, each with exactly one change from ACEM-full

1. without $\mathcal{L}_{\text{att}}$;
2. without guard $G$;
3. without $\rho$ in the head;
4. arm A replaced by R;
5. arm A replaced by S;
6. gated fusion replaced by concatenation;
7. without attribute view (semantic-only);
8. B7 + $\rho$ in the head (credits gains to the head features vs the representation).

"Remove semantic encoder improvements" (from the brief) means swapping `roberta-base` for zero-shot SBERT embeddings + head. That run is Tier 3.

## 3. Hyperparameters

Each neural model gets at most **4 configurations** tried on validation, so tuning effort is equal across models.

| | Contrastive models (M-*, B7, ACEM) | Cross-encoders (B5, B6) |
|---|---|---|
| Encoder | roberta-base | roberta-base |
| Max length | 128 (semantic), 48 (attribute) | 256 for the pair |
| Optimizer | AdamW, learning rate {5e-5 [V], 3e-5}, warmup 0.05, linear decay [V] | AdamW, learning rate {3e-5, 5e-5}, warmup 0.1 |
| Batch | effective 510 with GradCache (fallback 192), same for all | 32 |
| τ | 0.07 [V] | – |
| Epochs | up to 100, evaluated every 5 epochs on validation F1 with the cosine threshold, patience 4 evaluations | up to 15, patience 3 |
| Head | learning rate 1e-3, batch 64 [V], up to 50 epochs, patience 10 [V] | – |
| λ / m / K / guard threshold | {0, 0.1, 0.5} / 0.5 / 50 / 0.9 | – |
| Precision | fp16 mixed | fp16 mixed |

**Seeds:** 13, 42 and 2026 for every neural model. Two more seeds are added for B7, M-fus-S, M-fus-A and ACEM-full if compute allows.

## 4. Metrics

All metrics are computed for the class *match*, at the threshold chosen on validation. The threshold is never re-tuned on test.

- **Precision, Recall, F1**; **FPR** = FP / (FP + TN); **FNR** = FN / (FN + TP).
- **ROC-AUC** and **PR-AUC**, from scores (independent of the threshold).
- **Recall@K** (K ∈ {1, 5, 10}), for bi-encoders and lexical scorers. Every test offer that has at least one match in the test set queries all other test offers; a hit is a same-cluster offer within the top K. Test cluster IDs are used only for scoring.
- **Primary measure for H3:** precision and FPR on 100% unseen, and the gap Δ = metric(0% unseen) − metric(100% unseen).
- **Efficiency**, all on the same Colab GPU type, which is recorded:
  - wall-clock training time;
  - inference latency per pair (batch 1 and batch 64, median of 5 runs after warm-up);
  - offers encoded per second;
  - number of parameters;
  - peak GPU memory (`torch.cuda.max_memory_allocated`).

## 5. Statistics

- **Reporting:** mean ± standard deviation over seeds for every metric.
- **Comparisons:** a **paired bootstrap** over test pairs with 10,000 resamples. In each resample, compute the metric for every seed of both models, average over seeds, and take the difference. The two-sided p-value is the share of resamples on the other side of zero, doubled. A 95% CI comes from the percentiles.
- **H3 (an interaction):** the difference of gaps, (seen − unseen)\_A − (seen − unseen)\_S, with the 0% and 100% test sets resampled independently.
- **Multiple comparisons:** Holm–Bonferroni within each family:
  - {H2a, H2b} on FPR;
  - {H1} × 3 arms;
  - {H3: A vs S, A vs R, A vs B7};
  - {H4: ACEM vs B3, B4}.
- **Significance:** α = 0.05. "Not significant" is reported as such, never as "comparable".

## 6. Experiment 7: robustness and variant swaps (evaluation only)

Built from **test** offers only, with a fixed seed. Released as a script, not as data (licensing, §0).

**Variant-swap set (H5).** Take test offers with an extractable model, capacity, color or size value. Create a copy in which **exactly one** value is replaced by another value of the same attribute, drawn from the training vocabulary of that attribute (e.g., 256GB → 512GB). Pair the copy with the original as a NON-MATCH.

- **Validity check:** 100 generated pairs are labeled by hand. The share of copies that still read as the same product (e.g. the swapped value was an accessory spec) is reported.
- **Variant sensitivity** = the share of swap pairs predicted NON-MATCH.

**Perturbations that keep identity.** These are applied to test positives, which stay MATCH:

- unit formatting ("256GB" ↔ "256 GB");
- casing;
- token reordering in the title;
- brand removed;
- description removed;
- character noise (1–2 typos per title, never inside an attribute value).

**Metric:** the drop in recall and in F1 relative to the clean test set.

**Missing attributes.** The test is scored again with the attribute view forced to `none`. This shows how much ACEM relies on attributes, and whether it degrades gracefully to semantic-only behaviour.

## 7. Error analysis

On the 100%-unseen test set, sample 100 errors from ACEM-full and 100 from B7, stratified by FP and FN. Label them with these categories:

- (a) attribute conflict missed by the model;
- (b) extractor error (missed or wrong value);
- (c) a real conflict that does not change identity (e.g., regional colour name);
- (d) a different product line with no extractable attribute;
- (e) accessory or bundle vs main product;
- (f) likely wrong gold label;
- (g) other.

Two passes are made, a week apart, and agreement with oneself is reported. Error examples go in `results/error_analysis/`.

## 8. Logging and reproducibility

- **Configuration:** one YAML file per run (model, arm, seed, hyperparameters, git commit), saved with its outputs.
- **Results:** `results/metrics/runs.jsonl`, one line per run per test set, with every metric and the efficiency figures.
- **Predictions:** test scores saved for each run, so the bootstrap can be redone without retraining.
- **Checkpoints:** saved to Google Drive. Only the best validation checkpoint is kept per run.
- **Determinism:** `torch.manual_seed`, `numpy`, `random`, `cudnn.deterministic = True` where feasible. Known nondeterminism (e.g. atomic adds) is documented.
- **Mining log:** per epoch, the A-arm fallback rate, the number of negatives removed by the guard, the conflict share in arm S, and the similarity histograms of arms S and A.

## 9. Compute budget and priorities

The estimate is about 45 training runs. Order:

| Tier | Runs | Purpose |
|---|---|---|
| **1 (must)** | B1–B4; B5, B7 × 3 seeds; M-fus-S, M-fus-A × 3 seeds | H2b, H3, H4, and the published sanity check |
| **2 (should)** | the rest of the factorial (4 cells × 3 seeds); ACEM-full; ablations 1–3 and 8 | H1, H2a, components |
| **3 (if time)** | B6 (Ditto); ablations 6 and 7; the large development set; 50% corner-case tests; extra seeds | completeness |

**Sanity gate before Tier 2.** On the 100%-unseen test, B7 should reproduce R-SupCon's collapse on unseen products in direction and rough size (published at medium, 80% corner cases: 79.99 seen, 53.10 unseen F1 [V]), and B5 should land near RoBERTa (72.18 / 70.13 [V]). If B7 shows **no** collapse, diagnose the cause before running anything else. The main hypotheses depend on this.

## 10. Change log

| Date | Change | Reason |
|---|---|---|
| 2026-12-16 | Protocol created | – |
| 2026-12-16 | **Extractor v2** (before any model was trained): model codes are taken from the title only; a brand or model value that appears anywhere in the other offer's title counts as agreement; company suffixes are stripped from brands | Gate G1 run 1: 26.6% of training *positives* showed a conflict (rule: > 10% → fix). Mostly model (18.7%) and brand (7.8%) |
| 2026-12-16 | Facts from the audit: pair files contain an `is_hard_negative` column; the site also offers `wdcproducts_corpus_with_url.json.gz` (about 5.1 GB) | `is_hard_negative` lets us report results on the benchmark's own corner cases. The URL corpus *might* allow an unseen-source analysis (Exp. 6) by joining on offer id. That is Tier 3 only, because of its size |
