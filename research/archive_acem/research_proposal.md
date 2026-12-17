# Stage 1 — Research Proposal: Gap, Novelty, Questions, Hypotheses, Dataset Feasibility

**Status:** Draft at the end of Stage 1. It depends on the checks in `literature_review.md` §6 and on running `notebooks/01_dataset_audit.ipynb`. Nothing here is an experimental result.

---

## 1. Revised framing

The original idea is "attribute-aware representation + contrastive learning + hard negative mining for product matching". That combination is **not novel by itself**:

- supervised contrastive learning for product matching is published (R-SupCon, Peeters & Bizer 2022);
- contrastive EM with harder negatives is published (Sudowoodo, Wang et al. 2023);
- attribute-aware EM is published (DeepMatcher, Ditto's span typing, HierGAT).

The project therefore moves from *"a new architecture"* to **a controlled study of which kind of negative teaches a product matcher to respect critical attributes, and whether that carries over to unseen products**. ACEM is kept as the name of the system used for the study. It is not presented as a new architecture.

**Anchor finding (verified, WDC Products Table 3, 80% corner cases):**

- Supervised contrastive matching (R-SupCon) is the **best** matcher on seen products: 82.15 F1 with the large development set.
- It is the **worst** on unseen products: 53.31 F1, against roughly 68–70 for the cross-encoders.
- The authors put this down to clusters in the embedding space that "are not useful for correctly disambiguating unseen products".

Our working explanation is that training with cluster IDs and in-batch negatives teaches the encoder **which entity** an offer belongs to, not **which differences change identity**. Negatives that conflict on an attribute supply exactly that second signal. So the central question becomes concrete:

> **Can attribute-conflict hard negatives keep the seen-entity strength of contrastive matching while closing its unseen-entity collapse?**

**Verified failure mode (WDC Products Table 4):** for R-SupCon on unseen products, **precision drops from 76.18 to 41.73** at 80% corner cases with the medium development set, while recall only drops from 84.20 to 73.00. The collapse is a **false-positive** problem: similar but distinct products are matched. So the main measure for H3 is **precision and false-positive rate on unseen products**, with F1 reported alongside.

An important detail: WDC Products picks its hard test negatives by **title similarity**, not by attribute differences. A similarity-based mining arm therefore copies how the test set was built, and the attribute-conflict arm has to beat it on that ground.

## 2. Defensible novelty statement (provisional)

> We study **attribute-conflict hard negative mining** for supervised contrastive product matching: negatives that are lexically or semantically close to the anchor but contradict it on at least one extracted critical attribute (e.g., storage capacity, model number, colour). We compare these negatives against random and against *similarity-matched* hard negatives, so that the effect of attribute targeting is separated from the effect of hardness. We evaluate on WDC Products at controlled corner-case and unseen-entity levels. We also (i) use attribute agreement as a cheap false-negative guard during mining, and (ii) introduce a counterfactual **variant-swap test set** that measures whether a matcher changes its decision when only one critical attribute changes.

Claimed contributions, all empirical or methodological:

1. **C1:** A controlled three-way comparison of negative-mining strategies: random, similarity-hard, and attribute-conflict-hard, with matched similarity distributions.
2. **C2:** Evidence on whether attribute-conflict negatives reduce the **seen-to-unseen generalization gap**, using the WDC Products 0/50/100% unseen test sets.
3. **C3:** An attribute-agreement false-negative guard, with an audit of how often it fires and a manual check of a sample.
4. **C4:** A variant-swap test set and a variant-sensitivity metric, released with the code.

What is **not** claimed: a new encoder, a new loss family, or state-of-the-art F1 over cross-encoders.

**Fallback if the novelty search finds C1 or C2 already published:** keep C3 and C4 as the main contributions, and run C1 and C2 as a replication.

## 3. Final research questions

- **RQ1:** Does adding an explicit attribute representation to a contrastively trained bi-encoder improve product matching over a semantic-only bi-encoder?
- **RQ2:** Do attribute-conflict hard negatives reduce false positives on similar-but-distinct products more than (a) random negatives and (b) similarity-hard negatives of comparable similarity?
- **RQ3:** Does the type of negative change how well the model generalizes to unseen product entities?
- **RQ4:** How does the resulting model compare with lexical, SBERT-cosine and cross-encoder (incl. Ditto) baselines, both on precision-recall trade-off and on efficiency (retrieval Recall@K, latency)?
- **RQ5:** How sensitive are the models to single-attribute changes (variant swaps), and how robust are they to missing or noisy attributes?

## 4. Hypotheses (made testable)

All of these are tested on WDC Products. Each uses the mean over ≥3 seeds and a paired bootstrap (10k resamples) on the shared test pairs. Significance level α = 0.05, with Holm correction within each experiment family.

| ID | Hypothesis | Operationalization | Would be rejected if |
|---|---|---|---|
| H1 | Attribute-aware representation beats semantic-only | F1 and PR-AUC of fused model vs semantic-only model, same mining and same loss | No significant difference, or worse |
| H2a | Hard negatives beat random negatives | FPR at the validation-tuned threshold, on corner-case negatives | No significant FPR reduction |
| **H2b** | **Attribute-conflict negatives beat similarity-hard negatives** (main hypothesis) | Same as H2a, with similarity-matched negative pools | No significant difference; then hardness alone explains H2a |
| H3 | Attribute-conflict negatives shrink the seen-to-unseen gap | Interaction: ΔF1(0% unseen − 100% unseen) is smaller for arm A than for arms S and R, and smaller than for our R-SupCon reimplementation (published gap: about 27–29 F1 points at 80% corner cases) | The gap is the same across arms |
| H4 | Better precision-recall trade-off than conventional semantic similarity | PR-AUC vs TF-IDF and SBERT-cosine. Compared with Ditto as well, **without assuming a win** | PR-AUC is not higher than SBERT-cosine |
| H5 (new) | Attribute-conflict training raises variant sensitivity | Share of variant-swap pairs predicted NON-MATCH | No difference from arm S |

**Published reference points** (Peeters et al., EDBT 2024, Table 3, 80% corner cases, medium development set, F1, seen / 50% / 100% unseen):

- R-SupCon: 79.99 / 67.21 / 53.10
- Ditto: 74.07 / 72.78 / 69.49
- RoBERTa: 72.18 / 72.05 / 70.13

Our reimplementations of R-SupCon and RoBERTa must come out **near these numbers**. That serves as a sanity check: a large gap would point to a bug or a protocol difference, and either must be explained.

**Success criteria for ACEM (pre-registered):**

1. Unseen F1 is significantly higher than our R-SupCon reimplementation.
2. The seen-to-unseen gap is significantly smaller.
3. Seen F1 is not significantly lower than R-SupCon.

Matching the cross-encoders on unseen products is an aim, not a criterion.

**Expected risk, stated in advance:** a cross-encoder (Ditto or a RoBERTa pair classifier) may beat ACEM on pair F1. H4 is deliberately framed against similarity-based methods. The comparison with Ditto is reported honestly on F1, on Recall@K for retrieval, and on latency.

## 5. Dataset feasibility assessment

### 5.1 Primary: WDC Products

[V] marks facts checked against the paper text. Everything else is confirmed by the audit notebook.

| Item | Status | How the audit checks it |
|---|---|---|
| Size | **[V]** 11,715 offers, 2,162 products. Each test split has 4,500 pairs. Pair-wise training sets are about 5,000 / 8,500 / 25,000 pairs (small / medium / large, as reported) | Row counts per file |
| Attributes | **[V]** title, description, price, priceCurrency, brand, plus IDs in the files. **No capacity, colour or model fields** | Data dictionary with how often each attribute is missing or empty |
| Splits | **[V]** Corner cases 20/50/80%; unseen 0/50/100% (test only); development sets small/medium/large | Detects the split and configuration from file names. Checks entity overlap |
| Hard negatives | **[V]** Chosen by title similarity (Cosine, Dice, Generalized Jaccard, fastText) after DBSCAN pre-clustering. No attribute comparison | Distribution of title similarity per label. Share of negatives with an attribute conflict |
| Cross-source | Offers come from many websites, but **no per-offer source field is stated** | Looks for URL or host columns. If there are none, Exp. 6 is limited to unseen *entities* and "unseen sources" is dropped and reported as infeasible |
| Download links / format | Unverified | Collects every data link from the page, gets file sizes, detects the format |
| License | **Not in the paper.** Unknown | The notebook prints license- or terms-related text from the website. Record it manually. If it is a no-derivatives license (as one unverified summary claimed), derived test sets cannot be redistributed: ship generation scripts only |

**Planned configuration** (to confirm after the audit):

- **Train/valid:** the 80% corner-case configuration, *medium* development size first, then *large* if Colab time allows.
- **Test:** the 80% corner-case gold standard at **0%, 50% and 100% unseen**, used only for final evaluation.

### 5.2 Leakage controls (hard rules)

1. Hard negatives are mined **only from training offers**. The mining index never contains validation or test offers.
2. The threshold, hyperparameters and early stopping use the **validation set only**.
3. Positive groups for SupCon come from **training cluster IDs only**. Groups are never built by transitive closure over test pairs.
4. The audit checks entity and offer overlap between train and test for each unseen level. Overlap is *expected* at 0% unseen and should be *absent* at 100% unseen. Any other pattern is reported as a dataset issue.
5. The variant-swap test set is built from **test-set offers only** and used only for evaluation, never for training or tuning.

### 5.3 Attribute availability and extraction

No structured critical attributes are expected, so Stage 3 will build a **rule- and lexicon-based extractor**:

- brand from the `brand` field, falling back to a lexicon built from training brands;
- capacity and memory: number + unit (GB/TB/MB, with RAM vs storage worked out from context words);
- model or part number: tokens that mix letters and digits, with a stop-list (e.g. "5g", "4k");
- screen or physical size: number + unit;
- colour: a closed lexicon with synonyms (grey/gray, black/schwarz, etc.).

The audit notebook already measures **how often each attribute is present** and **what share of negative pairs show an attribute conflict**. That share decides feasibility: if very few negatives differ on an extractable attribute, H2b and H3 have little to work with, and the project must say so.

**Extraction quality** is measured on two sets, and reported as a limitation, never assumed:

- **In-domain:** about 150 WDC Products **training** offers, labeled by hand for brand, capacity, model, colour and size.
- **Out-of-domain:** the gold annotations of WDC-PAVE (Brinkmann et al., 2024) for the attributes we share (Capacity, Color, Brand, Part Number, Generation), mainly from its Computers & Accessories offers. WDC-PAVE is built from the broader WDC corpus, not from WDC Products, so it measures how well the extractor transfers. LLMs are not used for extraction.

### 5.4 Secondary and fallback data

- **WDC LSPM v2** (computers, cameras, watches, shoes): only if WDC Products cannot be used. It has no controlled unseen-entity split, so H3 would need a custom split that keeps entities disjoint.
- **Abt-Buy, Amazon-Google, Walmart-Amazon** (the DeepMatcher benchmarks, also distributed in the Ditto repository): for comparison with published numbers only. They are two-source and structured. A random pair-level split is not entity-disjoint, so they are not used for H3.

## 6. Preliminary method sketch (finalized in Stage 2)

- **Encoder:** a pretrained bi-encoder (candidates: `roberta-base`, `sentence-transformers/all-mpnet-base-v2`, `all-MiniLM-L6-v2` for speed). It is fine-tuned, not trained from scratch.
- **Attribute view:** the extracted attributes are serialized (`[BRAND] samsung [CAP] 256 gb [MODEL] s24 ultra …`) and encoded by the shared encoder. Missing attributes get explicit `[NONE]` markers.
- **Fusion:** gated fusion `z = norm(g ⊙ h_sem + (1 − g) ⊙ W a)`, with `g = σ(W_g [h_sem; a])`, as the main candidate. Concatenation + projection is an ablation.
- **Objective:** SupCon over cluster IDs, temperature τ. Each anchor gets one mined negative appended to the batch (SimCSE/DPR style). An optional attribute-conflict margin term is the "attribute-aware loss" ablation.
- **Mining arms:**
  - **R:** random offers from a different cluster.
  - **S:** top-K by similarity: TF-IDF or BM25 at first, then the model's own embeddings refreshed each epoch. This arm stands for **existing practice**: Sudowoodo's TF-IDF k-means within-cluster negatives [V], DPR's BM25 negatives, and the title-similarity selection behind WDC Products' corner cases [V].
  - **A:** from the same top-K pool, keep only candidates with ≥1 critical-attribute conflict, and prefer the same brand. **S and A are matched on their similarity distribution**, so that only attribute targeting differs.
- **False-negative guard:** drop mined candidates whose extracted attributes all agree and whose similarity is above τ_fn. Log how often this happens and inspect a sample by hand.
- **Decision:** a light head on `[u, v, |u−v|, u⊙v, attribute-agreement features]` versus plain cosine + threshold. The choice is made on validation.

## 7. Experiment-to-hypothesis map

| Exp. | Content | Tests |
|---|---|---|
| 1 | Word (Co-)Occurrence + LinearSVM (the WDC Products baseline [V]), TF-IDF (word/char) + LR / similarity, SBERT-cosine | Baselines, H4 |
| 2 | Semantic-only vs fused representation | H1 |
| 3 | Mining arms R vs S vs A | H2a, **H2b** |
| 4 | Contrastive bi-encoder vs cross-encoder pair classifier (incl. Ditto if feasible) | RQ4 |
| 5 | Full ACEM vs all baselines | H4 |
| 6 | 0/50/100% unseen test sets | H3 (unseen *sources* only if the audit finds source information) |
| 7 | Variant-swap set, attributes masked or dropped, noise added to titles | H5, robustness |
| Ablation | −attributes, −attribute loss, −mining, R instead of A, −guard, fusion variants | All |

Metrics: precision, recall, F1, ROC-AUC, PR-AUC, FPR, FNR, Recall@K (retrieval setting), training time, inference latency, parameters, peak GPU memory. Mean ± std over ≥3 seeds, plus bootstrap confidence intervals.

## 8. Compute feasibility (estimate, to be measured in Stage 3)

WDC Products is small. A base-size bi-encoder at max length 128, batch 32–64, with fp16 on a Colab T4 should take minutes per epoch, not hours. The plan is 3 mining arms × 2 representations × 3 seeds, plus baselines, for roughly 20–30 training runs. A free-tier GPU should handle that over several sessions, provided checkpoints are saved to Google Drive. Ditto is the main compute risk: it is a cross-encoder with an older codebase. The fallback is a RoBERTa cross-encoder with Ditto-style serialization and span typing, clearly labeled as "Ditto-style", not Ditto.

## 9. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| A 2024–2026 paper already covers C1 or C2 | Medium | Run the searches in `literature_review.md` §6. Fall back to C3 + C4 |
| Few negatives in WDC Products differ on an extractable attribute | Medium | The audit measures this first. If it is low, widen the attribute set or report it as a key finding |
| Attribute extraction is too noisy | Medium | Hand-labeled sample with precision and recall. Ablation with attributes masked |
| No per-offer source information, so Exp. 6 (unseen sources) is infeasible | High (the paper names no source field) | Report it. Keep the unseen-*entity* evaluation |
| Our R-SupCon reimplementation does not reproduce the published collapse on unseen products | Medium | Start from the official code (`wbsg-uni-mannheim/contrastive-product-matching`). Document every protocol difference |
| **R-SupCon pretrains with batch size 1024.** A Colab T4 cannot fit that with RoBERTa-base | High | First choice: **gradient caching** (GradCache, Gao et al., 2021, still to be verified), which reproduces the large-batch loss on less memory. Fallback: a smaller batch (e.g. 128) with shorter max length, documented as a deviation, then check how close we land to the published numbers. **The same batch size must be used for every contrastive arm** |
| 200 pretraining epochs on a free GPU | Medium | WDC Products is small, so each epoch is only a few steps at large batch sizes. Measure the time in Stage 3. If needed, use early stopping on validation loss for every arm equally |
| Arm S is favoured because it copies how the test negatives were built | Medium | Report it openly. Add the variant-swap test set (H5) as an evaluation that is independent of that construction |
| Cross-encoders beat ACEM on F1 | High | Pre-registered framing (H4). Report the retrieval and latency advantages honestly |
| Dataset license limits redistribution | Unknown | Do not redistribute data. Ship download scripts only |
| Colab session limits | Medium | Checkpoints to Drive. Small models first |

## 10. Exit criteria for Stage 1, and next steps

Stage 1 is complete when:

1. The checklist in `literature_review.md` §6 is done and the novelty statement in §2 is confirmed or revised.
2. `01_dataset_audit.ipynb` has run in Colab, and its `dataset_audit.json` confirms the schema, splits, overlaps, attribute coverage and attribute-conflict rate.
3. The license or terms of use have been read and recorded.

Then **Stage 2**: finalize the architecture, write out the full equations in `methodology.md`, and fix the protocol in `experiment_protocol.md` (seeds, hyperparameter grids, stopping rules, statistical tests) **before** any results are seen.
