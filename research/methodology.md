# Methodology

**Part A** describes Ditto as published: the method we reproduce.
**Part B** describes our extension: attribute-aware domain knowledge.
**Part C** describes how the extension is evaluated and the demo pipeline.

Details verified in round 4 are summarized in A.7. Earlier **[to verify]** notes in A.2–A.6 are resolved there.

---

## Part A — Ditto (Li et al., PVLDB 2020)

### A.1 Task formulation

An offer is $x = (\text{title}, \text{description}, \text{brand}, \text{price}, \text{priceCurrency})$. The task is to predict $y \in \{0, 1\}$ for a pair $(a, b)$: 1 if both offers describe the same product.

### A.2 Serialization

Each offer becomes one string of attribute–value markers:

$$\text{ser}(x) = \texttt{COL}\ \text{title}\ \texttt{VAL}\ t\ \ \texttt{COL}\ \text{brand}\ \texttt{VAL}\ b\ \ \texttt{COL}\ \text{description}\ \texttt{VAL}\ d\ \ \dots$$

The pair is encoded as one sequence, which makes the model a **cross-encoder**:

$$\text{input}(a,b) = \texttt{[CLS]}\ \text{ser}(a)\ \texttt{[SEP]}\ \text{ser}(b)\ \texttt{[SEP]}$$

**[to verify]:** which attributes WDC Products serialized for Ditto, whether price is included, and the marker format (`COL`/`VAL` or `[COL]`/`[VAL]`). The reproduction must follow whatever WDC Products did.

### A.3 Model and objective

A pretrained Transformer $f_\theta$ (Ditto supports BERT, DistilBERT and RoBERTa [V]) produces a pair representation from the `[CLS]` position, followed by a linear classifier:

$$h = f_\theta(\text{input}(a,b))_{\texttt{[CLS]}}, \qquad p(y \mid a,b) = \operatorname{softmax}(W h + c)$$

$$\mathcal{L}_{\text{CE}} = -\sum_{(a,b,y)} \log p(y \mid a, b)$$

The model is selected on validation F1, and the decision threshold is tuned on validation as well. **[to verify]:** whether Ditto's code tunes the threshold or uses 0.5.

### A.4 Optimization 1: domain-knowledge (DK) injection [V: exists; details to verify]

Before encoding, informative spans are **typed**, i.e. wrapped with markers that name their type, and/or **normalized**, i.e. rewritten into a canonical form. The paper's examples include product identifiers and numbers. The purpose is to draw the model's attention to tokens that decide identity.

**[to verify]:** the span types and detectors of the "product" DK option in the repository (regular expressions and/or a NER model), and the marker format.

### A.5 Optimization 2: TF-IDF summarization [V: exists]

When $\text{ser}(x)$ is longer than the maximum length, the tokens with the **highest TF-IDF** (computed over the training corpus) are kept, in their original order, until the length budget is used up. Low-information tokens of long descriptions are dropped first.

This matters for WDC Products: descriptions average about 517 characters in our audit, which exceeds typical maximum lengths.

### A.6 Optimization 3: data augmentation with MixDA [V: exists; details to verify]

1. An augmentation operator $\text{aug}$ is applied to an example, e.g. token deletion, span shuffling, attribute deletion or swapping the two offers. **[to verify the list]**
2. The encodings of the original and the augmented example are **interpolated**:

$$\lambda \sim \text{Beta}(\alpha, \alpha), \qquad \tilde h = \lambda\, f_\theta(x)_{\texttt{[CLS]}} + (1-\lambda)\, f_\theta(\text{aug}(x))_{\texttt{[CLS]}}$$

3. The classifier is trained on $\tilde h$ with the original label.

**[to verify]:** α, and whether λ is forced to be at least 0.5, which keeps the original example dominant.

### A.7 Configuration used for the reproduction (verification round 4)

**Verified [V]** (WDC Products §5.1; Ditto paper §2.3, 3.1–3.3, 4.2):

| Setting | Value | Source |
|---|---|---|
| Language model | RoBERTa-base | WDC Products |
| Optimizations | **data augmentation with the delete operator (MixDA)**. DK injection and summarization are **not mentioned** for WDC Products, so they are off | WDC Products |
| Batch size / learning rate | 64 / 5e-5, linearly decreasing with warmup | WDC Products |
| Epochs and selection | 50 epochs; checkpoint with the best validation F1 | WDC Products |
| Runs | 3 per setup; Table 3 reports the **mean** F1 | WDC Products |
| MixDA | λ ~ Beta(0.8, 0.8) | Ditto paper |
| Serialization | `[COL] attr [VAL] value`; pair = `[CLS] e [SEP] e' [SEP]` | Ditto paper |
| fp16 | yes | Ditto paper |

**Assumptions** (not in either source; listed as threats to validity):

| ID | Assumption | Basis |
|---|---|---|
| A1 | max length 256 | Ditto paper default |
| A2 | serialized attributes: title, brand, description, price, priceCurrency | all five WDC attributes. Tested by the sensitivity run *A-title-only* |
| A3 | warmup ratio 0.05 | the same group's R-SupCon setting |
| A4 | `COL` / `VAL` as plain words, no new embeddings | avoids randomly initialized tokens |
| A5 | MixDA mixes the final-layer [CLS] encodings; no constraint on λ | the Ditto paper says hidden representations are mixed; it gives no constraint |
| A6 | the delete operator removes a span of 1–4 tokens (`span_del`), never the attribute markers | Ditto paper Table 2 |
| A7 | gradient accumulation (4 × 16) for the effective batch of 64 | T4 memory. Mathematically equivalent here, since the model has no batch normalization |
| A8 | threshold tuned on validation; F1 at 0.5 also reported | our protocol |

**Implementation:** a re-implementation (`src/models/ditto.py`), because the official repository could not be run in the build environment. It was tested on synthetic data:
- the model learns (validation F1 0.58 → 1.0);
- an interrupted run resumes exactly (same loss after resuming).

---

## Part B — Extension: attribute-aware domain knowledge (AttrDK)

### B.1 Motivation

Ditto's DK is generic: "a number", "an ID". For product variants, what decides identity is the **typed** value. "256" as storage capacity, "15.6" as screen size and "2" as pack size mean very different things. Formatting also varies: `256G`, `256 GB`, `256GB`.

In our audit of WDC Products:
- 77.8% of training negatives show at least one conflict on an extracted attribute;
- so do 58.5% of hard negatives (title similarity > 0.5).

This is preliminary: it was measured with extractor v1, which also flagged too many true matches, and will be re-measured with v2.

### B.2 Attribute extractor (shared with notebook 02)

The extractor is rule-based and lexicon-based; no LLM is involved.

| Attribute | Rule (title first; description only as a fallback, except model) | Normalized form |
|---|---|---|
| brand | the brand field, else a lexicon built from training brands; company suffixes removed; aliases (e.g. Hewlett Packard → hp) | `hp` |
| model | title tokens mixing letters and digits, ≥ 3 characters, with a stop-list (5g, 4k, ddr4, …) and unit tokens excluded | `cf258a` |
| capacity | number + MB/GB/TB (`G` only if ≥ 8, to skip "5G") | `256gb` |
| size | number + inch/"/cm/mm, excluding "2 in 1" | `39.5cm` |
| colour | closed multilingual lexicon of about 40 words | `gray` |

**Relation between two offers, per attribute:**

- **agree:** the value sets overlap, or (for model) one code is a prefix of the other, or (for brand and model, since v2) a value of one offer appears in the other offer's title;
- **conflict:** both offers have values, and none of the above holds;
- **missing:** at least one offer has no value.

**Quality is measured, not assumed:**
- the conflict rate on true matches (gate in notebook 02: must be ≤ 10%);
- per-attribute precision and recall on 150 hand-labeled training offers;
- optionally, WDC-PAVE as an out-of-domain gold standard.

### B.3 Injection variants

| Variant | What is added to the Ditto input | Level | Role |
|---|---|---|---|
| **AttrDK-col** (main) | an extra attribute column per offer: `COL attributes VAL brand hp model cf258a capacity none size none color black` | offer | main extension. Simple, leaves the original text untouched, normalizes formats |
| AttrDK-span | typed markers around the detected values inside the title, e.g. `[CAP] 256gb [/CAP]`, with the value normalized | offer | the closest analogue of Ditto's own DK; ablation |
| AttrDK-hint | a pair-level column: `COL check VAL capacity conflict model agree color missing …` | pair | gives the comparison explicitly. Highest risk of copying extractor errors; Tier 3 |

**Why AttrDK-col is the main variant.** It adds information without rewriting the original tokens. If extraction fails, the original text is still there. It also lets the cross-encoder's attention compare the typed values of the two offers directly.

### B.4 Controls

- AttrDK is compared with **default Ditto** (its own DK) and with **Ditto without DK**. Everything else stays fixed: model, maximum length, seeds, training data.
- **AttrDK-col with values replaced by `none`:** this checks that any gain comes from the attribute *content*, not from the extra length or format.

---

## Part C — Evaluation instruments and the demo

### C.1 Variant-swap test set (RQ5)

Built only from **test** offers, and only for evaluation.

1. For an offer with an extractable capacity, colour, size or model value, create a copy in which **exactly one** value is replaced by another value of the same attribute, taken from the training vocabulary (e.g. 256GB → 512GB). The pair (original, copy) is labeled **NON-MATCH**.
2. 100 generated pairs are checked by hand, and the share that are not real variants is reported.
3. **Variant sensitivity** = the share of these pairs predicted NON-MATCH.

**Identity-preserving perturbations** are applied to test positives, which stay MATCH: unit formatting ("256GB" ↔ "256 GB"), casing, brand removed, description removed. The metric is the drop in recall.

### C.2 Demo pipeline (Product Matching Demo)

1. **Single pair:** run the Ditto or AttrDK model and show the probability. Show the extracted attributes side by side, marked agree / conflict / missing.
2. **Two CSV catalogs:**
   - **blocking:** for each offer in catalog A, retrieve the top-K candidates in catalog B by character TF-IDF or SBERT cosine (baselines B3/B4);
   - **matching:** score the candidate pairs with the trained model;
   - **output:** pairs above the threshold tuned on validation, exportable as CSV.
3. The demo always shows the **model prediction**, the **confidence** and the **attribute evidence** separately. The attribute evidence explains the decision; it is not the decision.
