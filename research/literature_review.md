# Literature Review: Approaches to Product Entity Matching, and the Choice of Ditto

## 0. Sources and verification

- **[V]** marks facts checked against the full text, via quotes extracted with NotebookLM over the PDFs, in three rounds (Dec 2026; log in §6).
- Other statements come from the author's background knowledge and are marked **[to verify]** where a detail matters.
- **No numerical result is quoted unless it is [V].**

---

## 1. The task, briefly

Entity matching (EM) decides whether two records refer to the same real-world entity. **Product matching** is EM over product offers from different shops.

What makes it hard:

- there are few or no shared identifiers;
- text is short and noisy (titles, partial descriptions);
- identity depends on small tokens (capacity, model code, colour);
- products in deployment are often absent from the training data.

WDC Products is a benchmark built to measure the last three, by varying the share of corner cases, the share of unseen products and the training-set size [V].

---

## 2. Families of approaches

### 2.1 Rule-based and string-similarity matching

- **Idea:** compute similarity features between attributes (Jaccard, cosine, edit distance, TF-IDF) and either set a threshold or train a classic classifier. Examples: Magellan (Konda et al., PVLDB 2016) [to verify]; the **Word (Co-)Occurrence** baseline in WDC Products, which feeds binary word co-occurrence features to a LinearSVM [V].
- **Strengths:** cheap, transparent, no GPU.
- **Weaknesses:**
  - *similar strings are not the same product*: high-similarity non-matches are exactly the corner cases WDC Products was built around;
  - *different strings can be the same product*: abbreviations and synonyms are missed.
- **In this study:** baselines B1–B3.

### 2.2 Deep learning before pretrained language models

- **Idea:** word embeddings, then attribute summarization (RNN or attention), then comparison and a classifier. Example: DeepMatcher (Mudgal et al., SIGMOD 2018).
- **Finding:** the largest gains over classic methods are on textual and dirty data.
- **Weaknesses:** trained from scratch per dataset, needs many labels, superseded by pretrained language models.
- **In this study:** background only.

### 2.3 Pretrained language models as pair classifiers (cross-encoders)

- **Idea:** serialize both offers into one sequence and fine-tune a Transformer to classify the pair. Attention runs across the two offers, so tokens can be compared directly.
- **Representatives:**
  - Brunner & Stockinger (EDBT 2020): BERT-family cross-encoders beat DeepMatcher.
  - **Ditto** (Li et al., PVLDB 2020) [V]: `[COL] attr [VAL] value` serialization, plus three optimizations: **domain-knowledge injection**, **TF-IDF summarization** of long text, and **data augmentation (MixDA)**.
  - HierGAT (SIGMOD 2022) [to verify authors]: hierarchical graph attention over tokens and attributes.
- **On WDC Products** (Table 3, 80% corner cases, medium, F1 seen / 50% / 100% unseen) [V]:
  - **Ditto 74.07 / 72.78 / 69.49**;
  - RoBERTa 72.18 / 72.05 / 70.13;
  - HierGAT 71.40 / 67.64 / 67.45.
- **Strengths:** strong accuracy, and **robust on unseen products**: the cross-encoders lose about 2–7 points from seen to unseen.
- **Weaknesses:** every candidate pair must be scored, so matching a whole catalog needs a cheap first step (blocking) to pick candidates.
- **In this study:** **the method we reproduce (Ditto)** and baseline B5 (plain RoBERTa).

### 2.4 Bi-encoders and contrastive representation learning

- **Idea:** encode each offer separately into a vector, then compare vectors. This allows indexing and retrieval.
- **Representatives:**
  - Sentence-BERT (EMNLP 2019) [V]: siamese bi-encoder; its classification objective uses (u, v, |u−v|).
  - **R-SupCon** (Peeters & Bizer, WWW 2022 Companion) [V]: supervised contrastive pretraining of RoBERTa-base on offers labeled with cluster IDs, batch size 1024, τ = 0.07, 200 epochs; then a pair classifier on (u, v, |u−v|, u∗v) with the encoder frozen.
  - Sudowoodo (ICDE 2023) [V]: self-supervised contrastive learning, with negatives drawn from TF-IDF k-means clusters (lexically similar items).
- **On WDC Products** [V]:
  - R-SupCon is **best on seen** products (79.99 at medium) but **collapses on unseen** ones (53.10);
  - its precision falls from 76.18 to 41.73 (Table 4);
  - the authors' explanation: the clusters learned in embedding space "are not useful for correctly disambiguating unseen products".
- **Strengths:** fast retrieval and scalable deduplication.
- **Weaknesses:** generalizes worse to unseen products here; very large batches are hard to fit on free GPUs.
- **In this study:** zero-shot SBERT (B4); R-SupCon as an optional comparison; the contrastive extension (archived ACEM design) as future work.

### 2.5 Large language models

- **Idea:** prompt or fine-tune LLMs to decide pairs. Example: Peeters, Steiner & Bizer, *Entity Matching using Large Language Models* (EDBT 2025) [to verify numbers].
- **Strengths:** little labeled data needed; strong zero-shot ability.
- **Weaknesses:**
  - API or GPU cost, and latency;
  - results harder to reproduce;
  - a small study [V] found that most of an LLM matcher's false positives were colour or finish variants of the same model family (Zeng, 2026; venue unclear, so low weight).
- **In this study:** excluded as a model, by the project rules. Mentioned for context.

### 2.6 Attribute extraction (supporting technique)

- **Idea:** pull attribute values (capacity, colour, model) out of titles, then normalize them.
- **Examples:** OpenTag (KDD 2018); MAVE (WSDM 2022); WDC-PAVE (Brinkmann, Baumann & Bizer, 2024) [V], which provides 565 offers with 4,687 verified attribute–value pairs from the broader WDC corpus, not from WDC Products.
- **In this study:** a rule-based extractor feeds our extension. WDC-PAVE can serve as an out-of-domain gold standard for measuring it.

---

## 3. Analysis and choice of approach

The criteria reflect a single student project on free Colab, in an NLP course, where the results of a paper must be checked for faithfulness.

| Criterion | Rules / similarity (2.1) | DeepMatcher (2.2) | **Ditto (2.3)** | HierGAT (2.3) | R-SupCon (2.4) | LLM (2.5) |
|---|---|---|---|---|---|---|
| Official code available | partial | ✓ | **✓ `megagonlabs/ditto`** | ? | ✓ [V] | n/a |
| Published target numbers on WDC Products | ✓ (Word-Cooc) | ✗ | **✓ Table 3 [V]** | ✓ [V] | ✓ [V] | ✓ (2025) |
| Fits a free T4 without changing the method | ✓ | ✓ | **✓ (batch 32–64)** | ? | ✗ (batch 1024) | ✗ / costly |
| Core NLP content (Transformers, fine-tuning) | low | medium | **high** | high | high | excluded by rules |
| Components to analyse (ablations) | few | some | **4 clear ones** | complex | 2 | prompt only |
| Robust on unseen products (published) | – | – | **✓ 74→69** | 71→67 | ✗ 80→53 | – |
| Room for a student extension | – | – | **domain knowledge from extracted attributes** | – | negatives, attributes | – |

**Decision: Ditto.**

- It can be reproduced **faithfully** on the hardware available.
- Its published numbers on WDC Products are verified.
- It has well-defined components to analyse.
- Its domain-knowledge mechanism leads naturally to a small, testable extension using attributes extracted from product titles.

R-SupCon is the more striking result, because of its collapse on unseen products. But its batch size of 1024 cannot be reproduced on a free GPU without changing the method, and that would undermine a *faithfulness* study.

---

## 4. Ditto in more detail (summary; full description in `methodology.md`)

| Component | What it does | Where it may matter on WDC Products |
|---|---|---|
| Serialization | `COL title VAL … COL brand VAL …` for each offer, the two joined as one sequence pair | keeps attribute boundaries |
| Domain-knowledge (DK) injection | marks or normalizes informative spans (e.g. product IDs, numbers) | corner cases that differ in one token |
| Summarization | keeps the tokens with the highest TF-IDF when the input is longer than the maximum length | long descriptions (about 517 characters on average in our audit) |
| Data augmentation (MixDA) | applies operators such as span deletion or attribute shuffling, and interpolates the encodings of original and augmented examples | the small training set |

The exact DK span types, the augmentation operators and the default hyperparameters must be **verified from the paper and the repository** before the reproduction (README, NotebookLM prompt).

---

## 5. Gap this study addresses

1. **Has Ditto's WDC Products result been independently reproduced?** No such reproduction is known to the author. Robustness on unseen products is the main reason to choose a cross-encoder, so a faithfulness check is worthwhile.
2. **What drives Ditto's robustness on unseen products?** Table 3 gives only end-to-end numbers. A per-component ablation on the 0/50/100% unseen test sets is not reported there.
3. **Is Ditto's built-in domain knowledge enough for product variants?** Its DK is generic (IDs, numbers). Variant identity depends on typed attributes (capacity vs size vs colour). Whether typed, normalized attribute knowledge helps on corner cases and unseen products is open, and is the question behind our extension.

---

## 6. Verification log (abridged)

- **Round 1 [V], WDC Products:**
  - 11,715 offers, 2,162 products;
  - 4,500 pairs per test split;
  - attributes: title, description, price, priceCurrency, brand;
  - corner cases chosen by title similarity (Cosine, Dice, Generalized Jaccard, fastText) after DBSCAN, with no attribute comparison;
  - Table 3 (F1 for the class match) and Table 4 (precision and recall).
  - Correction: the figure "21,620 pairs" came from a NotebookLM summary, not the paper.
- **Round 2 [V], R-SupCon:**
  - source-aware sampling;
  - IDs built from train + valid only;
  - batch 1024, τ = 0.07, learning rate 5e-5, 200 epochs, frozen encoder plus a (u, v, |u−v|, u∗v) classifier;
  - code at `wbsg-uni-mannheim/contrastive-product-matching`.
  - The "25% drop" sentence refers to 50% corner cases, medium: 81.88 → 57.23.
- **Round 3 [V]:**
  - Sudowoodo's negatives come from TF-IDF k-means clusters;
  - JointBERT's second objective is entity-ID classification;
  - WDC Products' Word-Cooc baseline is binary word co-occurrence + LinearSVM.
  - HierGAT and Robinson et al. are not in the notebook: their citations need checking by hand.
- **Audit of our own copy:** matches the paper (4,500 test pairs with 500 matches; medium training set of 6,000 pairs). The files also contain an `is_hard_negative` column. The 100%-unseen test set shares no product with training.
- **Round 4 [V], how Ditto was run:**
  - WDC Products §5.1: RoBERTa-base; augmentation with the delete operator; 50 epochs; batch 64; learning rate 5e-5 with linear decay and warmup; every model trained 3 times, mean F1 reported. DK and summarization are not mentioned.
  - Ditto paper:
    - product DK span types: product ID, brand, configurations (numbers);
    - spans are detected with NER and regular expressions, and marked as `[TYPE] … [/TYPE]`;
    - summarization keeps non-stopword tokens with high TF-IDF;
    - augmentation operators: span_del, span_shuffle, attr_del, attr_shuffle, entry_swap; MixDA with λ ~ Beta(0.8, 0.8);
    - defaults: max length 256, learning rate 3e-5, batch 32 with MixDA / 64 without, fp16;
    - Abt-Buy F1 89.33 (mean of 5 runs, Table 5); WDC Computers 80.76 / 88.62 / 91.70 / 95.45 for small / medium / large / xlarge (Table 6).
- **Resolved by round 4 (kept for the record):**
  - exactly how WDC Products ran Ditto (DK type, summarization, augmentation, model, maximum length, epochs, seeds);
  - Ditto's own default hyperparameters;
  - one target number from the Ditto paper for the optional second reproduction.

## 7. References (core)

- Li, Y., Li, J., Suhara, Y., Doan, A., Tan, W.-C. Deep Entity Matching with Pre-Trained Language Models. PVLDB 14(1), 2020. [V]
- Peeters, R., Der, R. C., Bizer, C. WDC Products: A Multi-Dimensional Entity Matching Benchmark. EDBT 2024. arXiv:2301.09521. [V]
- Peeters, R., Bizer, C. Supervised Contrastive Learning for Product Matching. WWW 2022 Companion. arXiv:2202.02098. [V]
- Reimers, N., Gurevych, I. Sentence-BERT. EMNLP-IJCNLP 2019. [V]
- Wang, R., Li, Y., Wang, J. Sudowoodo. ICDE 2023. [V]
- Peeters, R., Bizer, C. Dual-Objective Fine-Tuning of BERT for Entity Matching (JointBERT). PVLDB 14(10), 2021. [V]
- Brinkmann, A., Baumann, N., Bizer, C. Using LLMs for the Extraction and Normalization of Product Attribute Values. arXiv:2403.02130, 2024. [V]
- Mudgal, S. et al. Deep Learning for Entity Matching: A Design Space Exploration. SIGMOD 2018.
- Brunner, U., Stockinger, K. Entity Matching with Transformer Architectures. EDBT 2020.
- HierGAT (SIGMOD 2022), [to verify authors and title].
- Peeters, R., Steiner, A., Bizer, C. Entity Matching using Large Language Models. EDBT 2025. [to verify]

The full annotated review of 20+ papers from the earlier design is kept in `archive_acem/literature_review.md`.
