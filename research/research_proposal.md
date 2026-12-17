# Research Proposal

**English title:** Product Entity Matching Using Transformer-based Language Models: A Reproduction Study of Ditto on the WDC Products Benchmark with Attribute-aware Domain Knowledge

**Vietnamese title:** Đối sánh thực thể sản phẩm bằng mô hình ngôn ngữ Transformer: Nghiên cứu tái hiện phương pháp Ditto trên bộ dữ liệu WDC Products và mở rộng tri thức thuộc tính

| | |
|---|---|
| Method studied and reproduced | **Ditto** — Li, Li, Suhara, Doan, Tan. *Deep Entity Matching with Pre-Trained Language Models.* PVLDB 14(1), 2020 [V] |
| Results to reproduce | The Ditto rows of **Table 3** in Peeters, Der, Bizer. *WDC Products: A Multi-Dimensional Entity Matching Benchmark.* EDBT 2024 [V] |
| Optional second check | One result reported in the Ditto paper itself (e.g. Abt-Buy); target number still to verify |
| Dataset | WDC Products (pair-wise, 80% corner cases; development sets small / medium / large; test sets at 0 / 50 / 100% unseen products) |
| Environment | Google Colab (T4 GPU) + PyTorch + Hugging Face Transformers |
| Demo | Product Matching Demo: compare two offers, show the attributes that agree or conflict, deduplicate two CSV catalogs |

[V] = checked against the paper text (see `literature_review.md`, verification log).

---

## 1. Problem statement

**Product entity matching** decides whether two product offers, usually from different web shops, describe the same real-world product.

- **Input:** two offers, each with title, description, brand, price and currency. These are the five attributes of WDC Products [V].
- **Output:** MATCH or NON-MATCH, with a confidence score.

**Why it is hard:**

- **Similar text does not mean the same product.** "iPhone 15 Pro Max 256GB" and "iPhone 15 Pro Max 512GB" are near-identical strings but different products.
- **Different text can mean the same product.** "Samsung Galaxy S24 Ultra 256GB Titanium Gray" and "Galaxy S24U 256G Grey" look different but are the same product.
- **The data is noisy and incomplete.** The audit of our WDC Products copy shows:
  - the brand field is missing in about 65% of offers;
  - the description is missing in about 25%;
  - there are no structured fields for capacity, model or colour.
- **Products in deployment are often new.** In WDC Products, every matcher loses accuracy on products never seen in training [V].

## 2. Objectives

1. **Reproduce Ditto on WDC Products** and judge how faithful the published results are, against criteria fixed in advance.
2. **Analyse Ditto's components**: serialization, domain-knowledge injection, summarization, data augmentation. Show what each contributes, using ablations.
3. **Extend Ditto with attribute-aware domain knowledge.** Inject attributes that a rule-based extractor finds (brand, model, capacity, size, colour) and test whether this helps on hard negatives and unseen products.
4. **Build a working demo** on top of the trained model.

## 3. Research questions and hypotheses

| ID | Question | Hypothesis / success criterion (fixed before running) |
|---|---|---|
| **RQ1** | Can Ditto's published results on WDC Products be reproduced on Colab? | **R1:** for 80% corner cases with the medium development set, our 3-seed mean F1 is within **±3.0 points** of the published 74.07 / 72.78 / 69.49 (seen / 50% / 100% unseen), **or** the published value lies inside our 95% bootstrap CI |
| RQ1b | (optional) Can a result from the original Ditto paper be reproduced? | R1b: the same rule against the number in the Ditto paper (to verify) |
| **RQ2** | Which Ditto components matter on WDC Products? | **H2:** removing domain-knowledge injection lowers F1 on test sets with many corner cases. The effects of summarization and augmentation are measured without an expected direction |
| **RQ3** | Does Ditto hold up better on unseen products than other approaches? | **H3:** the published gap is small for Ditto (74.07 → 69.49) and large for R-SupCon (79.99 → 53.10) [V]. Our reproduction shows the same ordering |
| **RQ4** | Does attribute-aware domain knowledge improve Ditto? | **H4:** Ditto with attribute knowledge has higher F1 than default Ditto, mostly through **higher precision** (fewer false positives on similar-but-different variants), and the gain is at least as large on 100% unseen as on seen |
| **RQ5** | Is the model sensitive to single-attribute variants? | **H5:** on a variant-swap test set (one attribute changed, e.g. 256GB → 512GB), the attribute-aware model predicts NON-MATCH more often than default Ditto |

## 4. Scope and non-goals

- **No LLMs** as matchers or extractors, per the project rules. LLM-based matching is covered only in the literature review.
- **No new architecture is claimed.** The contributions are a faithful reproduction, an ablation analysis, and one small, well-tested extension.
- **No "unseen sources" experiment** in the main study: the pair files have no source column (audit). A 5.1 GB corpus with URLs exists and could enable it later.

## 5. Report structure (mapped to the course requirements)

| Required section | Chapter | Source material |
|---|---|---|
| Problem statement | 1. Problem Statement | §1 above |
| Approaches to the problem | 2. Approaches to Product Entity Matching | `literature_review.md` §2 |
| Analysis and choice of a suitable approach | 3. Choosing an Approach | `literature_review.md` §3 |
| Detailed analysis of the approach | 4. Ditto in Detail (4.1 the original method; 4.2 our attribute-aware extension) | `methodology.md` |
| Experiments and checking the paper's faithfulness | 5. Experiments (5.1 setup; 5.2 **reproduction**; 5.3 ablations; 5.4 extension; 5.5 robustness and errors; 5.6 demo) | `experiment_protocol.md`, notebooks |
| Summary and future directions | 6. Conclusion and Future Work | results; ACEM design (archived) as a future direction |

## 6. What already exists and is reused

- **Data** on Google Drive: 80/50/20% pair-wise files plus validation files, all audited (`results/metrics/dataset_audit.json`). Findings:
  - every test set has 4,500 pairs, 500 of them matches;
  - the medium training set has 6,000 pairs (1,500 matches);
  - the 100%-unseen test set shares **no** product with training.
- **Pipeline:** notebooks 01–03 and `src/` cover loading, leakage checks, attribute extraction (v2), metrics, bootstrap tests and baselines B1–B4.
- **Verified facts from the literature:** Table 3 and Table 4 of WDC Products, R-SupCon details, and so on.

## 7. Risks

| Risk | Mitigation |
|---|---|
| The official Ditto code (2020) depends on NVIDIA `apex` and old library versions | Patch it to use `torch.cuda.amp` and pin versions in the notebook. Every patch is logged as a deviation, and none may change the model or the training logic |
| WDC Products may not state exactly how Ditto was run | Verify with NotebookLM (prompt in README). Where something is not stated, use Ditto's defaults and record that as an assumption |
| Variance between fine-tuning runs | 3 seeds, bootstrap CIs, and the tolerance rule fixed in advance (R1) |
| Extractor noise could hurt the extension | Extractor v2, its conflict rate on true matches (gate in notebook 02), a hand-labeled quality sample, and an ablation |
| Colab time limits | Checkpoints on Drive. The medium development set comes first; small and large only if time remains |
