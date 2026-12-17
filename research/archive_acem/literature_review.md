# Stage 1 — Literature Review and Novelty Assessment

**Project:** Enhancing Cross-source Product Entity Matching through Attribute-aware Contrastive Learning and Hard Negative Mining (working model name: ACEM)
**Stage:** 1 of 7 (literature, dataset feasibility, novelty)
**Date:** 2026-12-15

---

## 0. Verification status (read this first)

This review was written **without live web access**: web search is not enabled for this account, so no paper, venue, author list or repository could be opened during this stage. Everything below comes from the author's background knowledge of the field, which ends around mid-2026.

To keep that honest:

- Each paper has a **confidence tag**:
  - **High:** title, authors, venue and core method are well known and very likely correct.
  - **Medium:** the core idea is right, but some details (exact venue or year, author order, specific components) need checking.
  - **Low:** the paper probably exists as described, but it must be verified before it is cited.
- **No numerical results from any paper are quoted.** Before any number goes into the report, it has to be copied from the original PDF.
- Section 6 has a **verification checklist** and **search queries**. Run them in Google Scholar or Semantic Scholar before the novelty statement is final. Papers from 2024 to 2026 are the main risk, because they are the least well covered here.

### Verification log

**2026-12-15, round 1.** Facts were checked against full-text PDFs loaded into a NotebookLM notebook, with quotes. Items marked **[V]** below were verified this way.

- **WDC Products (P7) [V]:**
  - 11,715 offers describing 2,162 products;
  - 5 attributes per offer;
  - 4,500 pairs in each test split;
  - corner cases chosen by **title similarity**, not by attribute differences;
  - Table 3 reports seen and unseen F1.
- **Correction 1:** the figure "21,620 pairs" came from a summary NotebookLM wrote itself, not from the paper. It is discarded.
- **Correction 2:** the attribute set is **title, description, price, priceCurrency, brand**. There is no `specTableContent` field, as earlier assumed.
- **WDC-PAVE (P21) [V].** Its offers come from the broader WDC product corpus, **not** from WDC Products.
- **Still open:** the license (it is not printed in the WDC Products paper), whether there is a per-offer source field (not stated), and the venue and peer-review status of Zeng 2026 (P22).

**2026-12-15, round 2** (full texts of R-SupCon, Sudowoodo, SupCon, SimCSE, RocketQA, SBERT and JointBERT loaded in NotebookLM):

- **R-SupCon (P5) [V]:** mechanism, hyperparameters, how IDs are built (no test leakage), and the repository.
- **WDC Products [V]:**
  - Table 3 caption confirmed ("F1 scores for the class match").
  - The "25% drop" refers to **50% corner cases, medium**: 81.88 → 57.23.
  - Table 4 gives precision and recall.
- **Equations [V]:** SupCon, supervised SimCSE, RocketQA denoising thresholds, SBERT classification features.
- **Problems with this round:**
  1. **Robinson et al. (P12): NOT found** in the notebook. Re-upload it.
  2. **HierGAT** was cited under the arXiv ID 2104.08821, which is **SimCSE's** ID. The HierGAT facts came only from the WDC Products text, so the HierGAT paper itself is probably not loaded.
  3. NotebookLM described **JointBERT**'s second objective as "attribute classification". To the author's knowledge it is entity-ID (multi-class) classification. Check this.
  4. **Sudowoodo**'s negative sampling was reported as random in-batch. That conflicts with the author's recollection of a clustering-based method, and the quote given does not settle it. Check §§ on negative sampling.
  5. NotebookLM's claim that ACEM is "100% novel" holds **only for the sources loaded**. The 2023–2026 search is still outstanding.

**2026-12-16, round 3:**

- **Sudowoodo [V], §IV-B "Clustering-based negative sampling":** data items are turned into TF-IDF vectors, grouped with k-means, and negative pairs are drawn **inside a cluster**, so negatives are lexically similar. This settles the round-2 conflict: Sudowoodo *does* use hard negatives, and they are **similarity-based**.
- **JointBERT [V]:** the second objective is multi-class **entity-identifier** classification, not attribute classification.
- **HierGAT: the PDF is not in the notebook.** NotebookLM gave the title as "HierGAT: Hierarchical Graph Attention Network for Entity Matching" by "Lin et al.", taken from the WDC Products bibliography. That **conflicts** with the author's recollection (Yao et al., SIGMOD 2022, "Entity Resolution with Hierarchical Graph Attention Networks"). **Check on DBLP by hand.**
- **Robinson et al.: the PDF is not in the notebook.** Only its bibliography entry was found (arXiv 2010.04592). ACEM does **not** use its β-reweighting, so the paper is cited only for the idea. Check the citation by hand.
- **How R-SupCon was run on WDC Products: only partly verified.** The source-aware-sampling quote NotebookLM gave comes from the R-SupCon paper, not the WDC Products paper. Settle it from the official code in Stage 3. In WDC Products every offer has a global cluster ID, so in-batch false negatives should be rare there.
- **Word (Co-)Occurrence baseline [V]:** binary word co-occurrence features plus a LinearSVM, with a grid search. This is added to our baselines.

---

## 1. Scope of the review

These are the research areas the prompt asks for, and the questions each one answers for this project:

| Area | Question for this project |
|---|---|
| Entity matching (EM), classic and deep | What architectures are the baselines? Which ones are attribute-aware? |
| Transformer-based EM (Ditto etc.) | What is the strongest pair classifier (cross-encoder) to compare against? |
| Product matching benchmarks (WDC) | Which dataset controls hard negatives and unseen entities? |
| Sentence representation (SBERT, SimCSE) | Which bi-encoder backbone and training recipe to use? |
| Contrastive learning (SupCon) | Has contrastive learning already been applied to product matching? (Yes.) |
| Hard negative mining (dense retrieval) | What mining and false-negative-control techniques already exist? |
| Attribute-aware EM and attribute extraction | Has attribute-aware matching already been done? (Partly.) |
| Robustness of PLM-based EM | Is there evidence that models miss critical attribute differences? |

---

## 2. Paper-by-paper review

The template for each paper is: problem → architecture → data → metrics → findings → limitations → relation to ACEM.

### P1. Deep Learning for Entity Matching: A Design Space Exploration (DeepMatcher)
- **Authors / venue:** Mudgal, Li, Rekatsinas, Doan, Park, Krishnan, Deep, Arcaute, Raghavendra. SIGMOD 2018. **Confidence: High.**
- **Problem:** A systematic study of which deep learning designs work for EM on structured, textual and "dirty" records.
- **Architecture:** Attribute embedding → attribute summarization (SIF, RNN, attention, hybrid) → attribute-wise comparison → classifier.
- **Data:** The Magellan/DeepMatcher benchmarks (e.g. Abt-Buy, Amazon-Google, Walmart-Amazon, DBLP-ACM, iTunes-Amazon), in structured, textual and dirty variants.
- **Metrics:** F1.
- **Findings (qualitative):** Deep learning gains most on textual and dirty data. On clean structured data, it is roughly on par with classical learned matchers.
- **Limitations:** No pretrained language models. The comparison is attribute-aligned, so it assumes the schemas match. It is trained per dataset.
- **Relation to ACEM:** This is the origin of explicit attribute-wise comparison. Its "dirty" setting (values in the wrong attribute) is a direct precedent for our robustness experiment (Exp. 7).

### P2. Entity Matching with Transformer Architectures — A Step Forward in Data Integration
- **Authors / venue:** Brunner, Stockinger. EDBT 2020. **Confidence: High.**
- **Problem:** Whether pretrained Transformers (BERT, XLNet, RoBERTa, DistilBERT) improve EM.
- **Architecture:** Both records are serialized into one sequence for pair classification (a cross-encoder).
- **Data:** The Magellan/DeepMatcher benchmarks.
- **Metrics:** F1.
- **Findings:** Transformer cross-encoders beat DeepMatcher, with the largest gains on the harder textual and dirty datasets.
- **Limitations:** Scoring is quadratic in the number of records, so the approach needs blocking. There is no explicit attribute reasoning.
- **Relation to ACEM:** This is the "Transformer pair classification" baseline (prompt §5, item 4).

### P3. Deep Entity Matching with Pre-Trained Language Models (Ditto)
- **Authors / venue:** Y. Li, J. Li, Suhara, Doan, Tan. PVLDB 14(1), 2020. **Confidence: High.** Repository: `megagonlabs/ditto` (exists to the author's knowledge; still verify it).
- **Problem:** Making pretrained-LM cross-encoders strong and practical for EM.
- **Architecture:** Records are serialized as `[COL] attr [VAL] value`, then fed to a cross-encoder. Optional additions:
  - **domain-knowledge injection:** tagging spans such as product IDs and numbers, and normalizing them;
  - **summarization:** keeping high TF-IDF tokens of long text;
  - **data augmentation:** MixDA.
- **Data:** The Magellan/DeepMatcher benchmarks and the earlier WDC product corpus (computers, cameras, watches, shoes).
- **Metrics:** F1.
- **Findings:** State of the art when published. Domain-knowledge injection and augmentation help, especially on small training sets.
- **Limitations:**
  - It is a cross-encoder, so it cannot index records for retrieval.
  - The domain knowledge is hand-written regex and rules.
  - The original evaluation does not separate unseen entities.
- **Relation to ACEM:**
  - It is the strongest likely baseline.
  - **Its span typing is already a form of attribute awareness**, so ACEM's attribute component must be compared against Ditto with domain-knowledge injection, not only against plain BERT.
  - **Expectation to plan for:** cross-encoders usually beat bi-encoders on pair F1, so ACEM may not beat Ditto on F1. Section 5 handles this.

### P4. Dual-Objective Fine-Tuning of BERT for Entity Matching (JointBERT)
- **Authors / venue:** Peeters, Bizer. PVLDB 14(10), 2021. **Confidence: Medium-High.**
- **Problem:** Using entity identifiers (offer clusters) as an extra training signal.
- **Architecture:** A BERT pair classifier, plus an auxiliary multi-class objective that predicts the entity ID of each record.
- **Data:** WDC product data and DeepMatcher benchmarks.
- **Metrics:** F1.
- **Findings (qualitative):** The extra objective helps when there are several offers per entity and less, or not at all, when entities are sparse. The paper also analyses behaviour on entities not seen in training (verify the exact setup).
- **Limitations:** It needs entity IDs. Predicting entity IDs does not carry over to unseen entities.
- **Relation to ACEM:** It shows that **cluster IDs in WDC data can supervise representation learning**, which is the label source a supervised contrastive objective needs.

### P5. Supervised Contrastive Learning for Product Matching (R-SupCon)
- **Authors / venue:** Peeters, Bizer. WWW 2022 Companion (arXiv 2202.02098). **Confidence: High** on the method, **Medium** on the details. Repository: under the `wbsg-uni-mannheim` GitHub organization (verify).
- **Problem:** Applying supervised contrastive learning to product matching.
- **Architecture:** Two stages.
  1. **Pretraining:** a RoBERTa encoder is trained with SupCon on single offers labeled with entity (cluster) IDs.
  2. **Fine-tuning:** a pair classifier is trained on the frozen embeddings.
  - A **source-aware sampling** strategy reduces false negatives within a batch (verify how it works).
- **Data:** WDC Computers, Abt-Buy, Amazon-Google.
- **Metrics:** F1.
- **Findings (qualitative):** Large gains on Abt-Buy and Amazon-Google; smaller gains on WDC Computers.
- **Limitations:**
  - Negatives come from the batch and are not chosen for attribute conflicts.
  - There is no attribute modeling.
  - Entity IDs for two-source benchmarks are built through transitive closure of positive training pairs. Check how test entities are treated, because this is a possible source of optimistic results.
- **Relation to ACEM:** **This is the closest prior work.** Contrastive learning for product matching is therefore *not* novel. The "semantic-only contrastive" baseline (prompt §5, item 6) should be R-SupCon or a faithful reimplementation.
- **Verified details [V]:**
  - **IDs:** a correspondence graph is built from matching pairs in **train + validation only**, using 80% of the matches as regularization. Each connected component gets one label. **Test pairs are not used.**
  - **Source-aware sampling:** there is one sampling pool per source, holding that source's offers plus offers from other sources that share a known label. Each batch is drawn from one pool, so differently labeled offers in a batch are true non-matches.
  - **Why it matters:** without it, F1 collapses on Abt-Buy and Amazon-Google, because unannotated matches become false negatives.
  - **Negatives:** "All offers in a batch that do not carry the same label are treated as negatives." **There is no hard-negative mining.**
  - **Hyperparameters:**
    - RoBERTa-base;
    - **batch size 1024** for pretraining, 64 for fine-tuning;
    - τ = 0.07, learning rate 5e-5 with linear decay and 0.05 warmup;
    - 200 pretraining epochs; up to 50 fine-tuning epochs, stopping after 10 epochs without improvement.
  - **Not stated in the paper:** maximum sequence length and projection-head size. Take them from the code.
  - **Fine-tuning:** a frozen encoder works better than updating it. The pair classifier's input is (u, v, |u−v|, u∗v), trained with BCE.
  - **Code:** `github.com/wbsg-uni-mannheim/contrastive-product-matching`.

### P6. Sudowoodo: Contrastive Self-supervised Learning for Multi-purpose Data Integration and Preparation
- **Authors / venue:** R. Wang, Y. Li, J. Wang. ICDE 2023. **Confidence: Medium.**
- **Problem:** Learning record representations for EM and other data-preparation tasks with little labeled data.
- **Architecture:** Contrastive pretraining of a pretrained LM using data augmentation. Further components:
  - **clustering-based negative sampling**, which makes in-batch negatives harder;
  - a redundancy-regularization term (in the style of Barlow Twins);
  - pseudo-labeling for the semi-supervised setting.
- **Data:** The DeepMatcher benchmarks, plus other data-preparation tasks.
- **Metrics:** F1, and blocking recall.
- **Findings:** Strong results with few labels. Harder negatives help.
- **Limitations:** Its negatives are hard in embedding space, not by attribute conflict. It does not evaluate unseen entities.
- **Relation to ACEM:** **"Contrastive learning + hard negatives for EM" is already published.** ACEM cannot claim novelty for that combination. Any novelty has to come from *what kind* of hardness is used, and from how it is evaluated.

### P7. WDC Products: A Multi-Dimensional Entity Matching Benchmark
- **Authors / venue:** Peeters, Der, Bizer. EDBT 2024 (arXiv 2301.09521). **Confidence: High.**
- **Problem:** Earlier EM benchmarks do not control how hard the pairs are or whether test entities were seen in training.
- **Design:** The benchmark varies three dimensions:
  1. the share of **corner cases**: similar non-matches and dissimilar matches, chosen with similarity measures (20/50/80%);
  2. the share of **unseen entities** in the test set (0/50/100%);
  3. the **development-set size** (small/medium/large).
  It comes in pair-wise and multi-class formats, built from schema.org product offers from many web shops.
- **Systems evaluated [V]:** Magellan, Ditto, RoBERTa, HierGAT and R-SupCon.
- **Size [V]:** "11,715 unique product offers which describe 2,162 different products". Each test split has exactly 4,500 pairs. As reported, the pair-wise training splits are about 5,000 (small), 8,500 (medium) and about 25,000 (large) pairs; check this in the audit. The corpus is derived from PDC2020.
- **Attributes [V]:** "title, description, price, priceCurrency, and brand". The paper names no per-offer source or URL field.
- **Corner-case selection [V]:**
  - A negative corner case is a pair of non-matching offers whose text is "highly similar, e.g. differ only in a single product feature".
  - The similar clusters are found with Cosine, Dice and Generalized Jaccard on titles, plus a fastText title model, after DBSCAN pre-clustering on binary word-occurrence vectors.
  - **No explicit attribute comparison is used.**
- **Metrics:** Micro-F1, precision, recall.
- **Key result [V], Table 3, 80% corner cases, F1:**

  | Dev size | Model | Seen (0% unseen) | 50% unseen | 100% unseen |
  |---|---|---|---|---|
  | Small | R-SupCon | 77.48 | 64.25 | 51.91 |
  | Small | RoBERTa | 65.45 | 66.68 | 64.50 |
  | Medium | R-SupCon | 79.99 | 67.21 | 53.10 |
  | Medium | Ditto | 74.07 | 72.78 | 69.49 |
  | Medium | RoBERTa | 72.18 | 72.05 | 70.13 |
  | Medium | HierGAT | 71.40 | 67.64 | 67.45 |
  | Large | R-SupCon | 82.15 | 67.27 | 53.31 |
  | Large | Ditto | 79.46 | 68.81 | 67.94 |
  | Large | RoBERTa | 78.15 | 75.52 | 69.75 |
  | Large | HierGAT | 75.42 | 73.20 | 68.53 |

  Values were relayed through NotebookLM. **Check them against the PDF by eye before citing.** The caption confirms the values are "F1 scores for the class match". The text's "drop of 25%" refers to **50% corner cases, medium development set**: 81.88 → 57.23.

- **R-SupCon precision and recall [V], Table 4, medium development set:**

  | Corner cases | Split | Precision | Recall | F1 |
  |---|---|---|---|---|
  | 80% | Seen | 76.18 | 84.20 | 79.99 |
  | 80% | 50% unseen | 60.08 | 76.27 | 67.21 |
  | 80% | Unseen | **41.73** | 73.00 | 53.10 |
  | 50% | Seen | 79.04 | 84.93 | 81.88 |
  | 50% | Unseen | 45.70 | 76.53 | 57.23 |
  | 20% | Seen | 87.05 | 87.87 | 87.46 |
  | 20% | Unseen | 52.96 | 79.33 | 63.52 |

  **What this shows:** on unseen products, R-SupCon's failure is mostly a **precision** collapse (76 → 42 at 80% corner cases), while recall drops much less. In other words, it **matches unseen products that are similar but distinct**. That is the failure mode attribute-conflict negatives are meant to fix.
- **Authors' explanation [V]:** "The unseen dimension negatively impacts the precision of all matchers significantly while recall generally increases, only R-SupCon experiences drops in performance on both measures… The contrastive pre-training thus severely limits the generalization ability of this approach as the created clusters in the vector space are not useful for correctly disambiguating unseen products."
- **Limitations:** Attributes are sparse and noisy, and the brand field is often missing. There are no fields for capacity, model or colour.
- **Relation to ACEM:** **This is the primary dataset.** Its corner-case and unseen-entity dimensions line up directly with H2 and H3, so no custom leakage-prone split is needed.

### P8. The WDC Training Dataset and Gold Standard for Large-Scale Product Matching (LSPM)
- **Authors / venue:** Primpeli, Peeters, Bizer. WWW 2019 Companion. A v2 release followed. **Confidence: Medium-High.**
- **Problem:** A large, distantly supervised training corpus for product matching, built from offers that share product identifiers (GTIN, MPN, etc.).
- **Data:** Category subsets (computers, cameras, watches, shoes, all) in several training sizes, plus a hand-verified gold standard.
- **Findings:** Large weakly labeled training sets support deep matchers.
- **Limitations:** Test entities usually also appear in training, and the corner-case or unseen share is not controlled. WDC Products was created partly to fix this.
- **Relation to ACEM:** Secondary or fallback dataset only.

### P9. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
- **Authors / venue:** Reimers, Gurevych. EMNLP-IJCNLP 2019. **Confidence: High.**
- **Problem:** Making BERT practical for semantic similarity search.
- **Architecture:** A siamese or triplet bi-encoder with mean pooling. Trained with classification on `(u, v, |u−v|)` or with regression or triplet objectives.
- **Data:** NLI and STS benchmarks.
- **Metrics:** Spearman correlation on STS.
- **Findings:** Sentence embeddings that work with cosine similarity, at a tiny fraction of cross-encoder inference cost.
- **Limitations:** Generic semantic similarity is **not identity**: "256GB" and "512GB" are semantically close.
- **Relation to ACEM:** The backbone and the "SBERT + cosine + tuned threshold" baseline. Its weakness is exactly what the research problem targets.

### P10. Supervised Contrastive Learning (SupCon)
- **Authors / venue:** Khosla, Teterwak, Wang, Sarna, Tian, Isola, Maschinot, Liu, Krishnan. NeurIPS 2020. **Confidence: High.**
- **Problem:** Extending the contrastive (NT-Xent) loss to multiple positives defined by labels.
- **Architecture:** The loss over normalized embeddings with temperature τ. All same-label samples in the batch are positives.
- **Data:** ImageNet and CIFAR.
- **Metrics:** Top-1 accuracy, robustness.
- **Findings:** It beats cross-entropy and is more robust and less sensitive to hyperparameters.
- **Limitations:** It is sensitive to batch composition, and in-batch negatives are mostly easy.
- **Relation to ACEM:** The base objective, using WDC cluster IDs as labels.

### P11. SimCSE: Simple Contrastive Learning of Sentence Embeddings
- **Authors / venue:** Gao, Yao, Chen. EMNLP 2021. **Confidence: High.**
- **Problem:** Contrastive sentence representation learning.
- **Architecture:**
  - unsupervised: dropout noise creates the positive;
  - supervised: NLI entailment pairs are positives and **contradiction pairs are explicit hard negatives**.
- **Data:** Wikipedia and NLI, evaluated on STS.
- **Metrics:** Spearman correlation.
- **Findings:** Adding explicit hard negatives improves supervised sentence embeddings.
- **Limitations:** These are generic semantic tasks, not identity tasks.
- **Relation to ACEM:** The recipe for adding **one explicit hard negative per anchor** on top of in-batch negatives.

### P12. Contrastive Learning with Hard Negative Samples
- **Authors / venue:** Robinson, Chuang, Sra, Jegelka. ICLR 2021. **Confidence: High.**
- **Problem:** Principled hard negative sampling for contrastive learning.
- **Architecture:** Importance-weighted negatives, with a concentration parameter β that controls hardness. Combined with debiasing for false negatives.
- **Data:** Image, graph and sentence benchmarks.
- **Findings:** Hard negatives help, but only with care: harder is not always better, and false negatives must be handled.
- **Relation to ACEM:** The theory behind "hardness weighting". It supports an important control in our design: we must **compare against similarity-based hard negatives**, not only random ones.

### P13. Dense Passage Retrieval for Open-Domain Question Answering (DPR)
- **Authors / venue:** Karpukhin, Oğuz, Min, Lewis, Wu, Edunov, Chen, Yih. EMNLP 2020. **Confidence: High.**
- **Problem / architecture:** A dual-encoder retriever trained with in-batch negatives plus **BM25-mined hard negatives**.
- **Data / metric:** Open-domain QA datasets, top-k retrieval accuracy.
- **Findings:** One BM25 hard negative per question, added to in-batch negatives, clearly improves retrieval.
- **Relation to ACEM:** Supports a lexical-similarity hard-negative baseline (BM25 or TF-IDF), which is one of our three mining arms.

### P14. Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval (ANCE)
- **Authors / venue:** Xiong, Xiong, Li, Tang, Liu, Bennett, Ahmed, Overwijk. ICLR 2021. **Confidence: High.**
- **Architecture:** Hard negatives are mined from an ANN index of the model being trained, and the index is refreshed asynchronously.
- **Findings:** Hard negatives taken from the model itself beat static BM25 negatives.
- **Relation to ACEM:** A "model-mined semantic hard negatives" arm, if compute allows.

### P15. RocketQA: An Optimized Training Approach to Dense Passage Retrieval
- **Authors / venue:** Qu, Ding, Liu, Liu, Ren, Zhao, Dong, Wu, Wang. NAACL 2021. **Confidence: High.**
- **Architecture:** Cross-batch negatives; **denoised hard negatives**, where a cross-encoder removes likely false negatives; data augmentation.
- **Findings:** Many mined hard negatives are actually unlabeled positives, and removing them matters.
- **Relation to ACEM:** The direct precedent for our **false-negative guard** (prompt §6E: "avoid incorrectly labeling potentially matching pairs as negatives").

### P16. Entity Resolution with Hierarchical Graph Attention Networks (HierGAT)
- **Authors / venue:** Yao, Gu, Cong, Jin, Lv. SIGMOD 2022. **Confidence: Medium.**
- **Problem:** Capturing the importance of tokens and attributes for EM.
- **Architecture:** A hierarchical graph (token → attribute → entity) with graph attention, using contextual embeddings from a pretrained LM.
- **Data:** DeepMatcher benchmarks and WDC product data.
- **Findings:** Competitive with or better than Ditto on several datasets. Attention at the attribute level helps.
- **Limitations:** It is complex and needs attribute-aligned input. It is a cross-encoder-style matcher.
- **Relation to ACEM:** **Attribute-aware EM already exists**, so ACEM's attribute fusion is not a novelty claim by itself.

### P17. Probing the Robustness of Pre-trained Language Models for Entity Matching
- **Authors / venue:** Akbarian Rastaghi, Kamalloo, Rafiei. CIKM 2022 (short paper). **Confidence: Low-Medium. Verify before citing.**
- **Problem:** Whether PLM-based EM models are robust to perturbations of the input records.
- **Findings (as recalled):** PLM matchers are sensitive to perturbations such as attribute reordering and removal, and can rely on spurious cues.
- **Relation to ACEM:** Evidence for building a **counterfactual variant-swap test set** (Exp. 7 and H5).

### P18. Entity Matching using Large Language Models
- **Authors / venue:** Peeters, Steiner, Bizer. EDBT 2025 (arXiv 2310.11244). **Confidence: Medium-High.**
- **Problem:** Prompting and fine-tuning LLMs for EM, compared with PLM matchers.
- **Data:** Includes WDC Products.
- **Relation to ACEM:** Context only. LLMs are excluded as the primary model by the project rules. Its reported WDC Products numbers for PLM baselines can serve as a sanity check for our reimplementations. Copy them from the paper.

### P19. Attribute-value extraction: OpenTag and MAVE
- **OpenTag:** Zheng, Mukherjee, Dong, Li. KDD 2018. **Confidence: High.** BiLSTM-CRF with attention for extracting product attribute values from titles.
- **MAVE:** Yang, Wang, Yu, Kulkarni, Sanghai, Shu, Elsas, Kanagal. WSDM 2022. **Confidence: Medium.** A large multi-attribute value-extraction dataset built from Amazon product data.
- **Relation to ACEM:** WDC Products has no structured capacity, colour or model fields, so they have to be extracted. Learned extractors need labeled data for the right domain. **For a project of this size, a rule- and lexicon-based extractor with a measured precision and recall on a small hand-labeled sample is more defensible.** The literature is cited for context and as future work.

### P20. Deep Learning for Blocking in Entity Matching: A Design Space Exploration (DeepBlocker)
- **Authors / venue:** Thirumuruganathan, Li, Tang, Ouzzani, Govind, Paulsen, Fung, Doan. PVLDB 14(11), 2021. **Confidence: Medium.**
- **Problem / architecture:** Deep (including self-supervised) embedding-based blocking.
- **Metrics:** Recall@K and candidate-set size.
- **Relation to ACEM:** Justifies using **Recall@K** for the bi-encoder in the catalog-deduplication setting. This is where a bi-encoder has a real advantage over Ditto.

### P21. Using LLMs for the Extraction and Normalization of Product Attribute Values (WDC-PAVE)
- **Authors / venue:** Brinkmann, Baumann, Bizer. arXiv 2403.02130 (v4, July 2024). **[V]** Data: `github.com/wbsg-uni-mannheim/wdc-pave`.
- **Problem:** Extracting product attribute values from titles and descriptions, and normalizing them.
- **Data [V]:** 565 offers from 59 websites, in 5 categories: Computers & Accessories 174, Home & Garden 142, Office Products 118, Jewelry 99, Grocery 32. 4,687 manually verified attribute–value pairs covering 37 attributes, including Capacity, Color, Brand, Part Number, Generation and Manufacturer. The offers come from the broader WDC product corpus, **not** from WDC Products.
- **Method / findings:** LLM prompting (GPT-3.5, GPT-4). F1 figures are relayed in the notes; copy them from the paper before citing.
- **Relation to ACEM:** LLMs are **not** used as our extractor, per the project rules. WDC-PAVE is used as an **out-of-domain gold standard** to measure the precision and recall of our rule-based extractor, mainly on the Computers & Accessories offers and the attributes we share. Its license still needs checking.

### P22. Decomposition vs Augmentation: Isolating the Impact of Multi-Agent Architectures in Entity Resolution
- **Author / venue:** Zeng, 2026. Venue given only as "Proceedings of ACM", and peer-review status unknown. **Low weight.**
- **Relevant observation [V quote]:** On Abt-Buy, 13 of the single-LLM matcher's 33 false positives (about 39%) were products in the same model family that differed in colour or finish (e.g., "Canon PowerShot SD1100 IS silver" vs "… pink").
- **Relation to ACEM:** Anecdotal motivation only: errors from attribute variants persist even in LLM matchers. The sample is small and the venue is unclear, so it is not used as primary evidence.

*Sources loaded in the notebook but peripheral: AdapterEM, STEPMatch (ICEIS 2025), a multimodal fashion product-matching paper (Zalando), GC-DAM (ESWC 2025 workshop), a Polish product-matching benchmark. They may be mentioned briefly in related work and are not part of the matrix.*

### Supporting references (methodology, not part of the comparison matrix)
- **SimCLR / NT-Xent:** Chen, Kornblith, Norouzi, Hinton. ICML 2020. **High.**
- **CheckList:** Ribeiro, Wu, Guestrin, Singh. ACL 2020. **High.** The methodology behind counterfactual behavioural tests.
- **Statistical testing:** Dror, Baumer, Shlomov, Reichart, "The Hitchhiker's Guide to Testing Statistical Significance in NLP". ACL 2018. **High.** Supports paired bootstrap and permutation tests.

---

## 3. Comparison matrix

Key: ✓ = yes, ✗ = no, ◐ = partial, ? = must verify.

| # | Work | PLM-based | Contrastive objective | Targeted hard negatives | Explicit attribute modeling | Product data | Unseen-entity eval | Bi-encoder (indexable) | False-negative control |
|---|---|---|---|---|---|---|---|---|---|
| P1 | DeepMatcher (2018) | ✗ | ✗ | ✗ | ✓ attribute-wise | ◐ | ✗ | ✗ | ✗ |
| P2 | Brunner & Stockinger (2020) | ✓ | ✗ | ✗ | ✗ | ◐ | ✗ | ✗ | ✗ |
| P3 | Ditto (2020) | ✓ | ✗ | ✗ | ◐ span typing | ✓ | ✗ | ✗ | ✗ |
| P4 | JointBERT (2021) | ✓ | ✗ | ✗ | ✗ | ✓ | ◐ ? | ✗ | ✗ |
| P5 | R-SupCon (2022) | ✓ | ✓ supervised | ◐ source-aware batches | ✗ | ✓ | ✗ (in paper) | ✓ (stage 1) | ◐ |
| P6 | Sudowoodo (2023) [V] | ✓ | ✓ self-/semi-supervised | ✓ **TF-IDF k-means clusters (lexical)** | ✗ | ◐ | ✗ | ✓ | ◐ |
| P7 | WDC Products (2024) [V] | n/a | n/a | ✓ in test data, **chosen by title similarity** | ✗ | ✓ | ✓ controlled | n/a | n/a |
| P8 | WDC LSPM (2019) | n/a | n/a | ✗ | ✗ | ✓ | ✗ | n/a | n/a |
| P9 | SBERT (2019) | ✓ | ◐ triplet | ✗ | ✗ | ✗ | n/a | ✓ | ✗ |
| P10 | SupCon (2020) | n/a | ✓ | ✗ | ✗ | ✗ | n/a | ✓ | ✗ |
| P11 | SimCSE (2021) | ✓ | ✓ | ✓ NLI contradictions | ✗ | ✗ | n/a | ✓ | ✗ |
| P12 | Robinson et al. (2021) | ◐ | ✓ | ✓ similarity-weighted | ✗ | ✗ | n/a | ✓ | ✓ debiasing |
| P13 | DPR (2020) | ✓ | ✓ | ✓ BM25 | ✗ | ✗ | n/a | ✓ | ✗ |
| P14 | ANCE (2021) | ✓ | ✓ | ✓ ANN, from the model | ✗ | ✗ | n/a | ✓ | ✗ |
| P15 | RocketQA (2021) | ✓ | ✓ | ✓ denoised | ✗ | ✗ | n/a | ✓ | ✓ cross-encoder filter |
| P16 | HierGAT (2022) | ✓ | ✗ | ✗ | ✓ attribute-level attention | ✓ | ✗ | ✗ | ✗ |
| P17 | Robustness probing (2022) | ✓ | ✗ | ✗ | ◐ perturbations | ◐ | ✗ | ✗ | ✗ |
| P18 | LLM EM (2025) | LLM | ✗ | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ |
| P20 | DeepBlocker (2021) | ◐ | ◐ | ✗ | ✗ | ◐ | ✗ | ✓ | ✗ |
| P21 | WDC-PAVE (2024) [V] | LLM | ✗ | ✗ | ✓ attribute extraction | ✓ | ✗ | n/a | n/a |
| — | **ACEM (proposed)** | ✓ | ✓ | ✓ **attribute-conflict** | ✓ extracted attributes | ✓ | ✓ | ✓ | ✓ attribute-agreement guard |

Some cells, especially for P4, P5 and P6, depend on details that still need checking (Section 6).

---

## 4. What the literature already establishes

These points are already in the literature, so they are **not** contributions of this project:

1. **Pretrained-LM cross-encoders are strong product matchers** (P2, P3, P16).
2. **Supervised contrastive learning works for product matching** (P5).
3. **Contrastive learning with harder negatives works for EM** (P6). It also works for retrieval in general (P13–P15).
4. **Attribute-level or attribute-aware modeling helps EM** (P1, P3, P16).
5. **Difficulty and unseen entities hurt matchers** (P7). This is measured on a public benchmark.
6. **Mined hard negatives contain false negatives that need filtering** (P12, P15).

So the original idea, "attribute-aware representation + contrastive learning + hard negative mining", is a **combination of known parts**. Under the project rules, that combination alone is **not** a defensible novelty claim.

## 5. Gap analysis

Based on what the author knows (to be confirmed with the searches in Section 6), these questions appear to be open:

**G1. Which kind of hardness matters?** Existing hard-negative methods define hardness by **similarity**: lexical (BM25), embedding (ANN, clusters), or a similarity-weighted mix. Product identity fails at the **attribute** level: negatives that are near-identical except for one critical attribute (capacity, model number, colour, generation). Similarity-based and attribute-conflict-based negatives have not, as far as the author knows, been **directly compared** for product matching, and certainly not with the corner-case and unseen-entity dimensions held under control.

**G2. Does attribute targeting help on unseen entities?** Mining for attribute conflicts could teach a transferable rule ("differing capacity tokens mean NON-MATCH") rather than memorized entity identities. WDC Products is the first benchmark that allows a controlled test of this (0/50/100% unseen). No study is known that reports whether the *type* of negative changes the seen/unseen gap.

**G3. Can an attribute signal also guard against false negatives?** RocketQA filters false negatives with an expensive cross-encoder. Agreement on extracted attributes is a cheap, interpretable alternative for product data. How well it works, and how often it fires on WDC labels, has not been measured.

**G4. Behavioural evaluation of variant sensitivity.** Benchmarks report aggregate F1. No standard targeted test asks "does the model flip to NON-MATCH when only the capacity, colour or model token changes?" Robustness probing (P17) and CheckList (Ribeiro et al., 2020) provide the method, but no product-variant test set is known.

## 6. Verification checklist and search queries

**Must verify before citing** (open each PDF or official page):

- [ ] P5 R-SupCon: venue, the source-aware sampling procedure, how entity IDs are built for Abt-Buy and Amazon-Google and whether test pairs could leak, and the repository URL.
- [ ] P6 Sudowoodo: venue (ICDE 2023?), author list, the exact negative-sampling method.
- [x] P7 WDC Products: statistics, attributes, corner-case method, evaluated systems, Table 3. **[V]**
- [ ] P7 WDC Products: license (not in the paper; check the website), file names (audit notebook), confirm Table 3 by eye in the PDF.
- [ ] P4 JointBERT: whether it reports an unseen-entity analysis.
- [ ] P16 HierGAT: author list and datasets.
- [ ] P17 Robustness probing: existence, venue and findings.
- [ ] P18 LLM EM: venue and the PLM baseline numbers on WDC Products.
- [ ] P20 DeepBlocker: volume and number.

**Novelty searches** (Google Scholar or Semantic Scholar, 2022–2026; read the abstract of anything relevant):

1. `"hard negative" "entity matching" product`
2. `"attribute-aware" "contrastive" "entity matching"`
3. `"WDC Products" contrastive OR "hard negatives"`
4. `"product matching" "hard negative mining"`
5. `"entity resolution" "false negatives" "contrastive"`
6. `"product variants" matching "counterfactual" OR "perturbation"`
7. `"supervised contrastive" "entity resolution" 2024 OR 2025`
8. Look through the papers that cite P5 (R-SupCon) and P7 (WDC Products) on Semantic Scholar. This is the single most important check.

**Kill criterion:** if any paper already compares *attribute-conflict* negatives with *similarity-based* negatives for EM on controlled unseen entities, then G1 and G2 are no longer novel. The project would then fall back to G3 + G4 (the false-negative guard and the variant-sensitivity test set) as its contribution. Those still support a sound empirical study.
