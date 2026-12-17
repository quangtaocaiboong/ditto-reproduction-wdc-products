# Reproducing Ditto on the WDC Products Benchmark

**Product Entity Matching Using Transformer-based Language Models: A Reproduction Study of Ditto on the WDC Products Benchmark with Attribute-aware Domain Knowledge**

Course project for *Modern Approaches in Natural Language Processing (CO5087)*, Ho Chi Minh City University of Technology (HCMUT), VNU-HCM.
Student: La Quang Huy (2470736). Instructor: Dr. Nguyen Duc Dung.

## Papers studied

| Role | Paper |
|---|---|
| **Main paper verified** | R. Peeters, R. C. Der, C. Bizer. *WDC Products: A Multi-Dimensional Entity Matching Benchmark.* EDBT 2024. [arXiv:2301.09521](https://arxiv.org/abs/2301.09521) |
| **Method studied and reproduced** | Y. Li, J. Li, Y. Suhara, A. Doan, W.-C. Tan. *Deep Entity Matching with Pre-Trained Language Models* (Ditto). PVLDB 14(1), 2020. [arXiv:2004.00584](https://arxiv.org/abs/2004.00584) |

We re-implement Ditto in PyTorch and train it exactly as WDC Products configured it (RoBERTa-base, data augmentation with the *delete* operator / MixDA, batch 64, learning rate 5e-5 with warm-up, best checkpoint by validation F1, mean of 3 runs), then check the Ditto results of WDC Products Table 3 against a faithfulness rule fixed **before** training.

## Main result: all three published results are reproduced

WDC Products, 80% corner cases, medium development set. F1 (%), 3 seeds (13, 42, 2026).

| Test set | Published (Table 3) | Ours: mean ± std | 95% bootstrap CI | Δ | Verdict |
|---|---|---|---|---|---|
| 0% unseen products | 74.07 | 71.79 ± 1.54 | [68.98, 74.43] | −2.28 | REPRODUCED |
| 50% unseen products | 72.78 | 72.11 ± 0.59 | [69.26, 74.70] | −0.67 | REPRODUCED |
| 100% unseen products | 69.49 | 69.11 ± 0.87 | [66.29, 71.78] | −0.38 | REPRODUCED |

Pre-registered rule: a test set is *reproduced* if the mean F1 is within ±3.0 points of the published value **or** the published value lies inside our 95% CI. Both conditions hold for all three test sets. Source: [`results/metrics/wdc80cc_medium_reproduction_verdict.csv`](results/metrics/wdc80cc_medium_reproduction_verdict.csv).

Further findings:

- On unseen products Ditto loses only 2.7 F1 points, and the loss comes from precision (68.36 → 61.59) while recall stays stable (75.60 → 78.73).
- Similarity baselines (TF-IDF, zero-shot Sentence-BERT) reach only 31–39 F1, with a false-positive rate of 27–48%.
- A word co-occurrence SVM drops from 52.0 F1 on seen to 30.5 F1 on unseen products.

Details: [`wdc80cc_medium_ditto_detail.csv`](results/metrics/wdc80cc_medium_ditto_detail.csv), [`wdc80cc_medium_baselines_summary.csv`](results/metrics/wdc80cc_medium_baselines_summary.csv), learning curves in [`results/plots/`](results/plots/).

### Deviations and assumptions (see `research/experiment_protocol.md`)

- **D1:** 20 instead of 50 epochs, because of the submission deadline. Validation F1 is flat after about epoch 10, and the best epochs were 17, 18 and 15.
- **Re-implementation:** Ditto was implemented from the papers, not run from the official repository. Details that neither paper states are listed as assumptions A1–A8 (e.g. max length 256, all five attributes serialised, warm-up ratio 0.05).
- The attribute-aware extension (AttrDK) and the ablations are implemented in notebook 04 (`X-col`, `X-col-none`, `A-noDA`, `A-title-only`) but were **not run** before the deadline.

## Repository layout

```
notebooks/
  01_dataset_audit.ipynb       download WDC Products from the official site, audit schema / splits / leakage
  02_preprocessing.ipynb       select 80% corner cases + medium, leakage checks, attribute extraction (gate G1)
  03_baseline_models.ipynb     baselines B1–B4 (word co-occurrence SVM, TF-IDF LR, char TF-IDF, SBERT)
  04_ditto_reproduction.ipynb  Ditto training (3 seeds), evaluation, reproduction verdict, learning curves
src/
  data/        wdc.py (loading, serialisation), attributes.py (rule-based attribute extractor)
  models/      ditto.py (Ditto re-implementation with MixDA), baselines.py
  evaluation/  metrics.py (P/R/F1/FPR/PR-AUC, threshold tuning, paired bootstrap, Recall@K)
  mining/      pools.py (candidate pools; used by the archived contrastive design)
research/      proposal, literature review, methodology, pre-registered experiment protocol + change log
results/
  metrics/     dataset_audit.json, preprocessing_summary.json, runs.jsonl, *_reproduction_verdict.csv, ...
  predictions/ test-set scores per model and seed (*.npz) - recompute every number without retraining
  plots/       learning curves, similarity histograms
checkpoints/   config.json / history.json / results.json per seed (model weights are not in git)
```

## How to reproduce (Google Colab)

1. Copy this repository to Google Drive as `My Drive/acem/`.
2. Open the notebooks from Drive with Google Colab and run them in order (*Runtime → Run all*):
   - **01**: no GPU; downloads about 90 MB of WDC Products pair files.
   - **02**: no GPU, a few minutes.
   - **03**: T4 recommended for the SBERT baseline.
   - **04**: T4 required; about 50 minutes per seed with 20 epochs. Set `EPOCHS = 50` in notebook 04 for the full published schedule. If a session is interrupted, *Run all* again: finished seeds are skipped.
3. The results are written to `results/metrics/` and `results/predictions/`.

Each notebook has a `SMOKE_TEST` mode (`ACEM_SMOKE_TEST=1`) that runs on a tiny synthetic dataset, to check the code without downloading data.

**Requirements:** Python 3.10+, PyTorch, transformers, scikit-learn, pandas, numpy, matplotlib, pyarrow; `sentence-transformers` for baseline B4.

## Data

WDC Products: https://webdatacommons.org/largescaleproductcorpus/wdc-products/. The data is **not** included in this repository. Please obtain it from the official site and cite Peeters et al. (2024) when using it.

## References

1. Y. Li, J. Li, Y. Suhara, A. Doan, W.-C. Tan. Deep Entity Matching with Pre-Trained Language Models. *PVLDB* 14(1), 2020. arXiv:2004.00584.
2. R. Peeters, R. C. Der, C. Bizer. WDC Products: A Multi-Dimensional Entity Matching Benchmark. *EDBT* 2024. arXiv:2301.09521.
3. R. Peeters, C. Bizer. Supervised Contrastive Learning for Product Matching. *WWW Companion* 2022. arXiv:2202.02098.
