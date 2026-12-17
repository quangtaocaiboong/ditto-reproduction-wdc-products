"""Metrics, threshold tuning (validation only), paired bootstrap, Recall@K (protocol §4-5)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def tune_threshold(y, s, max_candidates: int = 2000) -> float:
    """Threshold maximising F1 on VALIDATION scores. Never call this on test data."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    cand = np.unique(s)
    if len(cand) > max_candidates:
        cand = np.unique(np.quantile(s, np.linspace(0, 1, max_candidates)))
    best_t, best_f = cand[0], -1.0
    P = y.sum()
    for t in cand:
        pred = s >= t
        tp = int((pred & (y == 1)).sum())
        fp = int(pred.sum()) - tp
        f = 2 * tp / (2 * tp + fp + (P - tp)) if tp else 0.0
        if f > best_f:
            best_f, best_t = f, t
    return float(best_t)


def binary_metrics(y, s, thr: float) -> dict:
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=float)
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    both = len(np.unique(y)) == 2
    return {
        "precision": p, "recall": r, "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0, "fnr": fn / (fn + tp) if fn + tp else 0.0,
        "roc_auc": float(roc_auc_score(y, s)) if both else None,
        "pr_auc": float(average_precision_score(y, s)) if both else None,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "threshold": float(thr), "n": int(len(y)),
    }


def _metric_from_counts(tp, fp, fn, tn, metric):
    with np.errstate(divide="ignore", invalid="ignore"):
        if metric == "f1":
            return np.where(tp > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        if metric == "precision":
            return np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        if metric == "recall":
            return np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        if metric == "fpr":
            return np.where(fp + tn > 0, fp / (fp + tn), 0.0)
    raise ValueError(metric)


def bootstrap_metric(y, preds_per_seed, idx_matrix, metric):
    """Seed-averaged metric for each bootstrap resample. preds_per_seed: list of bool arrays."""
    y = np.asarray(y).astype(bool)
    yb = y[idx_matrix]
    vals = []
    for pred in preds_per_seed:
        pb = np.asarray(pred)[idx_matrix]
        tp = (pb & yb).sum(1); fp = (pb & ~yb).sum(1); fn = (~pb & yb).sum(1); tn = (~pb & ~yb).sum(1)
        vals.append(_metric_from_counts(tp, fp, fn, tn, metric))
    return np.mean(vals, axis=0)


def paired_bootstrap(y, preds_a, preds_b, metric="f1", n_boot=10000, seed=0, chunk=1000) -> dict:
    """Protocol §5: in each resample, average the metric over seeds for A and B, take A - B.
    preds_a / preds_b: lists (one per seed) of boolean predictions at the VALIDATION threshold."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    n = len(y)
    full = np.arange(n)[None, :]
    obs = float(bootstrap_metric(y, preds_a, full, metric)[0] - bootstrap_metric(y, preds_b, full, metric)[0])
    diffs = []
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - s), n))
        diffs.append(bootstrap_metric(y, preds_a, idx, metric) - bootstrap_metric(y, preds_b, idx, metric))
    d = np.concatenate(diffs)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"metric": metric, "diff": obs, "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "p_value": float(min(1.0, p)), "n_boot": n_boot}


def bootstrap_ci(y, preds_per_seed, metric="f1", n_boot=10000, seed=0, chunk=1000) -> dict:
    """95% CI of the seed-averaged metric (resampling test pairs)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    point = float(bootstrap_metric(y, preds_per_seed, np.arange(n)[None, :], metric)[0])
    vals = []
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, n, size=(min(chunk, n_boot - s), n))
        vals.append(bootstrap_metric(y, preds_per_seed, idx, metric))
    v = np.concatenate(vals)
    return {"metric": metric, "point": point, "ci95": [float(np.quantile(v, .025)), float(np.quantile(v, .975))]}


def recall_at_k(emb, clusters, ks=(1, 5, 10), chunk=2048) -> dict:
    """emb: (n, d) L2-normalised dense matrix of offers; clusters: cluster id per row.
    Queries = offers whose cluster has >= 2 offers; hit if a same-cluster offer is in the top K."""
    emb = np.asarray(emb, dtype=np.float32)
    clusters = np.asarray(clusters).astype(str)
    uniq, counts = np.unique(clusters, return_counts=True)
    multi = set(uniq[counts >= 2])
    q = np.array([i for i, c in enumerate(clusters) if c in multi])
    if len(q) == 0:
        return {f"recall@{k}": None for k in ks} | {"n_queries": 0}
    K = max(ks)
    hits = {k: 0 for k in ks}
    for s in range(0, len(q), chunk):
        qi = q[s:s + chunk]
        sims = emb[qi] @ emb.T
        sims[np.arange(len(qi)), qi] = -np.inf
        top = np.argpartition(-sims, K - 1, axis=1)[:, :K]
        order = np.take_along_axis(sims, top, 1).argsort(1)[:, ::-1]
        top = np.take_along_axis(top, order, 1)
        same = clusters[top] == clusters[qi][:, None]
        for k in ks:
            hits[k] += int(same[:, :k].any(1).sum())
    return {f"recall@{k}": hits[k] / len(q) for k in ks} | {"n_queries": int(len(q))}
