"""Candidate pools for negative mining (methodology §7). TRAINING offers only.

Pool T_i = top-K most similar training offers from a different cluster, by character
TF-IDF cosine on titles (static, shared by all arms). Each candidate carries its conflict
count, agree count, brand agreement and the false-negative-guard flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ..data.attributes import _rel, agree_count, attrs_from_row, conflict_count
from ..data.wdc import clean_text


def char_tfidf(texts, fit_texts=None):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
    vec.fit(fit_texts if fit_texts is not None else texts)
    return vec, vec.transform(texts)


def build_pool(offers: pd.DataFrame, k: int = 50, guard_sim: float = 0.9, guard_min_agree: int = 2,
               chunk: int = 1024) -> pd.DataFrame:
    """offers: training offers with columns id, cluster_id, title, attr_* (one row per id)."""
    offers = offers.drop_duplicates("id").reset_index(drop=True)
    titles = offers["title"].map(clean_text).str.lower().tolist()
    _, X = char_tfidf(titles)
    clusters = offers["cluster_id"].astype(str).to_numpy()
    attrs = [attrs_from_row(r) for _, r in offers.iterrows()]
    n = len(offers)
    rows = []
    for s in range(0, n, chunk):
        S = (X[s:s + chunk] @ X.T).toarray()
        for i_local, sims in enumerate(S):
            i = s + i_local
            sims[clusters == clusters[i]] = -1.0          # same cluster (incl. self) excluded
            kk = min(k, int((sims >= 0).sum()))
            if kk == 0:
                continue
            top = np.argpartition(-sims, kk - 1)[:kk]
            top = top[np.argsort(-sims[top])]
            for j in top:
                kap = conflict_count(attrs[i], attrs[j])
                agr = agree_count(attrs[i], attrs[j])
                rows.append((offers["id"].iat[i], offers["id"].iat[j], float(sims[j]), kap, agr,
                             _rel(attrs[i], attrs[j], "brand") == "agree",
                             bool(sims[j] >= guard_sim and kap == 0 and agr >= guard_min_agree)))
    return pd.DataFrame(rows, columns=["anchor", "cand", "sim", "n_conflict", "n_agree", "same_brand", "guarded"])


def pool_stats(pool: pd.DataFrame) -> dict:
    if pool.empty:
        return {"n_anchors": 0}
    ok = pool[~pool["guarded"]]
    a_cand = ok[ok["n_conflict"] >= 1]
    per_anchor_a = a_cand.groupby("anchor").size()
    return {
        "n_anchors": int(pool["anchor"].nunique()),
        "mean_pool_size": float(pool.groupby("anchor").size().mean()),
        "guarded_frac": float(pool["guarded"].mean()),
        "conflict_frac_in_pool": float((ok["n_conflict"] >= 1).mean()),
        "anchors_with_A_candidate_frac": float(per_anchor_a.reindex(pool["anchor"].unique()).fillna(0).gt(0).mean()),
        "mean_A_candidates_per_anchor": float(per_anchor_a.reindex(pool["anchor"].unique()).fillna(0).mean()),
        "same_brand_frac_of_A": float(a_cand["same_brand"].mean()) if len(a_cand) else None,
        "mean_sim_A": float(a_cand["sim"].mean()) if len(a_cand) else None,
        "mean_sim_nonA": float(ok[ok["n_conflict"] == 0]["sim"].mean()) if (ok["n_conflict"] == 0).any() else None,
    }
