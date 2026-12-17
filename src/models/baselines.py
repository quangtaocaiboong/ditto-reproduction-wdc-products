"""Non-neural and zero-shot baselines (protocol §2: B1-B4).

All models expose  fit(train_pairs, offers_text)  and  score(pairs, offers_text) -> np.ndarray,
where offers_text maps offer id -> text. Higher score = more likely MATCH. Thresholds are tuned
on validation outside these classes.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


def _texts(pairs, offers_text):
    return ([offers_text[i] for i in pairs["id_left"]], [offers_text[i] for i in pairs["id_right"]])


def _rowwise_cos(A, B):
    num = np.asarray(A.multiply(B).sum(1)).ravel()
    na = np.sqrt(np.asarray(A.multiply(A).sum(1)).ravel())
    nb = np.sqrt(np.asarray(B.multiply(B).sum(1)).ravel())
    return np.divide(num, na * nb, out=np.zeros_like(num, dtype=float), where=(na * nb) > 0)


class WordCooc:
    """B1. Binary word co-occurrence (word present in BOTH offers) + LinearSVM, as in WDC Products."""
    name = "B1_wordcooc_svm"

    def __init__(self, C=1.0, seed=42):
        self.vec = CountVectorizer(binary=True, lowercase=True, token_pattern=r"(?u)\b\w+\b")
        self.clf = LinearSVC(C=C, random_state=seed, max_iter=20000)

    def _X(self, pairs, offers_text):
        l, r = _texts(pairs, offers_text)
        return self.vec.transform(l).multiply(self.vec.transform(r)).tocsr()

    def fit(self, pairs, offers_text):
        l, r = _texts(pairs, offers_text)
        self.vec.fit(l + r)
        self.clf.fit(self._X(pairs, offers_text), pairs["label"].to_numpy())
        return self

    def score(self, pairs, offers_text):
        return self.clf.decision_function(self._X(pairs, offers_text))


class TfidfLR:
    """B2. Similarity features (word/char TF-IDF cosine, token Jaccard, length ratio) + LR."""
    name = "B2_tfidf_lr"

    def __init__(self, C=1.0, seed=42):
        self.w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed))

    def _feats(self, pairs, offers_text):
        l, r = _texts(pairs, offers_text)
        f = [_rowwise_cos(self.w.transform(l), self.w.transform(r)),
             _rowwise_cos(self.c.transform(l), self.c.transform(r))]
        jac, lr = [], []
        for a, b in zip(l, r):
            sa, sb = set(a.lower().split()), set(b.lower().split())
            jac.append(len(sa & sb) / len(sa | sb) if sa | sb else 0.0)
            lr.append(min(len(a), len(b)) / max(len(a), len(b), 1))
        return np.column_stack(f + [np.array(jac), np.array(lr)])

    def fit(self, pairs, offers_text):
        l, r = _texts(pairs, offers_text)
        self.w.fit(l + r); self.c.fit(l + r)
        self.clf.fit(self._feats(pairs, offers_text), pairs["label"].to_numpy())
        return self

    def score(self, pairs, offers_text):
        return self.clf.predict_proba(self._feats(pairs, offers_text))[:, 1]


class CharCosine:
    """B3. Unsupervised: character TF-IDF cosine (vectoriser fitted on training texts)."""
    name = "B3_char_cosine"

    def __init__(self):
        self.c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)

    def fit(self, pairs, offers_text):
        l, r = _texts(pairs, offers_text)
        self.c.fit(l + r)
        return self

    def score(self, pairs, offers_text):
        l, r = _texts(pairs, offers_text)
        return _rowwise_cos(self.c.transform(l), self.c.transform(r))

    def embed(self, texts):
        X = self.c.transform(texts)
        n = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); n[n == 0] = 1
        return sparse.diags(1 / n) @ X


class SBERTCosine:
    """B4. Zero-shot Sentence-BERT cosine. `encoder` = callable(list[str]) -> normalised array;
    by default a sentence-transformers model is loaded."""
    name = "B4_sbert_cosine"

    def __init__(self, model_name="sentence-transformers/all-mpnet-base-v2", encoder=None, batch_size=128):
        self.model_name, self.batch_size, self._enc = model_name, batch_size, encoder
        self.cache = {}

    def _encoder(self):
        if self._enc is None:
            from sentence_transformers import SentenceTransformer
            m = SentenceTransformer(self.model_name)
            self._enc = lambda texts: m.encode(texts, batch_size=self.batch_size, convert_to_numpy=True,
                                               normalize_embeddings=True, show_progress_bar=False)
        return self._enc

    def embed_ids(self, ids, offers_text):
        missing = [i for i in dict.fromkeys(ids) if i not in self.cache]
        if missing:
            E = self._encoder()([offers_text[i] for i in missing])
            self.cache.update(zip(missing, E))
        return np.stack([self.cache[i] for i in ids])

    def fit(self, pairs, offers_text):
        return self

    def score(self, pairs, offers_text):
        L = self.embed_ids(list(pairs["id_left"]), offers_text)
        R = self.embed_ids(list(pairs["id_right"]), offers_text)
        return (L * R).sum(1)
