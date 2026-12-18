"""BM25 baseline: the 5 reviews of an instance form one query, the catalog metadata is the corpus.

Usage:
    python bm25.py                 # local Recall@10 on held-out train + test submission
    python bm25.py --expand        # also append training reviews to their product's document
Outputs (in OUT_DIR):
    bm25_val_top100.npz, bm25_test_top100.npz   candidate ids + scores for later reranking
    bm25_submission.csv
"""
import argparse
import os
import time

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

from common import (OUT_DIR, DATA_DIR, set_seed, load_catalog, load_train, load_test,
                    product_text, instance_reviews, split_train, recall_at_k,
                    write_submission, find_key)

set_seed(42)


class SparseBM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-z0-9][a-z0-9]+\b",
                                   stop_words=list(ENGLISH_STOP_WORDS), dtype=np.float32)

    def fit(self, docs):
        tf = self.vec.fit_transform(docs).tocsr()            # (n_docs, V)
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(1)).ravel()
        avgdl = dl.mean()
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        # BM25 term weight for every nonzero (doc, term)
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        t = tf.data
        norm = self.k1 * (1 - self.b + self.b * dl[rows] / avgdl)
        tf.data = idf[tf.indices] * t * (self.k1 + 1) / (t + norm)
        self.W = tf.T.tocsr()                                # (V, n_docs)
        return self

    def search(self, queries, topk=100, batch=512, exclude=None):
        all_idx, all_sc = [], []
        for s in range(0, len(queries), batch):
            q = self.vec.transform(queries[s:s + batch])
            q.data = np.log1p(q.data)                        # dampen words repeated across reviews
            sc = (q @ self.W).toarray()                      # (batch, n_docs)
            if exclude is not None:
                sc[:, exclude] = -1e9                        # drop products already used in training
            idx = np.argpartition(-sc, topk, axis=1)[:, :topk]
            part = np.take_along_axis(sc, idx, 1)
            order = np.argsort(-part, axis=1)
            all_idx.append(np.take_along_axis(idx, order, 1))
            all_sc.append(np.take_along_axis(part, order, 1))
        return np.vstack(all_idx), np.vstack(all_sc)


def build_docs(catalog, ids, extra_reviews=None):
    docs = [product_text(p) for p in catalog]
    if extra_reviews:
        pos = {pid: i for i, pid in enumerate(ids)}
        for pid, texts in extra_reviews.items():
            if pid in pos:
                docs[pos[pid]] += " " + " ".join(texts)
    return docs


def reviews_by_product(instances):
    out = {}
    for inst in instances:
        pid = str(inst[find_key(inst, ["item_id", "product_id"])])
        out.setdefault(pid, []).extend(instance_reviews(inst))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expand", action="store_true", help="append training reviews to product docs")
    ap.add_argument("--exclude_train", action="store_true",
                    help="remove products that appear in train_gold from the candidates")
    ap.add_argument("--k1", type=float, default=1.2)
    ap.add_argument("--b", type=float, default=0.75)
    args = ap.parse_args()
    tag = "bm25_exp" if args.expand else "bm25"
    if args.exclude_train:
        tag += "_excl"

    catalog, ids = load_catalog()
    ids_arr = np.array(ids)
    train = load_train()
    tr, val = split_train(train)
    gold_key = find_key(train[0], ["item_id", "product_id"])

    # ---- local validation (only reviews from the train part may expand docs)
    t0 = time.time()
    bm = SparseBM25(args.k1, args.b).fit(build_docs(catalog, ids, reviews_by_product(tr) if args.expand else None))
    vq = [" ".join(instance_reviews(x)) for x in val]
    pos = {pid: i for i, pid in enumerate(ids)}
    tr_mask = np.array([pos[str(x[gold_key])] for x in tr]) if args.exclude_train else None
    vi, vs = bm.search(vq, exclude=tr_mask)
    vr = ids_arr[vi].tolist()
    gold = [str(x[gold_key]) for x in val]
    print(f"[{tag}] val Recall@10 = {recall_at_k(vr, gold, 10):.4f}  "
          f"Recall@100 = {recall_at_k(vr, gold, 100):.4f}  ({time.time() - t0:.0f}s)")
    np.savez(os.path.join(OUT_DIR, f"{tag}_val_top100.npz"), idx=vi, score=vs)

    # ---- test: refit with all training reviews if expanding
    if args.expand:
        bm = SparseBM25(args.k1, args.b).fit(build_docs(catalog, ids, reviews_by_product(train)))
    test = load_test()
    qid_key = find_key(test[0], ["query_id", "qid", "id"])
    all_mask = np.array([pos[str(x[gold_key])] for x in train]) if args.exclude_train else None
    ti, ts = bm.search([" ".join(instance_reviews(x)) for x in test], exclude=all_mask)
    np.savez(os.path.join(OUT_DIR, f"{tag}_test_top100.npz"), idx=ti, score=ts)
    write_submission([x[qid_key] for x in test], ids_arr[ti].tolist(),
                     os.path.join(OUT_DIR, f"{tag}_submission.csv"))


if __name__ == "__main__":
    main()
