"""Hybrid retrieval: weighted reciprocal rank fusion (RRF) of two saved top-100 runs (as in P4b).

score(d) = alpha / rank_A(d) + (1 - alpha) / rank_B(d)

Usage:
    python src/hybrid.py --a bm25_exp --b dense_contriever_w1.0 --alphas 0.3,0.5,0.7
Reads OUT_DIR/<run>_test_top100.npz, writes OUT_DIR/hybrid_<a>+<b>_a<alpha>_submission.csv (+ top100 npz)
"""
import argparse
import os
from collections import defaultdict

import numpy as np

from common import OUT_DIR, set_seed, load_catalog, load_test, write_submission

set_seed(42)


def rrf(idx_a, idx_b, alpha, k=100):
    out = np.zeros((idx_a.shape[0], k), dtype=np.int64)
    sc_out = np.zeros((idx_a.shape[0], k), dtype=np.float32)
    for i in range(idx_a.shape[0]):
        s = defaultdict(float)
        for r, d in enumerate(idx_a[i], 1):
            s[d] += alpha / r
        for r, d in enumerate(idx_b[i], 1):
            s[d] += (1 - alpha) / r
        top = sorted(s.items(), key=lambda t: -t[1])[:k]
        out[i, :len(top)] = [d for d, _ in top]
        sc_out[i, :len(top)] = [v for _, v in top]
    return out, sc_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="bm25_exp")
    ap.add_argument("--b", default="dense_contriever_w1.0")
    ap.add_argument("--alphas", default="0.3,0.5,0.7")
    args = ap.parse_args()

    _, ids = load_catalog()
    ids_arr = np.array(ids)
    qids = [x["query_id"] for x in load_test()]
    A = np.load(os.path.join(OUT_DIR, f"{args.a}_test_top100.npz"))["idx"]
    B = np.load(os.path.join(OUT_DIR, f"{args.b}_test_top100.npz"))["idx"]
    for alpha in [float(a) for a in args.alphas.split(",")]:
        idx, sc = rrf(A, B, alpha)
        tag = f"hybrid_{args.a}+{args.b}_a{alpha}"
        np.savez(os.path.join(OUT_DIR, f"{tag}_test_top100.npz"), idx=idx, score=sc)
        write_submission(qids, ids_arr[idx].tolist(), os.path.join(OUT_DIR, f"{tag}_submission.csv"))


if __name__ == "__main__":
    main()
