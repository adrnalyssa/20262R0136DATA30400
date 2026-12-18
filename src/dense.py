"""Dense retrieval with an off-the-shelf bi-encoder (no fine-tuning).

Each review is encoded on its own; the 5 review vectors of an instance are averaged into one query vector.
Each product gets two vectors:
    meta  = embedding of title + store + features + description
    rev   = mean embedding of that product's training reviews (only for the 20k products in train_gold)
score(q, p) = cos(q, meta_p) + w * cos(q, rev_p)

Usage:
    python src/dense.py                                    # default model, w in {0, 0.5, 1.0}
    python src/dense.py --model path/to/finetuned_model    # reuse for the fine-tuned model later
Outputs (OUT_DIR): dense_<name>_w<w>_submission.csv and _test_top100.npz for each w
"""
import argparse
import os
import time

import numpy as np
import torch

from common import (OUT_DIR, set_seed, load_catalog, load_train, load_test, product_fields,
                    instance_reviews, split_train, recall_at_k, write_submission)

set_seed(42)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def product_doc(p):
    f = product_fields(p)
    return f"{f['title']}. {f['store']}. {f['features']} {f['description']}"


def encode(model, texts, max_len, bs):
    model.max_seq_length = max_len
    e = model.encode(texts, batch_size=bs, show_progress_bar=True, convert_to_tensor=True,
                     normalize_embeddings=True)
    return e.float()


def encode_instances(model, insts, max_len, bs):
    """Return (n_inst, 5, d) review embeddings."""
    flat = [r for x in insts for r in instance_reviews(x)]
    e = encode(model, flat, max_len, bs)
    return e.view(len(insts), -1, e.shape[-1])


def instance_query(rev_emb):
    q = rev_emb.mean(1)
    return torch.nn.functional.normalize(q, dim=-1)


def topk_scores(q, meta, rev=None, w=0.0, k=100, exclude=None, bs=1024):
    idx_all, sc_all = [], []
    for s in range(0, q.shape[0], bs):
        sc = q[s:s + bs] @ meta.T
        if rev is not None and w > 0:
            sc = sc + w * (q[s:s + bs] @ rev.T)
        if exclude is not None:
            sc[:, exclude] = -1e9
        v, i = sc.topk(k, dim=1)
        idx_all.append(i.cpu()); sc_all.append(v.cpu())
    return torch.cat(idx_all).numpy(), torch.cat(sc_all).numpy()


def product_review_matrix(ids, insts, inst_rev_emb, d):
    """Mean training-review embedding per product (zeros for products without training reviews)."""
    pos = {pid: i for i, pid in enumerate(ids)}
    rev = torch.zeros(len(ids), d, device=inst_rev_emb.device)
    rows = torch.tensor([pos[str(x["item_id"])] for x in insts], device=inst_rev_emb.device)
    rev.index_add_(0, rows, inst_rev_emb.mean(1))
    return torch.nn.functional.normalize(rev, dim=-1)       # zero rows stay zero


def main():
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/msmarco-distilbert-cos-v5")
    ap.add_argument("--name", default=None, help="short tag for output files")
    ap.add_argument("--ws", default="0,1.0,2.0,3.0", help="weights for the training-review channel")
    ap.add_argument("--doc_len", type=int, default=256)
    ap.add_argument("--rev_len", type=int, default=128)
    ap.add_argument("--bs", type=int, default=256)
    args = ap.parse_args()
    name = args.name or os.path.basename(args.model.rstrip("/"))
    ws = [float(w) for w in args.ws.split(",")]

    model = SentenceTransformer(args.model, device=DEV)
    if DEV == "cuda":
        model.half()

    catalog, ids = load_catalog()
    ids_arr = np.array(ids)
    train, test = load_train(), load_test()
    tr, val = split_train(train)

    t0 = time.time()
    cache = os.path.join(OUT_DIR, f"emb_{name}.pt")
    if os.path.exists(cache):
        E = torch.load(cache, map_location=DEV)
    else:
        E = {
            "meta": encode(model, [product_doc(p) for p in catalog], args.doc_len, args.bs),
            "train": encode_instances(model, train, args.rev_len, args.bs),
            "test": encode_instances(model, test, args.rev_len, args.bs),
        }
        torch.save(E, cache)
    print(f"embeddings ready ({time.time() - t0:.0f}s)")
    d = E["meta"].shape[1]

    # ---- local check on held-out train instances (unseen products, so meta channel only)
    pos = {x["query_id"]: i for i, x in enumerate(train)}
    val_rows = torch.tensor([pos[x["query_id"]] for x in val], device=DEV)
    vi, _ = topk_scores(instance_query(E["train"][val_rows]), E["meta"])
    gold = [x["item_id"] for x in val]
    print(f"[dense {name}] val Recall@10 = {recall_at_k(ids_arr[vi].tolist(), gold, 10):.4f}  "
          f"Recall@100 = {recall_at_k(ids_arr[vi].tolist(), gold, 100):.4f}")

    # ---- test submissions for each weight of the training-review channel
    rev = product_review_matrix(ids, train, E["train"], d)
    q_test = instance_query(E["test"])
    qids = [x["query_id"] for x in test]
    for w in ws:
        ti, ts = topk_scores(q_test, E["meta"], rev, w)
        tag = f"dense_{name}_w{w}"
        np.savez(os.path.join(OUT_DIR, f"{tag}_test_top100.npz"), idx=ti, score=ts)
        write_submission(qids, ids_arr[ti].tolist(), os.path.join(OUT_DIR, f"{tag}_submission.csv"))


if __name__ == "__main__":
    main()
