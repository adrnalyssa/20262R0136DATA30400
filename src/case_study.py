"""Find success and failure examples for the report's case study (held-out split, labels known).

Uses saved results only (no GPU needed):
    outputs/emb_ft.pt                   embeddings from the 18k fine-tuned model (never saw the held-out split)
    outputs/bm25_exp_val_top100.npz     BM25 + training reviews on the held-out split
Writes outputs/case_study.txt with reviews, the correct product and the top-3 predictions.
Read it yourself: review text must not be sent to external LLM services.
"""
import os

import numpy as np
import torch

from common import (OUT_DIR, set_seed, load_catalog, load_train, split_train,
                    instance_reviews, product_fields)
from hybrid import rrf

set_seed(42)
N_EACH = 4


def rank_of(row, gold):
    hits = np.where(row == gold)[0]
    return int(hits[0]) + 1 if len(hits) else None


def short(t, n=300):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n] + " ..."


def main():
    catalog, ids = load_catalog()
    pos = {pid: i for i, pid in enumerate(ids)}
    train = load_train()
    _, val = split_train(train)

    E = torch.load(os.path.join(OUT_DIR, "emb_ft.pt"), map_location="cpu")
    row_of = {x["query_id"]: i for i, x in enumerate(train)}
    rows = torch.tensor([row_of[x["query_id"]] for x in val])
    q = torch.nn.functional.normalize(E["train"][rows].mean(1), dim=-1)
    dense = (q @ E["meta"].T).topk(100, dim=1).indices.numpy()
    bm25 = np.load(os.path.join(OUT_DIR, "bm25_exp_val_top100.npz"))["idx"]
    hyb, _ = rrf(bm25, dense, 0.3)

    gold = np.array([pos[x["item_id"]] for x in val])
    r_h = [rank_of(hyb[i], gold[i]) for i in range(len(val))]
    r_b = [rank_of(bm25[i], gold[i]) for i in range(len(val))]
    r_d = [rank_of(dense[i], gold[i]) for i in range(len(val))]
    print("held-out hybrid Recall@10 = %.4f" % np.mean([r is not None and r <= 10 for r in r_h]))

    succ = [i for i in range(len(val)) if r_h[i] == 1 and (r_b[i] is None or r_b[i] > 10)]   # fusion rescued BM25
    succ += [i for i in range(len(val)) if r_h[i] == 1 and i not in succ]
    fail = [i for i in range(len(val)) if r_h[i] is None or r_h[i] > 10]

    def title(j):
        f = product_fields(catalog[j])
        return f"{short(f['title'], 150)}  | store: {f['store']}"

    with open(os.path.join(OUT_DIR, "case_study.txt"), "w", encoding="utf-8") as out:
        for label, group in [("SUCCESS", succ[:N_EACH]), ("FAILURE", fail[:N_EACH])]:
            for i in group:
                x = val[i]
                out.write("=" * 100 + "\n")
                out.write(f"{label}  query_id={x['query_id']}  category={x.get('category_path', '')}\n")
                out.write(f"rank of correct product: hybrid={r_h[i]}  bm25={r_b[i]}  dense={r_d[i]}  (None = not in top 100)\n\n")
                for k, r in enumerate(instance_reviews(x), 1):
                    out.write(f"  review {k}: {short(r)}\n")
                out.write(f"\n  CORRECT : {title(gold[i])}\n")
                for k in range(3):
                    mark = " <-- correct" if hyb[i][k] == gold[i] else ""
                    out.write(f"  pred {k + 1}  : {title(hyb[i][k])}{mark}\n")
                out.write("\n")
    print(f"wrote {os.path.join(OUT_DIR, 'case_study.txt')}  ({min(N_EACH, len(succ))} successes, {min(N_EACH, len(fail))} failures)")


if __name__ == "__main__":
    main()
