"""Fine-tune the bi-encoder with a list-wise (contrastive, in-batch negative) objective.

For each training instance:
    q   = mean of the 5 individual review embeddings (same as dense.py at inference)
    d+  = embedding of its product's metadata
Loss 1 (review group -> product): softmax over [d+, other products in the batch]   (list-wise LTR loss)
Loss 2 (review group -> review group, optional): split the 5 reviews into 3 + 2 and treat the two halves
        as a positive pair. This trains the "training review" channel used by dense.py (--ws).

Usage:
    python src/finetune.py --base facebook/contriever-msmarco          # train on 18k, check val each epoch
    python src/finetune.py --base facebook/contriever-msmarco --full   # final model on all 20k
Output: OUT_DIR/ft_<name>/ (a SentenceTransformer folder, pass it to dense.py --model)
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import (OUT_DIR, set_seed, load_catalog, load_train, product_fields,
                    instance_reviews, split_train, recall_at_k)

set_seed(42)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def product_doc(p):
    f = product_fields(p)
    return f"{f['title']}. {f['store']}. {f['features']} {f['description']}"


def embed(model, texts, max_len):
    model.max_seq_length = max_len
    feats = model.tokenize(texts)
    feats = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in feats.items()}
    return F.normalize(model(feats)["sentence_embedding"], dim=-1)


def group_mean(e, n):
    return F.normalize(e.view(-1, n, e.shape[-1]).mean(1), dim=-1)


@torch.no_grad()
def evaluate(model, val, catalog, ids, args):
    model.eval()
    with torch.autocast(DEV, dtype=torch.bfloat16):
        meta = torch.cat([embed(model, [product_doc(p) for p in catalog[s:s + 512]], args.doc_len).float()
                          for s in range(0, len(catalog), 512)])
        qs = []
        for s in range(0, len(val), 64):
            chunk = val[s:s + 64]
            e = embed(model, [r for x in chunk for r in instance_reviews(x)], args.rev_len).float()
            qs.append(group_mean(e, 5))
        q = torch.cat(qs)
    top = (q @ meta.T).topk(100, dim=1).indices.cpu().numpy()
    ranked = np.array(ids)[top].tolist()
    gold = [x["item_id"] for x in val]
    model.train()
    return recall_at_k(ranked, gold, 10), recall_at_k(ranked, gold, 100)


def main():
    from sentence_transformers import SentenceTransformer
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="facebook/contriever-msmarco")
    ap.add_argument("--name", default=None)
    ap.add_argument("--full", action="store_true", help="train on all 20k (no held-out check)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--scale", type=float, default=20.0, help="1 / temperature")
    ap.add_argument("--rr_weight", type=float, default=0.5, help="weight of the review-review loss (0 = off)")
    ap.add_argument("--doc_len", type=int, default=256)
    ap.add_argument("--rev_len", type=int, default=128)
    args = ap.parse_args()
    name = args.name or os.path.basename(args.base.rstrip("/")) + ("_full" if args.full else "")
    out = os.path.join(OUT_DIR, f"ft_{name}")

    model = SentenceTransformer(args.base, device=DEV)
    model.train()
    catalog, ids = load_catalog()
    by_id = {pid: p for pid, p in zip(ids, catalog)}
    train = load_train()
    tr, val = (train, []) if args.full else split_train(train)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(tr) / args.bs)
    warm = int(0.1 * steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(warm, 1)) * max(0.0, (steps - s) / max(steps - warm, 1)))
    rng = random.Random(42)
    labels = torch.arange(args.bs, device=DEV)

    if val:
        print("before training: val Recall@10 = %.4f  Recall@100 = %.4f" % evaluate(model, val, catalog, ids, args))
    step, t0 = 0, time.time()
    for ep in range(args.epochs):
        order = list(range(len(tr)))
        rng.shuffle(order)
        for s in range(0, len(order) - args.bs + 1, args.bs):          # drop last partial batch
            batch = [tr[i] for i in order[s:s + args.bs]]
            revs = []
            for x in batch:
                r = instance_reviews(x)[:5]
                rng.shuffle(r)                                          # random 3 + 2 split
                revs.append(r)
            docs = [product_doc(by_id[x["item_id"]]) for x in batch]
            with torch.autocast(DEV, dtype=torch.bfloat16):
                re = embed(model, [t for r in revs for t in r], args.rev_len).float().view(len(batch), 5, -1)
                d = embed(model, docs, args.doc_len).float()
                q = F.normalize(re.mean(1), dim=-1)
                loss = F.cross_entropy(args.scale * q @ d.T, labels)
                if args.rr_weight > 0:
                    qa = F.normalize(re[:, :3].mean(1), dim=-1)
                    qb = F.normalize(re[:, 3:].mean(1), dim=-1)
                    loss = loss + args.rr_weight * F.cross_entropy(args.scale * qa @ qb.T, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                print(f"epoch {ep} step {step}/{steps} loss {loss.item():.4f} ({time.time() - t0:.0f}s)")
        if val:
            print(f"epoch {ep}: val Recall@10 = %.4f  Recall@100 = %.4f" % evaluate(model, val, catalog, ids, args))
        model.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
