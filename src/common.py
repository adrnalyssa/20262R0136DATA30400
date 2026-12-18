"""Shared helpers: seeds, data loading, text building, evaluation, submission writing."""
import csv
import json
import os
import random
import re

import numpy as np

DATA_DIR = os.environ.get("DATA_DIR", "data")
OUT_DIR = os.environ.get("OUT_DIR", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- loading
def load_json(name):
    path = os.path.join(DATA_DIR, name)
    with open(path, encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        data = json.load(f)
    # accept either a list of records or a dict {id: record}
    if isinstance(data, dict):
        data = list(data.values()) if all(isinstance(v, dict) for v in data.values()) else data
    return data


def to_text(x):
    """Flatten a field that may be a string, list, dict or None into one string."""
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, (int, float)):
        return ""
    if isinstance(x, dict):
        # keep text-like fields of a review/feature dict (title, text, ...)
        return " ".join(to_text(v) for k, v in x.items() if not str(k).endswith("id"))
    if isinstance(x, (list, tuple)):
        return " ".join(to_text(v) for v in x)
    return str(x)


def find_key(record, candidates):
    for k in candidates:
        if k in record:
            return k
    raise KeyError(f"none of {candidates} in record keys {list(record.keys())}")


def load_catalog():
    cat = load_json("catalog.json")
    ids = [str(p["item_id"]) for p in cat]
    return cat, ids


def product_fields(p):
    return {
        "title": to_text(p.get("title")),
        "store": to_text(p.get("store")),
        "features": to_text(p.get("features")),
        "description": to_text(p.get("description")),
    }


def product_text(p, title_boost=2):
    f = product_fields(p)
    # repeating the title is a cheap field boost for BM25
    return " ".join([f["title"]] * title_boost + [f["store"], f["features"], f["description"]])


def instance_reviews(inst):
    """Return the list of 5 review strings of one train/test instance."""
    k = find_key(inst, ["reviews", "review_texts", "review", "texts"])
    return [r["text"] if isinstance(r, dict) else to_text(r) for r in inst[k]]


def load_train():
    data = load_json("train_gold.json")
    return data


def load_test():
    return load_json("test_queries.json")


# ---------------------------------------------------------------- eval
def recall_at_k(ranked_ids, gold_ids, k=10):
    hits = sum(1 for r, g in zip(ranked_ids, gold_ids) if g in r[:k])
    return hits / max(len(gold_ids), 1)


def split_train(train, n_val=2000, seed=42):
    """Fixed held-out split of train instances for local Recall@10."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(train))
    val = [train[i] for i in idx[:n_val]]
    tr = [train[i] for i in idx[n_val:]]
    return tr, val


# ---------------------------------------------------------------- submission
def write_submission(qids, ranked_ids, path, sample_path=None):
    """Kaggle format from the dummy baseline: query_id,item_id_1,...,item_id_10."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["query_id"] + [f"item_id_{r}" for r in range(1, 11)])
        for q, r in zip(qids, ranked_ids):
            assert len(set(r[:10])) == 10, f"need 10 distinct ids for {q}"
            w.writerow([q] + list(r[:10]))
    print(f"wrote {path} ({len(qids)} rows)")
