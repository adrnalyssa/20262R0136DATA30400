# DATA304 Final Project: Which Product Are These Reviews About?

Given five reviews of one product, retrieve the top 10 candidate products from a 50,000-item catalog.
Metric: Recall@10.

## Setup
Tested on an AWS SageMaker notebook (1x NVIDIA L4 24GB).

```bash
pip install -r requirements.txt
```

Put the provided files in `data/`:
```
data/catalog.json
data/train_gold.json
data/test_queries.json
data/category_taxonomy.txt
```

## Reproduce the final submission
```bash
bash run.sh
```
This writes `outputs/final_submission.csv`. Total time is about 30 minutes on one L4 GPU.
Random seeds are fixed to 42 for Python, NumPy and PyTorch.

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 1 | `src/bm25.py --expand` | BM25 (k1=1.2, b=0.75). Query = the 5 reviews joined. Each product document = title (x2) + store + features + description, plus the reviews of that product in `train_gold.json`. |
| 2 | `src/finetune.py` | Fine-tunes `facebook/contriever-msmarco` (MS MARCO only, no Amazon data). Query vector = mean of the 5 review embeddings. List-wise softmax loss over in-batch negatives (review group to product), plus an auxiliary review-group to review-group loss. Final model: all 20,000 training instances, 3 epochs, batch 32, lr 2e-5 (the 2-epoch run on 18,000 instances with 2,000 held out was used for validation). |
| 3 | `src/dense.py` | Encodes catalog and test reviews with the fine-tuned model and retrieves the top 100 by cosine similarity. |
| 4 | `src/hybrid.py` | Weighted reciprocal rank fusion of BM25 and dense top-100 lists, alpha = 0.3 for BM25. |

## Other scripts / options used in the report
- `python src/bm25.py` plain BM25, `--exclude_train` drops training products from the candidates
- `python src/dense.py --model <model> --ws 0,1,2,3` dense retrieval with an extra training-review channel
- `python src/hybrid.py --a <run> --b <run> --alphas ...` fusion of any two saved runs

## LLM usage
The pipeline makes no external LLM API calls, and no review text was sent to any external LLM service.

## Results (Kaggle public leaderboard, Recall@10)
| Method | Recall@10 |
|---|---|
| BM25 (metadata) | 0.443 |
| BM25 + training reviews | 0.487 |
| Dense, contriever-msmarco (no fine-tuning) | 0.393 |
| Fine-tuned contriever (all data, 3 epochs) | 0.619 |
| **Hybrid RRF, BM25 + fine-tuned (alpha 0.3), final** | **0.678** |

## Analysis scripts
- `python src/case_study.py` picks success and failure examples from the held-out split (needs `outputs/emb_ft.pt` from `python src/dense.py --model outputs/ft_contriever-msmarco --name ft` and `outputs/bm25_exp_val_top100.npz` from `python src/bm25.py --expand`)
- `cd docs && python make_figure.py` draws the framework figure (`docs/framework.png`)
