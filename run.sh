#!/bin/bash
# Reproduces the best Kaggle submission (hybrid of BM25 + fine-tuned contriever, alpha 0.3).
# Run from the repository root with the four data files in ./data
set -e
export HF_HOME=${HF_HOME:-$HOME/SageMaker/hf}

# 1. BM25 over product metadata expanded with the training reviews of each product
python src/bm25.py --expand

# 2. Fine-tune contriever-msmarco with a list-wise contrastive loss (in-batch negatives)
#    (all 20,000 training instances, 3 epochs)
python src/finetune.py --base facebook/contriever-msmarco --bs 32 --full --epochs 3

# 3. Dense retrieval with the fine-tuned model (product metadata only)
python src/dense.py --model outputs/ft_contriever-msmarco_full --name ftfull --ws 0

# 4. Weighted reciprocal rank fusion: 0.3 * BM25 + 0.7 * dense
python src/hybrid.py --a bm25_exp --b dense_ftfull_w0.0 --alphas 0.3

cp "outputs/hybrid_bm25_exp+dense_ftfull_w0.0_a0.3_submission.csv" outputs/final_submission.csv
echo "Final submission: outputs/final_submission.csv"
