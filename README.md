# DATA304 Final Project — Matching Reviews to Products

Given five reviews of one product, rank 10 products from a 50,000-product catalog (metric: Recall@10).

## Pipeline
1. **BM25** (own sparse implementation; k1, b tuned on a held-out split) over title + store + features + description.
2. **Dense retrieval, zero-shot**: `intfloat/e5-base-v2` (query = 5 reviews concatenated, `query:`/`passage:` prefixes).
3. **Fine-tuned bi-encoder**: E5 fine-tuned on 16,000 training instances with CachedMultipleNegativesRankingLoss
   (in-batch negatives + one BM25 hard negative per query).
4. **Category models**: TF-IDF + logistic regression predicting the taxonomy path from reviews and from product metadata.
5. **Learning-to-rank**: LightGBM LambdaRank re-ranks the union of fine-tuned-dense top-100, BM25 top-50 and
   zero-shot top-50, using retrieval scores/ranks, per-review similarity, category agreement and lexical features.
   It is trained on 4,000 held-out training instances that the bi-encoder never saw.

## Reproduce
Hardware used: AWS SageMaker AI, ml.g6.2xlarge (1x NVIDIA L4 24GB, 8 vCPU, 32 GiB RAM), kernel conda_pytorch. Total runtime ≈ 45 min (fine-tuning ≈ 21 min).
```bash
git clone https://github.com/wannuralyssa/20262R0136DATA30400.git
cd 20262R0136DATA30400
# put catalog.json, train_gold.json, test_queries.json, category_taxonomy.txt in project_release/
bash run_all.sh
```
Output: `submissions/2024320353_final.csv`. All seeds are fixed to 42 (Python, NumPy, PyTorch, training, LightGBM).

Fine-tuned model (optional, to skip training): <GOOGLE DRIVE LINK if you upload artifacts/e5_finetuned>.

## LLM usage
No external LLM API calls were made; no review text was sent to any external service.

## Files
- `2024320353_final.ipynb` — the whole pipeline (cells 1–13)
- `run_all.sh` — executes the notebook end-to-end
- `requirements.txt`
