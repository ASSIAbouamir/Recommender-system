# RecLM-RAG

[![CI](https://github.com/ASSIAbouamir/Recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/ASSIAbouamir/Recommender-system/actions/workflows/ci.yml)
[![Paper](https://img.shields.io/badge/paper-IEEE%20ICCSC%202026-00629B)](https://ieeexplore.ieee.org/abstract/document/11650150)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FAISS](https://img.shields.io/badge/retrieval-FAISS-green)

**Zero-shot, explainable and sustainability-aware product recommendation.** RecLM-RAG retrieves products with dense embeddings, then asks a language model to rank them and explain each choice. It needs no training.

Code for the paper **"An Adaptive Cold-Aware Recommendation System for Sparse E-Commerce Data"**, presented at **IEEE ICCSC 2026** in Fès, Morocco ([IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11650150)).

- [Why](#why)
- [How it works](#how-it-works)
- [Quick start](#quick-start)
- [Results](#results)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Citation](#citation)

## Why

Collaborative filtering powers many recommenders, but it struggles with four things: new users with no history, decisions nobody can explain, requests written in plain language, and sustainability. RecLM-RAG addresses them with retrieval and a language model instead of a trained recommender.

## How it works

```mermaid
flowchart LR
    U[Purchase history<br/>or written request] --> E[BGE-Large<br/>embedding]
    E --> F[FAISS<br/>top 100 products]
    P[(Product catalogue)] --> F
    F --> R[LLM re-ranking<br/>and explanations]
    F -. LLM off .-> T
    R --> T[Top 10 products]
    S[Sustainability score] -. optional .-> T
```

| Path | Role |
| --- | --- |
| `src/data_loader.py` | Loads Amazon reviews and product data |
| `src/embedder.py`, `src/indexer.py` | Embeddings and FAISS index |
| `src/recommender.py` | Main pipeline and LLM client |
| `src/utils.py` | Prompts, parsing, sustainability score |
| `baseline_cf.py` | Popularity and SVD baselines |
| `evaluate.py` | Offline evaluation |
| `app.py` | Gradio interface |
| `create_sample_data.py` | Artificial data to try the app |
| `docs/` | Paper draft, presentations, design discussion |

## Quick start

```bash
git clone https://github.com/ASSIAbouamir/Recommender-system.git
cd Recommender-system
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### Try it with artificial data

```bash
python create_sample_data.py
python app.py --data_path data/sample --processed_path data/sample/products_sample.parquet --index_path index/sample
```

Open `http://localhost:7860`. The first start downloads BGE-Large (over 1 GB); add `--model BAAI/bge-small-en-v1.5` for a lighter model. Retrieval works without an API key.

### Add the language model

Put the key of one provider in `.env`:

| Setting | Meaning | Default |
| --- | --- | --- |
| `LLM_PROVIDER` | `groq`, `openai` or `openrouter` | `groq` |
| `LLM_MODEL` | Model name at that provider | `openai/gpt-oss-20b` |
| `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY` | API key | none |

The paper used Llama-3.1-8B and Mixtral-8x7B. Groq no longer serves Llama-3.1-8B on its free and developer plans, so the default is the replacement it recommends. Results will differ from the paper.

### Use the real dataset

Download reviews and metadata from [Amazon Reviews 2018](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/), place them in `data/` as `reviews_Electronics.json` and `meta_Electronics.json`, then run `python app.py`.

### Use it in Python

```python
recommendations = recommender.recommend(
    natural_query="vegan leather handbags under $50",
    sustainability_mode=True,
    k=10,
)
```

### Docker

```bash
docker build -t reclm-rag .
docker run -p 7860:7860 --env-file .env -v "$(pwd)/data:/app/data" -v "$(pwd)/index:/app/index" reclm-rag
```

## Results

**These figures are the ones reported in the paper.** They cannot be reproduced from this repository alone: the LightGCN, SASRec and P5 runs and the original evaluation scripts are not included.

Amazon Reviews 2018, temporal leave-one-out, plus 10,000 users with no history for cold start:

| Method | Recall@10 | NDCG@10 | Diversity@10 | Long-tail (%) | Latency (ms) |
| --- | --- | --- | --- | --- | --- |
| Popularity | 0.189 | 0.312 | 0.21 | 4.2 | 8 |
| SVD | 0.256 | 0.378 | 0.29 | 8.7 | 12 |
| LightGCN | 0.341 | 0.456 | 0.38 | 14.3 | 45 |
| SASRec | 0.367 | 0.471 | 0.41 | 16.8 | 68 |
| P5 (few-shot) | 0.398 | 0.489 | 0.47 | 19.4 | 890 |
| **RecLM-RAG (Llama-3.1-8B)** | **0.498** | **0.562** | **0.71** | **38.4** | 1,100 |
| **RecLM-RAG (Mixtral-8x7B)** | **0.514** | **0.579** | **0.73** | **41.2** | 1,340 |

- **Against P5:** +25.1% Recall@10 and +14.9% NDCG@10 with Llama-3.1-8B.
- **Cold start:** 92.6% of the warm-start Recall@10 on Electronics (0.461 against 0.498).
- **Ablation:** without LLM re-ranking, NDCG@10 drops by 16.0%.

| Dataset | Users | Products | Sparsity |
| --- | --- | --- | --- |
| Electronics | 192,403 | 63,001 | 99.94% |
| Clothing, Shoes & Jewelry | 278,154 | 85,547 | 99.88% |

## Evaluation

`evaluate.py` compares the models available here on the same users:

```bash
python evaluate.py --category Electronics --users 1000        # retrieval only
python evaluate.py --category Electronics --users 200 --llm   # with LLM re-ranking, uses your API key
```

1. The most recent product of each user is hidden.
2. Product texts, popularity and SVD use the remaining reviews only.
3. Recall@k and NDCG@k are averaged over the same random users, with a fixed seed.

Scores are saved in `results/evaluation.json`. No score from this script is published yet.

## Limitations

- The language model accounts for most of the response time.
- The built-in sustainability score relies on keywords found in product texts. It does not verify the claims of a brand.
- Explanations are generated text and can be wrong. Recommended products always come from the retrieved list.
- The SVD baseline builds a full user-by-product table, so it needs a lot of memory on large datasets.
- Product images are not used for ranking.

## Development

```bash
pip install -r requirements-dev.txt
ruff check . && ruff format --check .
pytest
```

The tests use a small word-based embedder and a simulated language model, so they need no download and no key. `config.yaml` lists reference values and is not read by the scripts.

## Roadmap

- [ ] Publish scores obtained with `evaluate.py`
- [ ] Add the scripts of the deep learning baselines
- [ ] Use product images
- [ ] Reduce latency with caching and smaller models

## Citation

```bibtex
@inproceedings{bouamir2026reclmrag,
  title     = {An Adaptive Cold-Aware Recommendation System for Sparse E-Commerce Data},
  author    = {Bouamir, Assia and Souley Hadiza, Assoumana and Afoudi, Yassine},
  booktitle = {IEEE International Conference on Circuit, Systems and Communication (ICCSC)},
  year      = {2026},
  url       = {https://ieeexplore.ieee.org/abstract/document/11650150}
}
```

## Authors and acknowledgements

**Assia Bouamir**, **Assoumana Souley Hadiza** and **Yassine Afoudi**, Laboratory of Computer Science and Smart Systems (LISI), Faculty of Sciences Semlalia, Cadi Ayyad University, Marrakech, Morocco.

Built with the Amazon Reviews dataset (Julian McAuley), BGE embeddings (BAAI), FAISS (Meta AI) and Gradio.

No license has been chosen yet, so all rights are reserved for now.
