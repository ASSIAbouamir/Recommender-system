"""Offline evaluation: temporal leave-one-out, Recall@k and NDCG@k.

For each user, the most recent product is hidden and the models must find it from the
earlier ones. Product texts, popularity and collaborative filtering use training reviews only.

    python evaluate.py --data_path data --category Electronics --users 1000
    python evaluate.py --data_path data --category Electronics --users 200 --llm

This script covers the models available in this repository. It does not include the
LightGCN, SASRec and P5 baselines of the paper.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_cf import CollaborativeFilteringRecommender, PopularityRecommender
from src.config import LLM_MODEL, LLM_PROVIDER
from src.data_loader import AmazonDataLoader
from src.indexer import FAISSIndexer
from src.recommender import LLMClient, RecLM_RAG
from src.utils import calculate_ndcg

Recommender = Callable[[str, list[str]], list[dict]]


def leave_one_out(reviews: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Hide the last product of every user who has at least two different products."""
    ordered = reviews.sort_values("unixReviewTime", kind="stable").drop_duplicates(
        ["reviewerID", "asin"], keep="last"
    )
    counts = ordered.groupby("reviewerID")["asin"].transform("size")
    last = ordered[counts >= 2].groupby("reviewerID").tail(1)
    return ordered.drop(last.index), dict(zip(last["reviewerID"], last["asin"], strict=True))


def score(
    recommend: Recommender, train: pd.DataFrame, hidden: dict[str, str], users: list[str], k: int
) -> dict[str, float]:
    """Average Recall@k and NDCG@k over the users."""
    history = train[train["reviewerID"].isin(users)].groupby("reviewerID")["asin"].apply(list)
    recalls, ndcgs = [], []
    for user in users:
        asins = [item["asin"] for item in recommend(user, history[user])][:k]
        recalls.append(float(hidden[user] in asins))
        ndcgs.append(calculate_ndcg(asins, [hidden[user]], k))
    return {f"recall@{k}": float(np.mean(recalls)), f"ndcg@{k}": float(np.mean(ndcgs))}


def evaluate(
    loader: AmazonDataLoader,
    embedder,
    k: int = 10,
    n_users: int = 1000,
    llm: LLMClient | None = None,
    seed=42,
) -> dict:
    """Evaluate every model on the same users. `loader` must hold the reviews and the metadata."""
    train, hidden = leave_one_out(loader.reviews_df)
    loader.reviews_df = train
    if (
        "avg_rating" in loader.metadata_df
    ):  # metadata built from the reviews: rebuild it without the hidden ones
        loader._create_minimal_metadata()
    products = loader.merge_and_preprocess(min_reviews=1, min_rating=0.0).reset_index(drop=True)

    rng = np.random.default_rng(seed)
    candidates = sorted(hidden)
    users = sorted(rng.choice(candidates, size=min(n_users, len(candidates)), replace=False).tolist())

    embeddings = embedder.embed_products(products["text_for_embedding"].tolist(), cache_key="evaluation")
    indexer = FAISSIndexer(embedding_dim=embeddings.shape[1])
    indexer.build_index(embeddings, products["asin"].to_numpy())
    rag = RecLM_RAG(loader, embedder, indexer, products, llm_client=llm)

    popularity = PopularityRecommender(products)
    n_components = min(50, train["reviewerID"].nunique() - 1, train["asin"].nunique() - 1)
    svd = CollaborativeFilteringRecommender(train, products, n_components=n_components)

    models: dict[str, Recommender] = {
        "popularity": lambda user, seen: popularity.recommend(k=k, exclude_asins=seen),
        "svd": lambda user, seen: svd.recommend(user, k=k),
        "reclm_rag_retrieval": lambda user, seen: rag.recommend(user_id=user, k=k, use_llm_rerank=False),
    }
    if llm:
        models["reclm_rag_llm"] = lambda user, seen: rag.recommend(user_id=user, k=k)

    return {
        "users": len(users),
        "products": len(products),
        "seed": seed,
        "llm": llm.model if llm else None,
        "scores": {name: score(model, train, hidden, users, k) for name, model in models.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data_path", default="data")
    parser.add_argument("--category", default="Electronics")
    parser.add_argument("--model", default="BAAI/bge-large-en-v1.5", help="embedding model")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--users", type=int, default=1000, help="number of users drawn at random")
    parser.add_argument("--llm", action="store_true", help="also evaluate LLM re-ranking (uses your API key)")
    parser.add_argument("--output", default="results/evaluation.json")
    args = parser.parse_args()

    from src.embedder import ProductEmbedder

    loader = AmazonDataLoader(args.data_path, category=args.category)
    loader.load_reviews()
    loader.load_metadata()
    llm = LLMClient(LLM_PROVIDER, LLM_MODEL) if args.llm else None
    if llm and llm.client is None:
        parser.error("--llm needs an API key in .env")

    report = evaluate(loader, ProductEmbedder(args.model), args.k, args.users, llm)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
