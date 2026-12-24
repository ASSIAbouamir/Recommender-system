import json

import numpy as np
import pytest

from src.indexer import FAISSIndexer
from src.recommender import RecLM_RAG
from src.utils import create_rag_prompt, evaluate_sustainability_score, parse_llm_response


class FakeLLM:
    def __init__(self, asins):
        self.asins = asins

    def generate(self, prompt, **kwargs):
        return json.dumps({"recommendations": [{"asin": a, "explanation": f"why {a}"} for a in self.asins]})


@pytest.fixture
def build(loader, embedder):
    def _build(llm=None):
        products = loader.merge_and_preprocess(min_reviews=1)
        indexer = FAISSIndexer(embedder.embedding_dim)
        indexer.build_index(
            embedder.embed_products(products["text_for_embedding"].tolist()), products["asin"].to_numpy()
        )
        return RecLM_RAG(loader, embedder, indexer, products, llm)

    return _build


def test_query_returns_matching_products(build):
    results = build().recommend(natural_query="camera lens", k=5, use_llm_rerank=False)
    assert len(results) == 5
    assert all(item["category"] == "camera" for item in results)


def test_history_is_never_recommended_and_results_are_unique(build, loader):
    results = build().recommend(user_id="camera_0", k=50, use_llm_rerank=False)
    asins = [item["asin"] for item in results]
    assert not set(asins) & set(loader.get_user_history("camera_0")["asin"])
    assert len(asins) == len(set(asins))


def test_llm_order_and_scores_are_kept(build):
    results = build(FakeLLM(["C3", "C1"])).recommend(natural_query="camera lens", k=4)
    assert [item["asin"] for item in results[:2]] == ["C3", "C1"]
    assert results[0]["explanation"] == "why C3"
    assert all(item["score"] > 0 for item in results)


def test_llm_cannot_add_products_that_were_not_retrieved(build, loader):
    bought = loader.get_user_history("camera_0")["asin"].iloc[0]
    results = build(FakeLLM([bought, "INVENTED"])).recommend(user_id="camera_0", k=3)
    assert not {bought, "INVENTED"} & {item["asin"] for item in results}
    assert len(results) == 3


def test_without_history_or_query_popular_products_are_returned(build):
    assert len(build().recommend(k=3)) == 3


def test_search_with_k_larger_than_the_index():
    indexer = FAISSIndexer(2)
    indexer.build_index(np.eye(2, dtype="float32"), np.array(["a", "b"]))
    scores, positions = indexer.search(np.array([1.0, 0.0]), k=10)
    assert indexer.get_product_ids(positions).tolist() == ["a", "b"]
    assert len(scores) == 2


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('```json\n{"recommendations": [{"asin": "A"}]}\n```', [{"asin": "A"}]),
        ('Here: {"recommendations": []}', []),
        ("no json", []),
    ],
)
def test_parse_llm_response(text, expected):
    assert parse_llm_response(text) == expected


def test_prompt_asks_for_the_requested_number_of_products():
    assert "TOP 3 most relevant" in create_rag_prompt("", [], k=3)


def test_sustainability_words_are_not_matched_inside_other_words():
    neutral = evaluate_sustainability_score("Second recommended symbiotic cable")
    organic = evaluate_sustainability_score("Organic cotton shirt, GOTS certified")
    assert neutral["sustainability_score"] == 5.0
    assert organic["sustainability_score"] == 8.0
