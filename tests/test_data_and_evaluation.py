import pandas as pd

from create_sample_data import create_complete_sample_data
from evaluate import evaluate, leave_one_out
from src.data_loader import AmazonDataLoader


def test_sample_ratings_are_read(tmp_path):
    create_complete_sample_data(str(tmp_path), num_products=50, num_reviews=60)
    loader = AmazonDataLoader(str(tmp_path))
    assert loader.load_reviews(str(tmp_path / "reviews_sample.jsonl"))["rating"].between(1, 5).all()


def test_products_can_be_built_without_metadata(loader):
    loader._create_minimal_metadata()
    products = loader.merge_and_preprocess(min_reviews=1)
    assert {"avg_rating", "num_reviews"} <= set(products.columns)


def test_leave_one_out_hides_the_latest_product():
    reviews = pd.DataFrame(
        {
            "reviewerID": ["u", "u", "u", "single"],
            "asin": ["old", "new", "old", "x"],
            "unixReviewTime": [1, 3, 2, 1],
        }
    )
    train, hidden = leave_one_out(reviews)
    assert hidden == {"u": "new"}
    assert sorted(train["asin"]) == ["old", "x"]


def test_evaluation_compares_models_on_the_same_users(loader, embedder):
    report = evaluate(loader, embedder, k=5, n_users=100)
    assert report["users"] == 12
    assert set(report["scores"]) == {"popularity", "svd", "reclm_rag_retrieval"}
    assert all(0 <= value <= 1 for scores in report["scores"].values() for value in scores.values())
    assert report["scores"]["reclm_rag_retrieval"]["recall@5"] == 1.0
