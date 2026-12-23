import zlib

import numpy as np
import pandas as pd
import pytest

from src.data_loader import AmazonDataLoader


class WordEmbedder:
    """Small deterministic embedder: one dimension per word, no download needed."""

    embedding_dim = 256

    def embed_query(self, text):
        vector = np.zeros(self.embedding_dim, dtype="float32")
        for word in text.lower().split():
            vector[zlib.crc32(word.encode()) % self.embedding_dim] += 1
        return vector / (np.linalg.norm(vector) or 1)

    def embed_products(self, texts, cache_key=None):
        return np.stack([self.embed_query(text) for text in texts])

    def create_query_embedding(self, history, natural_query=None):
        return np.mean(
            [self.embed_query(text) for text in [*history, *([natural_query] if natural_query else [])]],
            axis=0,
        )


@pytest.fixture
def embedder():
    return WordEmbedder()


@pytest.fixture
def loader():
    """Users buy in one of two themes; the hidden product belongs to the same theme."""
    themes = {"camera": "camera lens photo tripod", "kitchen": "kitchen knife pan cooking"}
    metadata, reviews = [], []
    for theme, words in themes.items():
        for i in range(8):
            asin = f"{theme[0].upper()}{i}"
            metadata.append(
                {
                    "asin": asin,
                    "title": f"{theme} item {i}",
                    "description": words,
                    "price": 10.0,
                    "category": theme,
                    "brand": "x",
                }
            )
        for user in range(6):
            for step in range(4):
                reviews.append(
                    {
                        "reviewerID": f"{theme}_{user}",
                        "asin": f"{theme[0].upper()}{(user + step) % 8}",
                        "rating": 5.0,
                        "reviewText": words,
                        "summary": "good",
                        "unixReviewTime": step,
                    }
                )
    data = AmazonDataLoader("unused")
    data.reviews_df = pd.DataFrame(reviews)
    data.metadata_df = pd.DataFrame(metadata)
    return data
