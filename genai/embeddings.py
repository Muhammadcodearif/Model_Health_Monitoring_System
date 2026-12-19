import numpy as np

from functools import lru_cache
from sentence_transformers import SentenceTransformer

# 1. EMBEDDING CONFIGURATION

EMBEDDING_MODEL_NAME = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

EMBEDDING_DIMENSION = 384

BATCH_SIZE = 32

DEVICE = "cpu"

# 2. LOAD EMBEDDING MODEL

@lru_cache(maxsize=1) # make reloading of function faster.
def load_embedding_model():

    print("Loading Sentence Transformer model...")

    model = SentenceTransformer(
        EMBEDDING_MODEL_NAME,
        device=DEVICE
    )

    dimension = model.get_embedding_dimension()

    if dimension != EMBEDDING_DIMENSION:

        raise ValueError(
            f"Unexpected embedding dimension: {dimension}"
        )

    print(f"Embedding model: {EMBEDDING_MODEL_NAME}")

    print(f"Embedding dimension: {dimension}")

    print(f"Execution device: {DEVICE}")

    return model

# 3. GENERATE SINGLE TEXT EMBEDDING

def generate_embedding(text):

    if not isinstance(text, str) or not text.strip():

        raise ValueError(
            "Embedding input must be non-empty text."
        )

    model = load_embedding_model()

    embedding = model.encode(
        text,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    return embedding.astype(float).tolist()

# 4. GENERATE BATCH EMBEDDINGS

def generate_batch_embeddings(texts):

    if not texts:
        return []

    if any(
        not isinstance(text, str)
        or not text.strip()
        for text in texts
    ):

        raise ValueError(
            "All embedding inputs must contain text."
        )

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > BATCH_SIZE
    )

    return embeddings.astype(float).tolist()

# 5. COSINE SIMILARITY
def cosine_similarity(vector_a, vector_b):

    a = np.asarray(
        vector_a,
        dtype=float
    )

    b = np.asarray(
        vector_b,
        dtype=float
    )

    if a.shape != b.shape:

        raise ValueError(
            "Embedding dimensions do not match."
        )

    denominator = (
        np.linalg.norm(a)
        * np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    similarity = (
        np.dot(a, b) / denominator
    )

    return float(
        np.clip(similarity, -1, 1)
    )

# 6. TEST EMBEDDING MODULE

if __name__ == "__main__":

    print("=" * 60)
    print("SENTENCE TRANSFORMER EMBEDDING TEST")
    print("=" * 60)

    text1 = (
        "Critical data drift detected in credit limit "
        "with model accuracy degradation."
    )

    text2 = (
        "Credit limit distribution changed and "
        "prediction accuracy decreased."
    )

    text3 = (
        "The weather is sunny today."
    )

    embedding1 = generate_embedding(text1)

    embedding2 = generate_embedding(text2)

    embedding3 = generate_embedding(text3)

    print(
        f"\nEmbedding dimensions: {len(embedding1)}"
    )

    print(
        f"First 10 values: {embedding1[:10]}"
    )

    print(
        "\nSimilarity between related incidents:",
        round(
            cosine_similarity(
                embedding1,
                embedding2
            ),
            4
        )
    )

    print(
        "Similarity between unrelated texts:",
        round(
            cosine_similarity(
                embedding1,
                embedding3
            ),
            4
        )
    )

    print("\nEmbedding test completed successfully.")

