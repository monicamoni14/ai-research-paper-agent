from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "all-MiniLM-L6-v2"


def load_embedding_model():
    model = SentenceTransformer(MODEL_NAME)
    return model


def generate_embeddings(chunks, model):

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be provided as a list.")

    if not all(isinstance(chunk, str) for chunk in chunks):
        raise TypeError("Every chunk must be a string.")

    if not chunks:
        return np.empty((0, 384), dtype=np.float32)

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count does not match chunk count.")

    if embeddings.shape[1] != 384:
        raise ValueError("Unexpected embedding dimensions.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain invalid numerical values.")

    return embeddings