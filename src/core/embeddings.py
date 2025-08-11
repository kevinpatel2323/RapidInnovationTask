"""Embeddings."""
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

class EmbeddingGenerator:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self._cache = {}
        
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        new = [t for t in texts if t not in self._cache]
        if new:
            for text, emb in zip(new, self.model.encode(new, show_progress_bar=False)):
                self._cache[text] = emb
        return np.array([self._cache[text] for text in texts])
    
    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]
