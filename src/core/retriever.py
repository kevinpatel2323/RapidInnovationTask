"""Vector store operations."""
from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import faiss, pickle
from pathlib import Path

class VectorStore:
    """FAISS vector store."""
    def __init__(self, dimension: int = 384, index_path: Optional[Path] = None):
        self.index = faiss.IndexFlatL2(dimension)
        self.documents = []
        self.index_path = index_path or Path("vector_store.pkl")
        
    def add_documents(self, embeddings: np.ndarray, documents: List[Dict[str, Any]]):
        self.index.add(embeddings.astype('float32'))
        self.documents.extend(documents)
        
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        if self.index.ntotal == 0: return []
        d, i = self.index.search(query_embedding.reshape(1, -1).astype('float32'), k)
        return [(self.documents[idx], 1/(1+dist)) for idx, dist in zip(i[0], d[0]) if idx < len(self.documents)]
    
    def save(self):
        with open(self.index_path, 'wb') as f:
            pickle.dump({'index': faiss.serialize_index(self.index), 'documents': self.documents}, f)
        
    def load(self):
        if self.index_path.exists():
            with open(self.index_path, 'rb') as f:
                data = pickle.load(f)
                self.index = faiss.deserialize_index(data['index'])
                self.documents = data['documents']
