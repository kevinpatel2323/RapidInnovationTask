# Improving Retrieval Quality

High-quality retrieval is essential for RAG system performance. Several factors influence retrieval effectiveness.

Embedding model selection is crucial - models like all-MiniLM-L6-v2 balance speed and quality for most use cases. Larger models may provide marginal improvements at significant computational cost.

Document preprocessing matters: clean text, consistent formatting, and metadata extraction all improve retrieval. Consider hybrid search combining dense vectors with keyword matching for best results. Regular evaluation using metrics like MRR (Mean Reciprocal Rank) and recall@k helps identify improvement opportunities.
