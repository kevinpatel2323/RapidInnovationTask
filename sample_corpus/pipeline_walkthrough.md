# RAG Pipeline Walkthrough

A typical RAG pipeline consists of several stages working in harmony to deliver accurate, grounded responses.

First, documents are ingested and preprocessed - text is extracted, cleaned, and normalized. Next, the chunking stage splits documents into manageable pieces while preserving context. These chunks are then converted to vector embeddings using models like Sentence-BERT.

The vectors are stored in a search index (FAISS, Pinecone, etc.) along with metadata. During query time, the user's question is embedded and similar chunks are retrieved. Finally, these chunks are provided as context to a language model which generates a coherent answer with citations.
