"""Integration tests for the complete RAG pipeline."""
import pytest
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import shutil
from pathlib import Path

from src.core.agent import RAGAgent
from src.core.retriever import VectorStore
from src.core.embeddings import EmbeddingGenerator


@pytest.mark.integration
class TestRAGIntegration:
    """Integration tests for the complete RAG pipeline."""
    
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for testing."""
        temp_dir = tempfile.mkdtemp()
        yield Path(temp_dir)
        shutil.rmtree(temp_dir)
    
    @pytest.fixture
    def mock_embedder(self):
        """Create a mock embedder for testing."""
        embedder = Mock()
        embedder.embed_query.return_value = np.random.rand(384)
        embedder.embed_texts.return_value = np.random.rand(3, 384)
        return embedder
    
    @pytest.fixture
    def sample_documents(self):
        """Sample documents for testing."""
        return [
            {
                "content": "Retrieval Augmented Generation (RAG) is a technique that combines information retrieval with text generation.",
                "metadata": {"source": "rag_intro.md", "chunk_index": 0}
            },
            {
                "content": "RAG systems typically use vector embeddings to find relevant documents from a knowledge base.",
                "metadata": {"source": "rag_systems.txt", "chunk_index": 0}
            },
            {
                "content": "The quality of retrieval directly impacts the quality of generated responses in RAG systems.",
                "metadata": {"source": "retrieval_quality.md", "chunk_index": 0}
            }
        ]
    
    def test_end_to_end_pipeline_without_openai(self, temp_dir, mock_embedder, sample_documents):
        """Test complete RAG pipeline without OpenAI (fallback mode)."""
        # Create vector store
        vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        
        # Add documents to vector store
        embeddings = mock_embedder.embed_texts([doc["content"] for doc in sample_documents])
        vector_store.add_documents(embeddings, sample_documents)
        
        # Create RAG agent
        agent = RAGAgent(vector_store, mock_embedder)
        agent.client = None  # Disable OpenAI
        
        # Test query
        result = agent.query("What is RAG?")
        
        # Verify results
        assert isinstance(result.answer, str)
        assert len(result.answer) > 0
        assert len(result.citations) > 0
        assert len(result.retrieved_chunks) > 0
        assert result.response_time >= 0
        assert result.token_usage == {"prompt_tokens": 0, "completion_tokens": 0}
    
    @patch('openai.OpenAI')
    def test_end_to_end_pipeline_with_openai(self, mock_openai, temp_dir, mock_embedder, sample_documents):
        """Test complete RAG pipeline with OpenAI."""
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "RAG is retrieval augmented generation."
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 25
        
        mock_client = Mock()
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client
        
        # Create vector store
        vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        
        # Add documents to vector store
        embeddings = mock_embedder.embed_texts([doc["content"] for doc in sample_documents])
        vector_store.add_documents(embeddings, sample_documents)
        
        # Create RAG agent with environment variable set
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}):
            agent = RAGAgent(vector_store, mock_embedder)
        
        # Test query
        result = agent.query("What is RAG?")
        
        # Verify results
        assert isinstance(result.answer, str)
        assert "RAG is retrieval augmented generation" in result.answer
        assert len(result.citations) >= 0
        assert len(result.retrieved_chunks) > 0
        assert result.response_time >= 0
        assert result.token_usage["prompt_tokens"] == 50
        assert result.token_usage["completion_tokens"] == 25
    
    def test_pipeline_with_empty_corpus(self, temp_dir, mock_embedder):
        """Test RAG pipeline with empty corpus."""
        # Create empty vector store
        vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        
        # Create RAG agent
        agent = RAGAgent(vector_store, mock_embedder)
        agent.client = None
        
        # Test query
        result = agent.query("What is RAG?")
        
        # Verify results
        assert "I couldn't find relevant information" in result.answer
        assert len(result.citations) == 0
        assert len(result.retrieved_chunks) == 0
        assert result.response_time >= 0
    
    def test_pipeline_persistence(self, temp_dir, mock_embedder, sample_documents):
        """Test that the vector store can be saved and loaded."""
        # Create vector store
        vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        
        # Add documents
        embeddings = mock_embedder.embed_texts([doc["content"] for doc in sample_documents])
        vector_store.add_documents(embeddings, sample_documents)
        
        # Save vector store
        vector_store.save()
        
        # Create new vector store and load
        new_vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        new_vector_store.load()
        
        # Verify data is preserved
        assert new_vector_store.index.ntotal == 3
        assert len(new_vector_store.documents) == 3
        assert new_vector_store.documents == sample_documents
        
        # Test search still works
        query_embedding = mock_embedder.embed_query("test query")
        results = new_vector_store.search(query_embedding, k=2)
        assert len(results) == 2
    
    def test_pipeline_error_handling(self, temp_dir, mock_embedder, sample_documents):
        """Test error handling in the RAG pipeline."""
        # Create vector store
        vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        
        # Add documents
        embeddings = mock_embedder.embed_texts([doc["content"] for doc in sample_documents])
        vector_store.add_documents(embeddings, sample_documents)
        
        # Create RAG agent
        agent = RAGAgent(vector_store, mock_embedder)
        agent.client = None
        
        # Test with invalid query
        result = agent.query("Hi")
        assert "Please provide a more detailed question" in result.answer
        
        # Test with empty query
        result = agent.query("")
        assert "Please provide a more detailed question" in result.answer
    
    @pytest.mark.slow
    def test_pipeline_performance(self, temp_dir, mock_embedder, sample_documents):
        """Test performance characteristics of the RAG pipeline."""
        # Create vector store
        vector_store = VectorStore(dimension=384, index_path=temp_dir / "test_index.pkl")
        
        # Add documents
        embeddings = mock_embedder.embed_texts([doc["content"] for doc in sample_documents])
        vector_store.add_documents(embeddings, sample_documents)
        
        # Create RAG agent
        agent = RAGAgent(vector_store, mock_embedder)
        agent.client = None
        
        # Test multiple queries
        queries = ["What is RAG?", "How does retrieval work?", "Explain embeddings"]
        
        for query in queries:
            result = agent.query(query)
            assert result.response_time < 1.0  # Should be fast without OpenAI
            assert len(result.answer) > 0
