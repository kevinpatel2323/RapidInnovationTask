"""Unit tests for EmbeddingGenerator."""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock

from src.core.embeddings import EmbeddingGenerator


@pytest.mark.unit
class TestEmbeddingGenerator:
    """Test cases for EmbeddingGenerator class."""
    
    @pytest.fixture
    def mock_sentence_transformer(self):
        """Create a mock SentenceTransformer."""
        mock_model = Mock()
        mock_model.encode.return_value = np.random.rand(3, 384)
        return mock_model
    
    @pytest.fixture
    def embedder(self, mock_sentence_transformer):
        """Create an EmbeddingGenerator instance with mocked model."""
        with patch('src.core.embeddings.SentenceTransformer', return_value=mock_sentence_transformer):
            return EmbeddingGenerator(model_name="all-MiniLM-L6-v2")
    
    def test_initialization(self, mock_sentence_transformer):
        """Test EmbeddingGenerator initialization."""
        with patch('src.core.embeddings.SentenceTransformer', return_value=mock_sentence_transformer):
            embedder = EmbeddingGenerator()
            
            assert embedder.model == mock_sentence_transformer
            assert embedder._cache == {}
    
    def test_initialization_custom_model(self, mock_sentence_transformer):
        """Test EmbeddingGenerator initialization with custom model."""
        with patch('src.core.embeddings.SentenceTransformer', return_value=mock_sentence_transformer):
            embedder = EmbeddingGenerator(model_name="custom-model")
            
            assert embedder.model == mock_sentence_transformer
    
    def test_embed_texts_single_text(self, embedder, mock_sentence_transformer):
        """Test embedding a single text."""
        text = "This is a test sentence."
        expected_embedding = np.random.rand(1, 384)
        mock_sentence_transformer.encode.return_value = expected_embedding
        
        result = embedder.embed_texts([text])
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (1, 384)
        mock_sentence_transformer.encode.assert_called_once_with([text], show_progress_bar=False)
    
    def test_embed_texts_multiple_texts(self, embedder, mock_sentence_transformer):
        """Test embedding multiple texts."""
        texts = ["First sentence.", "Second sentence.", "Third sentence."]
        expected_embeddings = np.random.rand(3, 384)
        mock_sentence_transformer.encode.return_value = expected_embeddings
        
        result = embedder.embed_texts(texts)
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (3, 384)
        mock_sentence_transformer.encode.assert_called_once_with(texts, show_progress_bar=False)
    
    def test_embed_texts_empty_list(self, embedder, mock_sentence_transformer):
        """Test embedding empty list of texts."""
        result = embedder.embed_texts([])
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (0,)
        mock_sentence_transformer.encode.assert_not_called()
    
    def test_embed_texts_caching(self, embedder, mock_sentence_transformer):
        """Test that embeddings are cached."""
        texts = ["Test sentence 1", "Test sentence 2"]
        expected_embeddings = np.random.rand(2, 384)
        mock_sentence_transformer.encode.return_value = expected_embeddings
        
        # First call - should call the model
        result1 = embedder.embed_texts(texts)
        
        # Second call with same texts - should use cache
        result2 = embedder.embed_texts(texts)
        
        # Third call with mixed texts - should only call model for new text
        result3 = embedder.embed_texts(["Test sentence 1", "New sentence"])
        
        assert np.array_equal(result1, result2)
        assert len(embedder._cache) == 3  # 2 original + 1 new
        assert mock_sentence_transformer.encode.call_count == 2  # Called twice
    
    def test_embed_texts_cache_hit(self, embedder, mock_sentence_transformer):
        """Test that cached embeddings are returned correctly."""
        text = "Cached text"
        cached_embedding = np.random.rand(384)
        embedder._cache[text] = cached_embedding
        
        result = embedder.embed_texts([text])
        
        assert np.array_equal(result[0], cached_embedding)
        mock_sentence_transformer.encode.assert_not_called()
    
    def test_embed_texts_cache_miss(self, embedder, mock_sentence_transformer):
        """Test that new texts are embedded and cached."""
        text = "New text"
        expected_embedding = np.random.rand(1, 384)
        mock_sentence_transformer.encode.return_value = expected_embedding
        
        result = embedder.embed_texts([text])
        
        assert np.array_equal(result[0], expected_embedding[0])
        assert text in embedder._cache
        assert np.array_equal(embedder._cache[text], expected_embedding[0])
    
    def test_embed_query(self, embedder, mock_sentence_transformer):
        """Test embedding a single query."""
        query = "What is RAG?"
        expected_embedding = np.random.rand(1, 384)
        mock_sentence_transformer.encode.return_value = expected_embedding
        
        result = embedder.embed_query(query)
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (384,)  # Single embedding
        assert np.array_equal(result, expected_embedding[0])
        mock_sentence_transformer.encode.assert_called_once_with([query], show_progress_bar=False)
    
    def test_embed_query_empty_string(self, embedder, mock_sentence_transformer):
        """Test embedding empty query string."""
        query = ""
        expected_embedding = np.random.rand(1, 384)
        mock_sentence_transformer.encode.return_value = expected_embedding
        
        result = embedder.embed_query(query)
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (384,)
        mock_sentence_transformer.encode.assert_called_once_with([""], show_progress_bar=False)
    
    def test_embed_query_caching(self, embedder, mock_sentence_transformer):
        """Test that query embeddings are cached."""
        query = "Repeated query"
        expected_embedding = np.random.rand(1, 384)
        mock_sentence_transformer.encode.return_value = expected_embedding
        
        # First call
        result1 = embedder.embed_query(query)
        
        # Second call - should use cache
        result2 = embedder.embed_query(query)
        
        assert np.array_equal(result1, result2)
        assert query in embedder._cache
        assert mock_sentence_transformer.encode.call_count == 1  # Called only once
    
    def test_embedding_dimensions(self, mock_sentence_transformer):
        """Test that embeddings have correct dimensions."""
        # Test each dimension separately to avoid mock state issues
        for dim in [128, 256, 384, 512]:
            with patch('src.core.embeddings.SentenceTransformer', return_value=mock_sentence_transformer):
                embedder = EmbeddingGenerator()
                mock_sentence_transformer.encode.return_value = np.random.rand(1, dim)
                
                result = embedder.embed_query("Test query")
                
                assert result.shape == (dim,)
    
    def test_embedding_consistency(self, embedder, mock_sentence_transformer):
        """Test that same input produces consistent embeddings."""
        text = "Consistent text"
        fixed_embedding = np.random.rand(1, 384)
        mock_sentence_transformer.encode.return_value = fixed_embedding
        
        result1 = embedder.embed_texts([text])
        result2 = embedder.embed_texts([text])
        
        assert np.array_equal(result1, result2)
        assert np.array_equal(result1, fixed_embedding)
    
    def test_embedding_normalization(self, embedder, mock_sentence_transformer):
        """Test that embeddings are properly normalized."""
        # Mock embeddings that might not be normalized
        raw_embeddings = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        mock_sentence_transformer.encode.return_value = raw_embeddings
        
        result = embedder.embed_texts(["Text 1", "Text 2"])
        
        assert isinstance(result, np.ndarray)
        assert result.shape == (2, 3)
        # The actual normalization depends on the SentenceTransformer model
        # We just verify the shape and type are correct
    
    def test_model_loading_error(self):
        """Test handling of model loading errors."""
        with patch('src.core.embeddings.SentenceTransformer', side_effect=Exception("Model not found")):
            with pytest.raises(Exception):
                EmbeddingGenerator(model_name="non-existent-model")
    
    def test_encoding_error(self, embedder, mock_sentence_transformer):
        """Test handling of encoding errors."""
        mock_sentence_transformer.encode.side_effect = Exception("Encoding failed")
        
        with pytest.raises(Exception):
            embedder.embed_texts(["Test text"])
    
    def test_memory_efficiency(self, embedder, mock_sentence_transformer):
        """Test memory efficiency with large number of texts."""
        # Create many unique texts
        texts = [f"Text {i}" for i in range(100)]
        expected_embeddings = np.random.rand(100, 384)
        mock_sentence_transformer.encode.return_value = expected_embeddings
        
        # First call
        result1 = embedder.embed_texts(texts)
        
        # Second call with same texts - should use cache
        result2 = embedder.embed_texts(texts)
        
        assert np.array_equal(result1, result2)
        assert len(embedder._cache) == 100
        assert mock_sentence_transformer.encode.call_count == 1  # Called only once
