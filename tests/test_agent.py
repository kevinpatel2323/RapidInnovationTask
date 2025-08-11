"""Unit tests for RAG Agent."""
import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
import os
import tempfile
import shutil

from src.core.agent import RAGAgent, QueryResult, AgentState
from src.core.retriever import VectorStore
from src.core.embeddings import EmbeddingGenerator


@pytest.mark.unit
class TestRAGAgent:
    """Test cases for RAGAgent class."""
    
    @pytest.fixture
    def mock_retriever(self):
        """Create a mock retriever."""
        retriever = Mock()
        retriever.search.return_value = [
            ({"content": "Test content 1", "metadata": {"source": "test1.txt", "chunk_index": 0}}, 0.9),
            ({"content": "Test content 2", "metadata": {"source": "test2.txt", "chunk_index": 1}}, 0.8)
        ]
        return retriever
    
    @pytest.fixture
    def mock_embedder(self):
        """Create a mock embedder."""
        embedder = Mock()
        embedder.embed_query.return_value = np.random.rand(384)
        return embedder
    
    @pytest.fixture
    def agent(self, mock_retriever, mock_embedder):
        """Create a RAG agent instance."""
        return RAGAgent(mock_retriever, mock_embedder)
    
    def test_agent_initialization(self, mock_retriever, mock_embedder):
        """Test agent initialization."""
        agent = RAGAgent(mock_retriever, mock_embedder)
        assert agent.retriever == mock_retriever
        assert agent.embedder == mock_embedder
        assert agent.client is None
    
    @patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key'})
    @patch('openai.OpenAI')
    def test_agent_initialization_with_api_key(self, mock_openai, mock_retriever, mock_embedder):
        """Test agent initialization with OpenAI API key."""
        mock_client = Mock()
        mock_openai.return_value = mock_client
        
        agent = RAGAgent(mock_retriever, mock_embedder)
        assert agent.client == mock_client
        mock_openai.assert_called_once_with(api_key='test-key')
    
    def test_validate_query_valid(self, agent):
        """Test query validation with valid input."""
        valid_queries = [
            "What is RAG?",
            "How does retrieval augmented generation work?",
            "Explain the difference between semantic and keyword search"
        ]
        
        for query in valid_queries:
            assert agent._validate_query(query) is True
    
    def test_validate_query_invalid(self, agent):
        """Test query validation with invalid input."""
        invalid_queries = [
            "",  # Empty
            "   ",  # Whitespace only
            "Hi",  # Too short
            "A"  # Single character
        ]
        
        for query in invalid_queries:
            assert agent._validate_query(query) is False
    
    def test_query_expansion(self, agent):
        """Test query expansion functionality."""
        test_cases = [
            ("what is rag", "retrieval augmented generation"),
            ("how to implement", "steps process method approach"),
            ("difference between", "compare contrast vs versus"),
            ("purpose of", "goal objective function role"),
            ("simple query", "simple query")  # No expansion
        ]
        
        for input_query, expected in test_cases:
            result = agent._expand_query(input_query)
            assert expected in result.lower()
    
    def test_query_with_invalid_input(self, agent):
        """Test query method with invalid input."""
        result = agent.query("Hi")
        
        assert isinstance(result, QueryResult)
        assert "Please provide a more detailed question" in result.answer
        assert result.citations == []
        assert result.retrieved_chunks == []
        assert result.response_time >= 0
        assert result.token_usage == {"prompt_tokens": 0, "completion_tokens": 0}
    
    def test_query_with_empty_retrieval(self, agent):
        """Test query when no relevant chunks are found."""
        agent.retriever.search.return_value = []
        
        result = agent.query("What is machine learning?")
        
        assert isinstance(result, QueryResult)
        assert "I couldn't find relevant information" in result.answer
        assert result.citations == []
        assert result.retrieved_chunks == []
        assert result.response_time >= 0
    
    def test_query_without_openai_client(self, agent):
        """Test query method without OpenAI client (fallback mode)."""
        agent.client = None
        
        result = agent.query("What is RAG?")
        
        assert isinstance(result, QueryResult)
        assert len(result.answer) > 0
        assert len(result.citations) > 0
        assert len(result.retrieved_chunks) > 0
        assert result.response_time >= 0
        assert result.token_usage == {"prompt_tokens": 0, "completion_tokens": 0}
    
    @patch('src.core.agent.time.time')
    def test_query_with_openai_client(self, mock_time, agent):
        """Test query method with OpenAI client."""
        # Mock time to control response time
        mock_time.side_effect = [100.0, 100.5]  # start, end
        
        # Mock OpenAI response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "RAG is retrieval augmented generation."
        mock_response.usage.prompt_tokens = 50
        mock_response.usage.completion_tokens = 25
        
        agent.client = Mock()
        agent.client.chat.completions.create.return_value = mock_response
        
        result = agent.query("What is RAG?")
        
        assert isinstance(result, QueryResult)
        assert "RAG is retrieval augmented generation" in result.answer
        assert result.response_time == 0.5
        assert result.token_usage == {"prompt_tokens": 50, "completion_tokens": 25}
        
        # Verify OpenAI API was called
        agent.client.chat.completions.create.assert_called_once()
    
    def test_exponential_backoff_success(self, agent):
        """Test exponential backoff with successful call."""
        mock_func = Mock(return_value="success")
        
        result = agent._exponential_backoff(mock_func, "arg1", kwarg1="value1")
        
        assert result == "success"
        mock_func.assert_called_once_with("arg1", kwarg1="value1")
    
    @patch('src.core.agent.time.sleep')
    def test_exponential_backoff_with_retry(self, mock_sleep, agent):
        """Test exponential backoff with retry logic."""
        mock_func = Mock()
        mock_func.side_effect = [Exception("429 rate limit"), "success"]
        
        result = agent._exponential_backoff(mock_func, "test")
        
        assert result == "success"
        assert mock_func.call_count == 2
        assert mock_sleep.call_count == 1
    
    def test_fallback_response_generation(self, agent):
        """Test fallback response generation."""
        state = AgentState(
            query="What is RAG?",
            chunks=[
                {"content": "RAG is retrieval augmented generation. It combines retrieval with generation.",
                 "doc_id": "test1", "chunk_idx": 0, "score": 0.9},
                {"content": "RAG improves answer quality by using external knowledge.",
                 "doc_id": "test2", "chunk_idx": 1, "score": 0.8}
            ],
            answer="",
            citations=[]
        )
        
        agent._fallback(state)
        
        assert len(state["answer"]) > 0
        assert len(state["citations"]) > 0
        assert "test1:0" in state["citations"]
        assert "test2:1" in state["citations"]
    
    @patch('src.core.agent.Path')
    @patch('json.dumps')
    @patch('builtins.open', create=True)
    def test_log_trace(self, mock_open, mock_json_dumps, mock_path, agent):
        """Test trace logging functionality."""
        mock_path.return_value.mkdir.return_value = None
        mock_file = Mock()
        mock_open.return_value.__enter__.return_value = mock_file
        
        result = QueryResult(
            answer="Test answer",
            citations=["doc1:0"],
            retrieved_chunks=[{"doc_id": "doc1", "score": 0.9, "chunk_idx": 0}],
            response_time=0.5,
            token_usage={"prompt_tokens": 10, "completion_tokens": 5}
        )
        
        agent._log_trace("Test query", result, "success")
        
        # Verify files were opened for writing
        assert mock_open.call_count >= 2


@pytest.mark.unit
class TestQueryResult:
    """Test cases for QueryResult dataclass."""
    
    def test_query_result_creation(self):
        """Test QueryResult creation."""
        result = QueryResult(
            answer="Test answer",
            citations=["doc1:0"],
            retrieved_chunks=[{"content": "test", "score": 0.9}],
            response_time=0.5,
            token_usage={"prompt_tokens": 10, "completion_tokens": 5}
        )
        
        assert result.answer == "Test answer"
        assert result.citations == ["doc1:0"]
        assert len(result.retrieved_chunks) == 1
        assert result.response_time == 0.5
        assert result.token_usage["prompt_tokens"] == 10
        assert result.token_usage["completion_tokens"] == 5


@pytest.mark.unit
class TestAgentState:
    """Test cases for AgentState TypedDict."""
    
    def test_agent_state_creation(self):
        """Test AgentState creation."""
        state = AgentState(
            query="What is RAG?",
            chunks=[],
            answer="",
            citations=[]
        )
        
        assert state["query"] == "What is RAG?"
        assert state["chunks"] == []
        assert state["answer"] == ""
        assert state["citations"] == []
