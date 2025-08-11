"""Pytest configuration and shared fixtures."""
import pytest
import tempfile
import shutil
from pathlib import Path
import os
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


@pytest.fixture(scope="session")
def test_data_dir():
    """Create a temporary directory for test data."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture(scope="session")
def sample_documents():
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
        },
        {
            "content": "Chunking strategies are crucial for effective document processing in RAG pipelines.",
            "metadata": {"source": "chunking_strategies.md", "chunk_index": 0}
        },
        {
            "content": "Semantic chunking preserves meaning better than fixed-size chunking for many applications.",
            "metadata": {"source": "semantic_vs_fixed_chunking.md", "chunk_index": 0}
        }
    ]


@pytest.fixture(scope="session")
def sample_queries():
    """Sample queries for testing."""
    return [
        "What is RAG?",
        "How does retrieval work in RAG systems?",
        "What are the best chunking strategies?",
        "How do semantic embeddings improve search?",
        "What is the difference between semantic and fixed chunking?"
    ]


@pytest.fixture(autouse=True)
def clean_env():
    """Clean environment variables before each test."""
    # Store original values
    original_env = {}
    for key in ['OPENAI_API_KEY', 'LOG_DIR', 'TOP_K']:
        if key in os.environ:
            original_env[key] = os.environ[key]
            del os.environ[key]
    
    yield
    
    # Restore original values
    for key, value in original_env.items():
        os.environ[key] = value


@pytest.fixture
def mock_openai_response():
    """Mock OpenAI API response."""
    class MockResponse:
        def __init__(self, content="Test response", prompt_tokens=50, completion_tokens=25):
            self.choices = [Mock()]
            self.choices[0].message.content = content
            self.usage = Mock()
            self.usage.prompt_tokens = prompt_tokens
            self.usage.completion_tokens = completion_tokens
    
    return MockResponse


@pytest.fixture
def temp_log_dir():
    """Create a temporary directory for log files."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)
