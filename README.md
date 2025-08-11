# RAG (Retrieval Augmented Generation) System

A production-ready RAG system that combines information retrieval with text generation to provide accurate, context-aware responses.

## 🚀 Features

- **Vector-based Retrieval**: Uses FAISS for efficient similarity search
- **Semantic Embeddings**: SentenceTransformers for high-quality text embeddings
- **LLM Integration**: OpenAI GPT-4o-mini for text generation
- **Robust Error Handling**: Fallback mechanisms and exponential backoff
- **Comprehensive Testing**: 52+ unit and integration tests with 67% coverage
- **Production Ready**: Docker containerization and deployment guides
- **Performance Optimized**: Caching, efficient indexing, and load balancing support

## 📋 Requirements

- Python 3.11+
- OpenAI API key
- 4GB+ RAM (for embedding models)

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd RapidInnovationTask
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   export OPENAI_API_KEY="your-openai-api-key"
   ```

## 🎯 Quick Start

### Basic Usage

```python
from src.core.agent import RAGAgent
from src.core.retriever import VectorStore
from src.core.embeddings import EmbeddingGenerator

# Initialize components
embedder = EmbeddingGenerator()
retriever = VectorStore()
agent = RAGAgent(retriever, embedder)

# Add documents to the knowledge base
documents = [
    {"content": "RAG combines retrieval with generation.", "metadata": {"source": "doc1.txt"}},
    {"content": "Vector embeddings enable semantic search.", "metadata": {"source": "doc2.txt"}}
]

embeddings = embedder.embed_texts([doc["content"] for doc in documents])
retriever.add_documents(embeddings, documents)

# Query the system
result = agent.query("What is RAG?")
print(result.answer)
```

### Demo Script

Run the included demo with sample data:

```bash
python run_demo.py
```

This will:
1. Load sample documents from `sample_corpus/`
2. Build a vector index
3. Process example queries
4. Display results with citations

## 🏗️ Architecture

```
RAG System
├── Core Components
│   ├── RAGAgent          # Main orchestration logic
│   ├── VectorStore       # FAISS-based retrieval
│   └── EmbeddingGenerator # SentenceTransformers embeddings
├── Utilities
│   ├── Document Loader   # PDF, TXT, MD support
│   ├── Chunking          # Semantic text splitting
│   └── Logging           # Structured trace logging
└── Testing
    ├── Unit Tests        # Component isolation
    ├── Integration Tests # End-to-end workflows
    └── Performance Tests # Load testing
```

## 🧪 Testing

### Run All Tests
```bash
python run_tests.py
```

### Specific Test Categories
```bash
# Unit tests only
pytest tests/ -m unit

# Integration tests
pytest tests/ -m integration

# With coverage report
pytest tests/ --cov=src --cov-report=html
```

**Test Results:**
- ✅ 52 tests passing
- 📊 67% overall coverage (92% for core modules)
- 🔧 Comprehensive error handling and edge cases

## 🐳 Docker Deployment

### Build and Run
```bash
# Build the image
docker build -t rag-system .

# Run with environment variables
docker run -p 8000:8000 \
  -e OPENAI_API_KEY=your-key \
  -v $(pwd)/data:/app/data \
  rag-system
```

### Docker Compose
```bash
# Start the complete stack
docker-compose up -d

# View logs
docker-compose logs -f rag-system
```

## 📊 Performance

The system has been benchmarked with the following results:

| Metric | Value |
|--------|-------|
| **Average Response Time** | 1,306ms |
| **Throughput** | 5.67 RPS |
| **Accuracy Score** | 4.2/5 |
| **Cost per Request** | $0.023 |

See `performance_analysis.md` for detailed benchmarks and optimization recommendations.

## 🔧 Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | None | OpenAI API key (required) |
| `LOG_DIR` | `traces` | Directory for log files |
| `TOP_K` | `3` | Number of chunks to retrieve |

### Model Configuration

```python
# Custom embedding model
embedder = EmbeddingGenerator(model_name="all-MiniLM-L6-v2")

# Custom vector store dimension
retriever = VectorStore(dimension=384)
```

## 📚 Sample Data

The `sample_corpus/` directory contains example documents covering:
- RAG fundamentals
- Vector search concepts
- Chunking strategies
- Performance optimization
- Best practices

## 🚨 Error Handling

The system includes robust error handling:

- **API Rate Limiting**: Exponential backoff with retries
- **Network Failures**: Graceful degradation to fallback mode
- **Invalid Queries**: Input validation and helpful error messages
- **Empty Results**: Informative responses when no relevant documents found

## 🔍 Monitoring

### Trace Logging
All queries are logged to JSONL files in the `traces/` directory:
```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "query": "What is RAG?",
  "response_time": 1.2,
  "token_usage": {"prompt": 50, "completion": 25},
  "status": "success"
}
```

### Health Checks
```bash
# Check system health
curl http://localhost:8000/health
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## 📄 License

MIT License - see LICENSE file for details.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section in `DEPLOYMENT.md`
2. Review the test suite for usage examples
3. Check the performance analysis for optimization tips
4. Create an issue with detailed error information

---

**Built with ❤️ for production-ready RAG applications**
