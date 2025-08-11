# Deployment & Testing Guide

This guide covers testing, containerization, and deployment of the RAG system.

## Table of Contents

1. [Testing](#testing)
2. [Docker Deployment](#docker-deployment)
3. [Performance Testing](#performance-testing)
4. [Monitoring](#monitoring)
5. [Troubleshooting](#troubleshooting)

## Testing

### Prerequisites

```bash
# Install test dependencies
pip install -r requirements.txt

# Install additional test tools
pip install pytest-cov flake8 mypy
```

### Running Tests

#### Quick Test Run
```bash
# Run all tests
python run_tests.py

# Or use pytest directly
pytest tests/ -v
```

#### Specific Test Categories
```bash
# Unit tests only
pytest tests/ -m unit -v

# Integration tests
pytest tests/ -m integration -v

# Performance tests
pytest tests/ -m performance -v

# Skip slow tests
pytest tests/ -m "not slow" -v
```

#### Test Coverage
```bash
# Generate coverage report
pytest tests/ --cov=src --cov-report=html

# View coverage in browser
open htmlcov/index.html
```

#### Code Quality Checks
```bash
# Linting
flake8 src/ --max-line-length=100

# Type checking
mypy src/ --ignore-missing-imports
```

### Test Structure

```
tests/
├── __init__.py
├── conftest.py              # Shared fixtures
├── test_agent.py           # RAG agent tests
├── test_retriever.py       # Vector store tests
└── test_embeddings.py      # Embedding generator tests
```

### Writing Tests

#### Unit Test Example
```python
import pytest
from unittest.mock import Mock, patch
from src.core.agent import RAGAgent

class TestRAGAgent:
    @pytest.fixture
    def mock_retriever(self):
        return Mock()
    
    def test_agent_initialization(self, mock_retriever):
        embedder = Mock()
        agent = RAGAgent(mock_retriever, embedder)
        assert agent.retriever == mock_retriever
```

#### Integration Test Example
```python
import pytest
from src.core.agent import RAGAgent
from src.core.retriever import VectorStore
from src.core.embeddings import EmbeddingGenerator

@pytest.mark.integration
class TestRAGIntegration:
    def test_end_to_end_query(self):
        # Test complete RAG pipeline
        embedder = EmbeddingGenerator()
        retriever = VectorStore()
        agent = RAGAgent(retriever, embedder)
        
        result = agent.query("What is RAG?")
        assert result.answer is not None
```

## Docker Deployment

### Building the Image

```bash
# Build the Docker image
docker build -t rag-system .

# Build with specific tag
docker build -t rag-system:v1.0.0 .
```

### Running with Docker

```bash
# Run the container
docker run -d \
  --name rag-system \
  -p 8000:8000 \
  -e OPENAI_API_KEY=your_api_key \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/traces:/app/traces \
  rag-system

# Run with custom environment
docker run -d \
  --name rag-system \
  -p 8000:8000 \
  -e OPENAI_API_KEY=your_api_key \
  -e TOP_K=5 \
  -e LOG_DIR=/app/traces \
  rag-system
```

### Docker Compose

#### Development Setup
```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f rag-system

# Stop services
docker-compose down
```

#### Production Setup
```bash
# Create production compose file
cp docker-compose.yml docker-compose.prod.yml

# Edit docker-compose.prod.yml to uncomment:
# - nginx service
# - redis service
# - postgres service

# Start production stack
docker-compose -f docker-compose.prod.yml up -d
```

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | None | OpenAI API key (required) |
| `LOG_DIR` | `traces` | Directory for log files |
| `TOP_K` | `3` | Number of chunks to retrieve |
| `PYTHONUNBUFFERED` | `1` | Python output buffering |

### Volume Mounts

| Host Path | Container Path | Purpose |
|-----------|----------------|---------|
| `./data` | `/app/data` | Persistent data storage |
| `./traces` | `/app/traces` | Log and trace files |
| `./sample_corpus` | `/app/sample_corpus` | Sample documents |

## Performance Testing

### Load Testing

#### Using Apache Bench
```bash
# Install Apache Bench
sudo apt-get install apache2-utils

# Run load test
ab -n 1000 -c 10 http://localhost:8000/query

# Test with JSON payload
ab -n 1000 -c 10 -p test_payload.json \
  -T application/json \
  http://localhost:8000/query
```

#### Using Locust
```bash
# Install Locust
pip install locust

# Create locustfile.py
cat > locustfile.py << EOF
from locust import HttpUser, task, between

class RAGUser(HttpUser):
    wait_time = between(1, 3)
    
    @task
    def query_rag(self):
        self.client.post("/query", json={
            "question": "What is RAG?"
        })
EOF

# Run Locust
locust -H http://localhost:8000
```

### Benchmarking Script

```python
# benchmark.py
import time
import requests
import statistics

def benchmark_queries(queries, base_url="http://localhost:8000"):
    latencies = []
    
    for query in queries:
        start_time = time.time()
        response = requests.post(f"{base_url}/query", json={"question": query})
        end_time = time.time()
        
        if response.status_code == 200:
            latencies.append((end_time - start_time) * 1000)  # Convert to ms
    
    return {
        "avg_latency": statistics.mean(latencies),
        "p50_latency": statistics.median(latencies),
        "p95_latency": statistics.quantiles(latencies, n=20)[18],
        "p99_latency": statistics.quantiles(latencies, n=100)[98],
        "min_latency": min(latencies),
        "max_latency": max(latencies),
        "total_requests": len(latencies)
    }

# Usage
queries = ["What is RAG?", "How does retrieval work?", "Explain embeddings"]
results = benchmark_queries(queries)
print(results)
```

## Monitoring

### Health Checks

```bash
# Check container health
docker ps --format "table {{.Names}}\t{{.Status}}\t{{.Health}}"

# Manual health check
curl http://localhost:8000/health
```

### Log Monitoring

```bash
# View real-time logs
docker logs -f rag-system

# Search logs
docker logs rag-system | grep "ERROR"

# Export logs
docker logs rag-system > rag-logs.txt
```

### Metrics Collection

#### Prometheus Metrics (Optional)
```python
# Add to requirements.txt
# prometheus-client==0.17.1

# Add metrics to agent.py
from prometheus_client import Counter, Histogram, start_http_server

# Define metrics
QUERY_COUNTER = Counter('rag_queries_total', 'Total queries processed')
QUERY_DURATION = Histogram('rag_query_duration_seconds', 'Query processing time')

# Start metrics server
start_http_server(8001)
```

### Alerting

#### Simple Health Check Script
```bash
#!/bin/bash
# health_check.sh

HEALTH_URL="http://localhost:8000/health"
MAX_RESPONSE_TIME=5

response_time=$(curl -o /dev/null -s -w "%{time_total}" $HEALTH_URL)

if (( $(echo "$response_time > $MAX_RESPONSE_TIME" | bc -l) )); then
    echo "WARNING: Response time $response_time exceeds threshold $MAX_RESPONSE_TIME"
    exit 1
fi

echo "Health check passed: $response_time seconds"
```

## Troubleshooting

### Common Issues

#### 1. OpenAI API Errors
```bash
# Check API key
echo $OPENAI_API_KEY

# Test API connection
curl -H "Authorization: Bearer $OPENAI_API_KEY" \
  https://api.openai.com/v1/models
```

#### 2. Memory Issues
```bash
# Check memory usage
docker stats rag-system

# Increase memory limit
docker run -m 4g rag-system
```

#### 3. Port Conflicts
```bash
# Check port usage
netstat -tulpn | grep :8000

# Use different port
docker run -p 8001:8000 rag-system
```

#### 4. Volume Mount Issues
```bash
# Check volume permissions
ls -la ./data ./traces

# Fix permissions
sudo chown -R $USER:$USER ./data ./traces
```

### Debug Mode

```bash
# Run in debug mode
docker run -it --rm \
  -p 8000:8000 \
  -e PYTHONPATH=/app \
  -e DEBUG=1 \
  rag-system python -m pdb main.py
```

### Log Analysis

```bash
# Analyze error patterns
grep "ERROR" traces/trace.jsonl | jq '.status' | sort | uniq -c

# Check response times
jq '.latency_ms' traces/trace.jsonl | sort -n | tail -10

# Find slow queries
jq 'select(.latency_ms > 2000)' traces/trace.jsonl
```

## Production Checklist

- [ ] Set up proper logging and monitoring
- [ ] Configure health checks
- [ ] Set up backup and recovery procedures
- [ ] Implement rate limiting
- [ ] Configure SSL/TLS certificates
- [ ] Set up load balancing
- [ ] Implement caching strategies
- [ ] Configure auto-scaling
- [ ] Set up alerting
- [ ] Document runbooks
- [ ] Test disaster recovery procedures
- [ ] Performance testing under load
- [ ] Security audit
- [ ] Compliance review

## Support

For issues and questions:
1. Check the troubleshooting section above
2. Review the logs in `traces/` directory
3. Run the test suite to verify functionality
4. Check the performance analysis document
5. Create an issue with detailed error information
