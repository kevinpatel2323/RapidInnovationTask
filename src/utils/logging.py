"""Logging and observability."""
import logging, json, uuid, os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
from rich.logging import RichHandler
from rich.console import Console

console = Console()

def setup_logging(level: str = "INFO"):
    """Configure logging."""
    logging.basicConfig(
        level=getattr(logging, level.upper()), format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)]
    )
    for lib in ["sentence_transformers", "faiss"]:
        logging.getLogger(lib).setLevel(logging.WARNING)

def log_trace(trace: Dict[str, Any]):
    """Append trace to JSONL."""
    (p := Path(os.getenv("LOG_DIR", "traces"))).mkdir(exist_ok=True)
    with open(p / "trace.jsonl", "a") as f:
        f.write(json.dumps(trace, default=str) + "\n")

def save_trace_blob(trace_id: str, data: Dict[str, Any]):
    """Save trace details."""
    (p := Path(os.getenv("LOG_DIR", "traces"))).mkdir(exist_ok=True)
    with open(p / f"{trace_id}.json", "w") as f:
        json.dump(data, f, indent=2, default=str)

def create_trace(query: str, result) -> Dict[str, Any]:
    """Create trace."""
    return {
        "trace_id": str(uuid.uuid4()),
        "ts": datetime.now().isoformat(),
        "query": query,
        "top_k": len(result.retrieved_chunks),
        "retrieved": [{"doc_id": c["doc_id"], "score": c["score"], "chunk_idx": c["chunk_idx"]} 
                     for c in result.retrieved_chunks],
        "model": "gpt-4o-mini" if result.token_usage.get("prompt_tokens", 0) > 0 else "extractive",
        "latency_ms": int(result.response_time * 1000),
        "token_usage": result.token_usage,
        "answer_len": len(result.answer),
        "status": "success"
    }
