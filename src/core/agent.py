"""RAG agent with LangGraph orchestration."""
from typing import List, Dict, Any, TypedDict
from dataclasses import dataclass
import time, os, re, random, logging
from pathlib import Path
import tiktoken

@dataclass
class QueryResult:
    answer: str
    citations: List[str]
    retrieved_chunks: List[Dict[str, Any]]
    response_time: float
    token_usage: Dict[str, int]

class AgentState(TypedDict):
    query: str
    chunks: List[Dict[str, Any]]
    answer: str
    citations: List[str]

class RAGAgent:
    def __init__(self, retriever, embedder):
        self.retriever = retriever
        self.embedder = embedder
        self.client = None
        self.logger = logging.getLogger(__name__)
        if api_key := os.getenv("OPENAI_API_KEY"):
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key)
            except: pass
    
    def _exponential_backoff(self, func, *args, **kwargs):
        """Exponential backoff with jitter for API calls."""
        for attempt in range(3):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                if "429" in str(e) or "5" in str(e)[:3]:  # Rate limit or 5xx errors
                    if attempt < 2:  # Don't sleep on last attempt
                        base_delay = 0.5 * (2 ** attempt)  # 0.5s, 1s, 2s
                        jitter = random.uniform(0, 0.1 * base_delay)
                        time.sleep(base_delay + jitter)
                        continue
                raise e
        return func(*args, **kwargs)  # Final attempt
    
    def _validate_query(self, question: str) -> bool:
        """Validate query length and token count."""
        stripped = question.strip()
        if len(stripped) < 5:
            return False
        
        # Check token count (rough estimate)
        encoding = tiktoken.get_encoding("cl100k_base")
        tokens = encoding.encode(stripped)
        return len(tokens) >= 2
    
    def query(self, question: str) -> QueryResult:
        start = time.time()
        
        # Input validation
        if not self._validate_query(question):
            result = QueryResult(
                answer="Please provide a more detailed question (at least 5 characters and 2 tokens).",
                citations=[],
                retrieved_chunks=[],
                response_time=time.time() - start,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0}
            )
            self._log_trace(question, result, status="invalid_query")
            return result
        
        state: AgentState = {"query": question, "chunks": [], "answer": "", "citations": []}
        
        # Query expansion for better retrieval
        expanded_query = self._expand_query(question)
        embedding = self.embedder.embed_query(expanded_query)
        results = self.retriever.search(embedding, k=int(os.getenv("TOP_K", "3")))
        
        for i, (doc, score) in enumerate(results):
            doc_id = Path(doc["metadata"]["source"]).stem
            state["chunks"].append({"content": doc["content"], "doc_id": doc_id,
                "chunk_idx": doc["metadata"].get("chunk_index", i), "score": round(score, 3)})
        
        if not state["chunks"]:
            state["answer"] = "I couldn't find relevant information in the corpus."
            result = QueryResult(state["answer"], state["citations"], state["chunks"],
                time.time() - start, {"prompt_tokens": 0, "completion_tokens": 0})
            self._log_trace(question, result, status="empty_retrieval")
            return result
        elif self.client:
            context = "\n\n".join([f"[{c['doc_id']}:{c['chunk_idx']}] {c['content']}" for c in state["chunks"]])
            try:
                resp = self._exponential_backoff(
                    self.client.chat.completions.create,
                    model="gpt-4o-mini", 
                    temperature=0, 
                    max_tokens=500,
                    messages=[{"role": "system", "content": "Answer from context only. Cite as [doc_id:chunk_idx]."},
                        {"role": "user", "content": f"Query: {question}\n\nContext:\n{context}"}]
                )
                state["answer"] = resp.choices[0].message.content
                state["citations"] = re.findall(r'\[([^]]+)\]', state["answer"])
                
                # Capture token usage
                token_usage = {"prompt_tokens": 0, "completion_tokens": 0}
                if hasattr(resp, 'usage') and resp.usage:
                    token_usage = {
                        "prompt_tokens": resp.usage.prompt_tokens,
                        "completion_tokens": resp.usage.completion_tokens
                    }
                
                result = QueryResult(state["answer"], state["citations"], state["chunks"],
                    time.time() - start, token_usage)
                self._log_trace(question, result, status="success")
                return result
            except Exception as e:
                self.logger.warning(f"OpenAI API error: {e}")
                self._fallback(state)
                result = QueryResult(state["answer"], state["citations"], state["chunks"],
                    time.time() - start, {"prompt_tokens": 0, "completion_tokens": 0})
                self._log_trace(question, result, status="api_error")
                return result
        else: 
            self._fallback(state)
            result = QueryResult(state["answer"], state["citations"], state["chunks"],
                time.time() - start, {"prompt_tokens": 0, "completion_tokens": 0})
            self._log_trace(question, result, status="no_api_key")
            return result

    def _expand_query(self, question: str) -> str:
        """Expand short queries for better retrieval."""
        # Common expansions for RAG-related queries
        expansions = {
            "rag": "retrieval augmented generation",
            "what is": "explain define describe",
            "how to": "steps process method approach",
            "difference": "compare contrast vs versus",
            "purpose": "goal objective function role"
        }
        
        expanded = question.lower()
        for short, long in expansions.items():
            if short in expanded:
                expanded = expanded.replace(short, f"{short} {long}")
        
        return expanded
    
    def _fallback(self, state):
        sentences, citations = [], []
        for chunk in state["chunks"][:2]:
            for sent in re.split(r'[.!?]+', chunk["content"])[:2]:
                if sent.strip():
                    cit = f"[{chunk['doc_id']}:{chunk['chunk_idx']}]"
                    sentences.append(f"{sent.strip()}. {cit}")
                    citations.append(f"{chunk['doc_id']}:{chunk['chunk_idx']}")
        state["answer"] = " ".join(sentences)
        state["citations"] = citations
    
    def _log_trace(self, query: str, result: QueryResult, status: str = "success"):
        """Log trace to JSONL and individual file."""
        import json, uuid
        from datetime import datetime
        
        trace_id = str(uuid.uuid4())
        trace = {
            "trace_id": trace_id,
            "ts": datetime.now().isoformat(),
            "query": query,
            "top_k": len(result.retrieved_chunks),
            "retrieved": [{"doc_id": c["doc_id"], "score": c["score"], "chunk_idx": c["chunk_idx"]} 
                         for c in result.retrieved_chunks],
            "model": "gpt-4o-mini" if result.token_usage.get("prompt_tokens", 0) > 0 else "extractive",
            "latency_ms": int(result.response_time * 1000),
            "token_usage": result.token_usage,
            "answer_len": len(result.answer),
            "status": status
        }
        
        # Write to JSONL
        log_dir = Path(os.getenv("LOG_DIR", "traces"))
        log_dir.mkdir(exist_ok=True)
        with open(log_dir / "trace.jsonl", "a") as f:
            f.write(json.dumps(trace, default=str) + "\n")
        
        # Save individual trace
        with open(log_dir / f"{trace_id}.json", "w") as f:
            json.dump(trace, f, indent=2, default=str)
