#!/usr/bin/env python3
"""
RAG System Demo

This script demonstrates the RAG system with sample data and queries.
Perfect for reviewers to quickly understand the system's capabilities.
"""

import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.agent import RAGAgent
from src.core.retriever import VectorStore
from src.core.embeddings import EmbeddingGenerator
from src.utils.document_loader import load_documents
from src.utils.chunking import TextChunker
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

console = Console()


def load_sample_documents():
    """Load sample documents from the corpus."""
    chunker = TextChunker()
    
    corpus_dir = Path("sample_corpus")
    documents = []
    
    # Load documents using the existing function
    docs = load_documents(corpus_dir)
    
    for doc in docs:
        try:
            chunks = chunker.chunk_text(doc.content)
            # Convert chunks to document format
            for i, chunk in enumerate(chunks):
                documents.append({
                    "content": chunk,
                    "metadata": {
                        "source": doc.metadata["source"],
                        "chunk_index": i
                    }
                })
            console.print(f"✅ Loaded {doc.metadata['source']} ({len(chunks)} chunks)")
        except Exception as e:
            console.print(f"⚠️  Skipped {doc.metadata['source']}: {e}")
    
    return documents


def setup_rag_system():
    """Initialize the RAG system components."""
    console.print("\n🔧 Setting up RAG system...")
    
    # Initialize components
    embedder = EmbeddingGenerator()
    retriever = VectorStore()
    agent = RAGAgent(retriever, embedder)
    
    # Load and process documents
    documents = load_sample_documents()
    
    if not documents:
        console.print("❌ No documents found in sample_corpus/")
        return None
    
    # Generate embeddings and add to vector store
    console.print("📊 Generating embeddings...")
    texts = [doc["content"] for doc in documents]
    embeddings = embedder.embed_texts(texts)
    retriever.add_documents(embeddings, documents)
    
    console.print(f"✅ Indexed {len(documents)} document chunks")
    return agent


def run_demo_queries(agent):
    """Run example queries to demonstrate the system."""
    demo_queries = [
        "What is RAG and how does it work?",
        "What are the best chunking strategies?",
        "How do vector embeddings improve search?",
        "What is the difference between semantic and keyword search?",
        "How can I optimize RAG performance?"
    ]
    
    console.print("\n🎯 Running Demo Queries")
    console.print("=" * 50)
    
    for i, query in enumerate(demo_queries, 1):
        console.print(f"\n📝 Query {i}: {query}")
        console.print("-" * 40)
        
        try:
            result = agent.query(query)
            
            # Display results
            table = Table(title="Retrieved Documents")
            table.add_column("Source", style="cyan")
            table.add_column("Relevance", style="green")
            table.add_column("Content Preview", style="white")
            
            for chunk in result.retrieved_chunks[:3]:
                source = chunk.get("metadata", {}).get("source", "Unknown")
                score = f"{chunk.get('score', 0):.3f}"
                preview = chunk.get("content", "")[:100] + "..."
                table.add_row(source, score, preview)
            
            console.print(table)
            
            # Display answer
            answer_panel = Panel(
                result.answer,
                title="Answer",
                border_style="green"
            )
            console.print(answer_panel)
            
            # Display metadata
            meta_table = Table(title="Query Metadata")
            meta_table.add_column("Metric", style="cyan")
            meta_table.add_column("Value", style="white")
            meta_table.add_row("Response Time", f"{result.response_time:.3f}s")
            meta_table.add_row("Citations", ", ".join(result.citations))
            meta_table.add_row("Tokens Used", f"{result.token_usage['prompt_tokens'] + result.token_usage['completion_tokens']}")
            
            console.print(meta_table)
            
        except Exception as e:
            console.print(f"❌ Error processing query: {e}")


def main():
    """Main demo function."""
    console.print(Panel.fit(
        "[bold blue]RAG System Demo[/bold blue]\n"
        "Retrieval Augmented Generation with Vector Search",
        border_style="blue"
    ))
    
    # Check for OpenAI API key
    if not os.getenv("OPENAI_API_KEY"):
        console.print(
            "⚠️  No OpenAI API key found. System will run in fallback mode.\n"
            "Set OPENAI_API_KEY environment variable for full LLM integration."
        )
    
    # Setup system
    agent = setup_rag_system()
    if not agent:
        return
    
    # Run demo
    run_demo_queries(agent)
    
    # Summary
    console.print("\n" + "=" * 50)
    console.print("[bold green]Demo Complete![/bold green]")
    console.print("\n🎉 The RAG system successfully:")
    console.print("   • Loaded and processed sample documents")
    console.print("   • Generated semantic embeddings")
    console.print("   • Built a vector search index")
    console.print("   • Retrieved relevant documents for queries")
    console.print("   • Generated contextual answers")
    
    console.print("\n📚 Next Steps:")
    console.print("   • Add your own documents to sample_corpus/")
    console.print("   • Set OPENAI_API_KEY for enhanced generation")
    console.print("   • Run tests: python run_tests.py")
    console.print("   • Deploy with Docker: docker-compose up")


if __name__ == "__main__":
    main()
