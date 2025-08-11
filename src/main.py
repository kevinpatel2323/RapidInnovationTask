"""CLI interface for the RAG prototype."""
from pathlib import Path
import typer, os
from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from .utils.document_loader import load_documents
from .utils.chunking import TextChunker
from .utils.logging import setup_logging
from .core.embeddings import EmbeddingGenerator
from .core.retriever import VectorStore
from .core.agent import RAGAgent

# Suppress tokenizer warnings
os.environ["TOKENIZERS_PARALLELISM"] = "false"

load_dotenv()
app = typer.Typer()
console = Console()

@app.command()
def ingest(path: Path = typer.Argument(None)):
    """Ingest documents."""
    setup_logging()
    path = path or Path(os.getenv("CORPUS_DIR", "sample_corpus"))
    documents = load_documents(path)
    if not documents:
        return console.print(f"[red]No documents found in {path}!")
    
    chunker, embedder, store = TextChunker(300, 60), EmbeddingGenerator(), VectorStore()
    chunks, meta = [], []
    for doc in documents:
        for i, chunk in enumerate(chunker.chunk_text(doc.content)):
            chunks.append(chunk)
            meta.append({"content": chunk, "metadata": {**doc.metadata, "chunk_index": i}})
    
    store.add_documents(embedder.embed_texts(chunks), meta)
    store.save()
    console.print(f"[green]✓ Ingested {len(documents)} docs → {len(chunks)} chunks")

@app.command("ask")
def query(question: str = typer.Argument(...)):
    """Query the system."""
    setup_logging()
    embedder, store = EmbeddingGenerator(), VectorStore()
    
    try:
        store.load()
        if store.index.ntotal == 0:
            return console.print("[red]No documents! Run 'ingest' first!")
    except Exception as e:
        return console.print(f"[red]Error: {e}\n[yellow]Run 'ingest' first.")
    
    result = RAGAgent(store, embedder).query(question)
    
    console.print(Panel(f"[bold]Query:[/bold] {question}"))
    if result.retrieved_chunks:
        table = Table(title="Retrieved")
        table.add_column("Doc", style="cyan")
        table.add_column("Chunk", style="yellow")  
        table.add_column("Score", style="magenta")
        for c in result.retrieved_chunks:
            table.add_row(c["doc_id"], str(c["chunk_idx"]), str(c["score"]))
        console.print(table)
    
    console.print(Panel(result.answer, title="[bold green]Answer"))
    if result.citations:
        console.print(f"\n[dim]Citations: {', '.join(result.citations)}")
    
    # Display token usage and response time
    token_info = f"Tokens: {result.token_usage.get('prompt_tokens', 0)}+{result.token_usage.get('completion_tokens', 0)}"
    console.print(f"[dim]Time: {result.response_time:.2f}s | {token_info}[/dim]")

@app.command()
def clear():
    """Clear store."""
    setup_logging()
    if (p := VectorStore().index_path).exists():
        p.unlink()
    console.print("[green]✓ Cleared!")

if __name__ == "__main__":
    app()
