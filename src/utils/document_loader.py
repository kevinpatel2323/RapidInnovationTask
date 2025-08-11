"""Document loading utilities."""
from pathlib import Path
from typing import List, Dict, Any
import logging
from pypdf import PdfReader

logger = logging.getLogger(__name__)

class Document:
    def __init__(self, content: str, metadata: Dict[str, Any]):
        self.content = content
        self.metadata = metadata

def load_documents(directory: Path) -> List[Document]:
    """Load all documents from directory."""
    docs = []
    for fp in directory.rglob("*"):
        if fp.is_file() and fp.suffix in ['.txt', '.md', '.pdf']:
            try:
                if fp.suffix == '.pdf':
                    content = "\n".join(PdfReader(fp).pages[i].extract_text() 
                                      for i in range(len(PdfReader(fp).pages)))
                else:
                    content = fp.read_text(encoding='utf-8')
                
                docs.append(Document(content, {"source": str(fp), "file_type": fp.suffix}))
                logger.info(f"Loaded {fp}")
            except Exception as e:
                logger.warning(f"Skip {fp}: {e}")
    return docs
