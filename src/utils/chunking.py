"""Text chunking."""
from typing import List
import tiktoken
import re

class TextChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def chunk_text(self, text: str) -> List[str]:
        """Chunk text with better semantic boundaries."""
        # First try to split by paragraphs/sections
        paragraphs = re.split(r'\n\s*\n', text.strip())
        chunks = []
        
        for para in paragraphs:
            if not para.strip():
                continue
                
            tokens = self.tokenizer.encode(para)
            if len(tokens) <= self.chunk_size:
                chunks.append(para)
            else:
                # Split long paragraphs by sentences
                sentences = re.split(r'[.!?]+', para)
                current_chunk = ""
                current_tokens = 0
                
                for sentence in sentences:
                    sentence = sentence.strip() + "."
                    sentence_tokens = self.tokenizer.encode(sentence)
                    
                    if current_tokens + len(sentence_tokens) <= self.chunk_size:
                        current_chunk += sentence + " "
                        current_tokens += len(sentence_tokens)
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence + " "
                        current_tokens = len(sentence_tokens)
                
                if current_chunk:
                    chunks.append(current_chunk.strip())
        
        return chunks
