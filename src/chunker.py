# src\chunker.py

from pathlib import Path
from typing import List, Dict, Any
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer

class DoclingChunker:
    def __init__(self, tokenizer_instance: Any, max_chunk_token: int = 1024):
        self.converter = DocumentConverter()
    
        if not isinstance(tokenizer_instance, HuggingFaceTokenizer):
            tokenizer_instance = HuggingFaceTokenizer(tokenizer=tokenizer_instance, max_tokens=max_chunk_token)

        self.chunker = HybridChunker(
            tokenizer=tokenizer_instance,
            merge_peers=True
        )

    def process_file(self, file_path: Path) -> List[Dict[str, Any]]:
        result = self.converter.convert(file_path)
        doc = result.document
        chunks = self.chunker.chunk(doc)
        
        processed_chunks = []
        for chunk in chunks:
            processed_chunks.append({
                "content": self.chunker.contextualize(chunk),
                "metadata": {
                    "source": file_path.name,
                    "headings": [h.text if hasattr(h, 'text') else str(h) for h in getattr(chunk.meta, "headings", [])],
                    "element_count": len(getattr(chunk.meta, "doc_items", []))
                }
            })
        return processed_chunks