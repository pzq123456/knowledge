# src/ingest_gpu.py
import logging
from pathlib import Path
from typing import List, Dict, Any

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table

from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoTokenizer

from src.config import RAGConfig
from src.chunker import DoclingChunker
from src.utils.uuid import generate_stable_id

logging.getLogger("httpx").setLevel(logging.WARNING)
console = Console()

class KnowledgeBaseIngester:
    def __init__(self):

        self.client = QdrantClient(path=RAGConfig.DB_PATH)
        
        console.log(f"[cyan]正在从本地/缓存加载资源 ({RAGConfig.EMBEDDING_MODEL_ID})...[/cyan]")

        self.model = SentenceTransformer(RAGConfig.EMBEDDING_MODEL_ID, device="cuda" if torch.cuda.is_available() else "cpu", model_kwargs={"torch_dtype": torch.float16})
        self.model.max_seq_length = RAGConfig.MAX_ChUNK_TOKEN
        

        raw_tokenizer = AutoTokenizer.from_pretrained(RAGConfig.EMBEDDING_MODEL_ID)
        self.chunker_tool = DoclingChunker(tokenizer_instance=raw_tokenizer, max_chunk_token=RAGConfig.MAX_ChUNK_TOKEN)
        
        self._ensure_collection_exists()
        self.existing_ids = set()
        self._load_existing_ids()

    def _ensure_collection_exists(self):
        try:
            if not self.client.collection_exists(RAGConfig.COLLECTION_NAME):
                self.client.create_collection(
                    collection_name=RAGConfig.COLLECTION_NAME,
                    vectors_config={
                        RAGConfig.VECTOR_NAME: models.VectorParams(
                            size=RAGConfig.VECTOR_SIZE,
                            distance=models.Distance.COSINE
                        )
                    }
                )
        except Exception as e:
            console.log(f"[red]创建集合失败: {e}[/red]")

    def _load_existing_ids(self):
        try:
            res, _ = self.client.scroll(
                collection_name=RAGConfig.COLLECTION_NAME, 
                limit=100000, 
                with_payload=False, 
                with_vectors=False
            )
            self.existing_ids = {str(r.id) for r in res}
        except Exception: 
            pass

    def ingest(self, md_dir: Path, batch_size=64):
        md_files = list(md_dir.glob("*.md"))
        if not md_files: 
            console.log("[yellow]未找到待处理的 Markdown 文件。[/yellow]")
            return

        pending_chunks = []
        new_total_count = 0
        skip_count = 0

        with Progress(
            SpinnerColumn(), 
            TextColumn("{task.description}"), 
            BarColumn(), 
            TimeElapsedColumn(), 
            console=console
        ) as progress:
            scan_task = progress.add_task("[cyan]解析并向量化...", total=len(md_files))
            
            for md_file in md_files:
                chunks = self.chunker_tool.process_file(md_file)
                
                for chunk in chunks:
                    text = chunk.get("content", "")
                    if len(text.strip()) < 10: 
                        continue
                    
                    point_id = generate_stable_id(text, md_file.name)
                    
                    if point_id in self.existing_ids:
                        skip_count += 1
                        continue
                    
                    full_payload = {
                        "source": md_file.name,
                        "content": text,
                        **chunk.get("metadata", {}) 
                    }

                    pending_chunks.append({
                        "id": point_id, 
                        "text": text, 
                        "payload": full_payload
                    })

                    if len(pending_chunks) >= batch_size:
                        self._process_and_upload(pending_chunks)
                        new_total_count += len(pending_chunks)
                        pending_chunks = []
                progress.advance(scan_task)

            if pending_chunks:
                self._process_and_upload(pending_chunks)
                new_total_count += len(pending_chunks)
        
        self._print_report(len(md_files), new_total_count, skip_count)

    def _process_and_upload(self, chunk_data: List[Dict[str, Any]]):
        texts = [item["text"] for item in chunk_data]
        
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        
        points = []
        for i, item in enumerate(chunk_data):
            points.append(models.PointStruct(
                id=item["id"],
                vector={RAGConfig.VECTOR_NAME: embeddings[i].tolist()}, 
                payload=item["payload"]
            ))
        
        self.client.upsert(
            collection_name=RAGConfig.COLLECTION_NAME, 
            points=points
        )

    def _print_report(self, file_count, new_chunks, skip_count):
        table = Table(title="🚀 知识库入库报告", header_style="bold magenta")
        table.add_column("项目", style="cyan")
        table.add_column("数值", style="green")
        table.add_row("扫描文档", str(file_count))
        table.add_row("新增片段", str(new_chunks))
        table.add_row("跳过(已存在)", str(skip_count))
        console.print(table)

if __name__ == "__main__":
    main_path = Path(__file__).resolve().parent.parent / "data" / "markdowns"
    
    if not main_path.exists():
        console.print(f"[red]错误: 路径 {main_path} 不存在！[/red]")
    else:
        ingester = KnowledgeBaseIngester()
        ingester.ingest(main_path)