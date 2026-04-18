import hashlib
import uuid
import logging
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from qdrant_client import QdrantClient, models
# 引入 SentenceTransformer
from sentence_transformers import SentenceTransformer

logging.getLogger("httpx").setLevel(logging.WARNING)
console = Console()

def generate_stable_id(content: str, file_name: str) -> str:
    seed = f"{file_name}_{content}"
    hash_hex = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return str(uuid.UUID(hash_hex))

class KnowledgeBaseIngester:
    def __init__(self, collection_name="smart_gate_kb"):
        # 1. 初始化 Qdrant 客户端 (不再设置 local_inference_batch_size)
        self.client = QdrantClient(path="local_qdrant_db")
        self.collection_name = collection_name
        
        # 2. 使用 PyTorch 加载模型
        # 不再强制 device="cpu"，模型将根据环境自动选择最佳设备
        console.log("[cyan]正在加载 PyTorch 模型 (BGE-Small)...[/cyan]")
        self.model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
        
        self._ensure_collection_exists()
        self.existing_ids = set()
        self._load_existing_ids()

    def _ensure_collection_exists(self):
        try:
            if not self.client.collection_exists(self.collection_name):
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=512, # BGE-Small 维度
                        distance=models.Distance.COSINE
                    )
                )
        except Exception as e:
            console.log(f"[red]创建集合失败: {e}[/red]")

    def _load_existing_ids(self):
        try:
            res, _ = self.client.scroll(
                collection_name=self.collection_name, 
                limit=100000, 
                with_payload=False, 
                with_vectors=False
            )
            self.existing_ids = {str(r.id) for r in res}
        except Exception as e:
            console.log(f"[red]预加载失败: {e}[/red]")

    def ingest(self, md_dir: Path, batch_size=64):
        from src.chunker import DoclingChunker 
        chunker_tool = DoclingChunker() 
        
        md_files = list(md_dir.glob("*.md"))
        if not md_files: return

        pending_chunks = []
        new_total_count = 0
        skip_count = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            
            scan_task = progress.add_task("[cyan]解析并向量化...", total=len(md_files))
            
            for md_file in md_files:
                chunks = chunker_tool.process_file(md_file)
                
                for chunk in chunks:
                    text = chunk["content"]
                    if len(text.strip()) < 10: continue

                    point_id = generate_stable_id(text, md_file.name)
                    if point_id in self.existing_ids:
                        skip_count += 1
                        continue

                    # 收集数据，暂不向量化
                    pending_chunks.append({
                        "id": point_id,
                        "text": text,
                        "payload": {
                            "source": md_file.name,
                            "heading": chunk.get("heading_path", "root"),
                            **chunk.get("metadata", {})
                        }
                    })

                    # 达到 batch_size 后统一使用 PyTorch 进行矩阵运算
                    if len(pending_chunks) >= batch_size:
                        self._process_and_upload(pending_chunks)
                        new_total_count += len(pending_chunks)
                        pending_chunks = []
                
                progress.advance(scan_task)

            # 扫尾
            if pending_chunks:
                self._process_and_upload(pending_chunks)
                new_total_count += len(pending_chunks)

        self._print_report(len(md_files), new_total_count, skip_count)

    def _process_and_upload(self, chunk_data):
        """核心：使用 PyTorch 编码并上传"""
        texts = [item["text"] for item in chunk_data]
        
        # PyTorch 批量推理
        # normalize_embeddings=True 配合 COSINE 距离
        embeddings = self.model.encode(
            texts, 
            batch_size=len(texts), 
            show_progress_bar=False,
            normalize_embeddings=True 
        )

        points = []
        for i, item in enumerate(chunk_data):
            points.append(models.PointStruct(
                id=item["id"],
                vector=embeddings[i].tolist(), # 转换为 list 给 Qdrant
                payload=item["payload"]
            ))

        self.client.upsert(
            collection_name=self.collection_name,
            points=points
        )
        self.existing_ids.update({p.id for p in points})

    def _print_report(self, file_count, new_chunks, skip_count):
        table = Table(title="🚀 知识库入库报告", header_style="bold magenta")
        table.add_row("扫描文档", str(file_count))
        table.add_row("新增片段", f"[green]{new_chunks}[/green]")
        table.add_row("跳过片段", f"[yellow]{skip_count}[/yellow]")
        table.add_row("库内总数", str(len(self.existing_ids)))
        console.print(table)

def main():
    project_root = Path(__file__).resolve().parent.parent
    md_dir = project_root / "data" / "markdowns"
    ingester = KnowledgeBaseIngester()
    ingester.ingest(md_dir, batch_size=64)

if __name__ == "__main__":
    main()