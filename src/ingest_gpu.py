# 带有 GPU 加速的知识库入库脚本 embadding 是用 PyTorch 实现的，而不再依赖原始的 onnxruntime。
import hashlib
import uuid
import logging
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer
from src.config import RAGConfig  # 引入配置

# 屏蔽不必要的日志
logging.getLogger("httpx").setLevel(logging.WARNING)
console = Console()

def generate_stable_id(content: str, file_name: str) -> str:
    """生成基于内容的稳定 UUID"""
    seed = f"{file_name}_{content}"
    hash_hex = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return str(uuid.UUID(hash_hex))

class KnowledgeBaseIngester:
    def __init__(self):
        # 建议：如果 RAGConfig 中有 db_path，此处应优先使用
        self.client = QdrantClient(path="local_qdrant_db")
        console.log(f"[cyan]正在加载 PyTorch 模型 ({RAGConfig.EMBEDDING_MODEL_ID})...[/cyan]")
        self.model = SentenceTransformer(RAGConfig.EMBEDDING_MODEL_ID)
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
        """预加载 ID 用于增量跳过"""
        try:
            # 注意：若数据量超过 10w，此方法需改为流式分页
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
        from src.chunker import DoclingChunker 
        chunker_tool = DoclingChunker() 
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
                chunks = chunker_tool.process_file(md_file)
                for chunk in chunks:
                    text = chunk.get("content", "")
                    if len(text.strip()) < 10: 
                        continue
                    
                    point_id = generate_stable_id(text, md_file.name)
                    
                    if point_id in self.existing_ids:
                        skip_count += 1
                        continue
                    
                    # --- 【核心修复：手动将 text 塞入 payload】 ---
                    # 确保在检索时，payload 包含正文内容字段 'content'
                    full_payload = {
                        "source": md_file.name,
                        "content": text,  # 显式存入正文
                        **chunk.get("metadata", {}) # 保留 Docling 提供的其他元数据
                    }

                    pending_chunks.append({
                        "id": point_id, 
                        "text": text, 
                        "payload": full_payload
                    })

                    # 达到批次大小则上传
                    if len(pending_chunks) >= batch_size:
                        self._process_and_upload(pending_chunks)
                        new_total_count += len(pending_chunks)
                        pending_chunks = []
                
                # 修复进度条推进位置：每处理完一个文件推进一次
                progress.advance(scan_task)

            # 处理剩余不足一个 Batch 的数据
            if pending_chunks:
                self._process_and_upload(pending_chunks)
                new_total_count += len(pending_chunks)
        
        self._print_report(len(md_files), new_total_count, skip_count)

    def _process_and_upload(self, chunk_data):
        """执行向量化并批量上传到 Qdrant"""
        texts = [item["text"] for item in chunk_data]
        # normalize_embeddings=True 配合 COSINE 距离效果更佳
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        
        points = []
        for i, item in enumerate(chunk_data):
            points.append(models.PointStruct(
                id=item["id"],
                # 必须指定命名向量 RAGConfig.VECTOR_NAME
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
    # 路径解析：建议执行前确保数据目录存在
    main_path = Path(__file__).resolve().parent.parent / "data" / "markdowns"
    
    if not main_path.exists():
        console.print(f"[red]错误: 路径 {main_path} 不存在！[/red]")
    else:
        # 执行前建议手动删除 local_qdrant_db 文件夹以确保数据一致性
        KnowledgeBaseIngester().ingest(main_path)