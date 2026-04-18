import hashlib
import uuid
import logging
from pathlib import Path
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from qdrant_client import QdrantClient, models

# 屏蔽无关日志
logging.getLogger("httpx").setLevel(logging.WARNING)
console = Console()

def generate_stable_id(content: str, file_name: str) -> str:
    """生成基于内容的稳定 UUID"""
    seed = f"{file_name}_{content}"
    hash_hex = hashlib.md5(seed.encode("utf-8")).hexdigest()
    return str(uuid.UUID(hash_hex))

class KnowledgeBaseIngester:
    def __init__(self, collection_name="smart_gate_kb"):
        # 1. 初始化客户端
        # CPU 模式下 batch_size 不宜过大，32-64 通常较为稳健
        self.client = QdrantClient(
            path="local_qdrant_db",
            local_inference_batch_size=64  
        )
        self.collection_name = collection_name
        
        # 2. 配置 CPU 并行加速
        # 移除 CUDAExecutionProvider，确保只使用 CPU
        self.client.set_model(
            "BAAI/bge-small-zh-v1.5", 
            providers=["CPUExecutionProvider"]
        )
        
        self._ensure_collection_exists()
        self.existing_ids = set()
        self._load_existing_ids()

    def _ensure_collection_exists(self):
        """确保 Qdrant 中存在对应的集合"""
        try:
            if not self.client.collection_exists(self.collection_name):
                console.log(f"[yellow]集合 {self.collection_name} 不存在，正在初始化...[/yellow]")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=models.VectorParams(
                        size=512, 
                        distance=models.Distance.COSINE
                    )
                )
                console.log(f"[green]集合 {self.collection_name} 创建成功。[/green]")
        except Exception as e:
            console.log(f"[red]创建集合失败: {e}[/red]")

    def _load_existing_ids(self):
        """预加载已有的 IDs"""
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

    def ingest(self, md_dir: Path, batch_limit=200):
        """解析并使用 CPU 推理"""
        from src.chunker import DoclingChunker 
        chunker_tool = DoclingChunker() 
        
        md_files = list(md_dir.glob("*.md"))
        if not md_files:
            console.print("[bold red]❌ 未找到 Markdown 文件。[/bold red]")
            return

        new_total_count = 0
        skip_count = 0
        points_to_upload = []

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeElapsedColumn(),
            console=console
        ) as progress:
            
            scan_task = progress.add_task("[cyan]解析文档...", total=len(md_files))
            
            for md_file in md_files:
                progress.update(scan_task, description=f"[cyan]解析中: {md_file.name}")
                chunks = chunker_tool.process_file(md_file)
                
                for chunk in chunks:
                    text = chunk["content"]
                    if len(text.strip()) < 10: continue

                    point_id = generate_stable_id(text, md_file.name)
                    if point_id in self.existing_ids:
                        skip_count += 1
                        continue

                    points_to_upload.append(
                        models.PointStruct(
                            id=point_id,
                            vector=models.Document(
                                text=text,
                                model="BAAI/bge-small-zh-v1.5",
                                options={
                                    "lazy_load": True,
                                    "cuda": False  # 明确关闭 GPU 标志
                                }
                            ),
                            payload={
                                "source": md_file.name,
                                "heading": chunk.get("heading_path", "root"),
                                **chunk.get("metadata", {})
                            }
                        )
                    )

                    if len(points_to_upload) >= batch_limit:
                        progress.update(scan_task, description="[bold blue]⚙️ CPU 正在进行并行向量化...")
                        self._upload_batch(points_to_upload)
                        new_total_count += len(points_to_upload)
                        points_to_upload = []
                
                progress.advance(scan_task)

            # 扫尾
            if points_to_upload:
                self._upload_batch(points_to_upload)
                new_total_count += len(points_to_upload)

        self._print_report(len(md_files), new_total_count, skip_count)

    def _upload_batch(self, points):
        """上传批次数据"""
        if not points: return
        # CPU 模式下，parallel 数量可以根据你的 CPU 核心数进行调整（通常 4-8 即可）
        self.client.upload_points(
            collection_name=self.collection_name,
            points=points,
            parallel=4,  
            wait=True
        )
        self.existing_ids.update({str(p.id) for p in points})

    def _print_report(self, file_count, new_chunks, skip_count):
        table = Table(title="📈 CPU 入库总结", header_style="bold cyan")
        table.add_row("扫描文档", str(file_count))
        table.add_row("新增片段", f"[green]{new_chunks}[/green]")
        table.add_row("跳过片段", f"[yellow]{skip_count}[/yellow]")
        table.add_row("总规模", str(len(self.existing_ids)))
        console.print(table)

def main():
    project_root = Path(__file__).resolve().parent.parent
    md_dir = project_root / "data" / "markdowns"
    
    if not md_dir.exists():
        console.print(f"[red]错误: 目录 {md_dir} 不存在[/red]")
        return

    ingester = KnowledgeBaseIngester()
    # CPU 推理较慢，batch_limit 维持在 200 左右可以获得较好的进度条反馈
    ingester.ingest(md_dir, batch_limit=200)

if __name__ == "__main__":
    main()