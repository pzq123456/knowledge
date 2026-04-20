# 检查向量数据库的状态

from pathlib import Path
from qdrant_client import QdrantClient
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

# 基础路径配置
base_path = Path(__file__).resolve().parent.parent.parent
db_path = base_path / "local_qdrant_db"

console = Console()

def inspect_qdrant():
    console.print(Panel(f"🔍 [bold cyan]Qdrant 数据库状态检查[/bold cyan]\n[dim]路径: {db_path}[/dim]", expand=False))

    # 1. 检查路径
    if not db_path.exists():
        console.print(f"[bold red]错误:[/bold red] 找不到数据库目录: {db_path}")
        return

    try:
        # 初始化客户端 (Local 模式)
        client = QdrantClient(path=str(db_path))
        
        # 2. 获取集合列表
        collections_response = client.get_collections()
        collections = collections_response.collections

        if not collections:
            console.print("[yellow]⚠️ 数据库中尚未创建任何集合。[/yellow]")
            return

        # 3. 总体概览表格
        table = Table(title="Qdrant 集合概览", show_header=True, header_style="bold magenta")
        table.add_column("集合名称", style="cyan")
        table.add_column("状态", justify="center")
        table.add_column("点数量 (Points)", justify="right", style="green")
        table.add_column("向量维度", justify="center")
        table.add_column("段数量 (Segments)", justify="right")

        for col in collections:
            info = client.get_collection(collection_name=col.name)
            
            # 兼容性获取维度
            vector_config = info.config.params.vectors
            dim = getattr(vector_config, 'size', "Multiple")
            dist = getattr(vector_config, 'distance', "N/A")

            table.add_row(
                col.name,
                f"✅ {info.status}",
                f"{info.points_count:,}",
                f"{dim} ({dist})",
                str(info.segments_count)
            )

        console.print(table)

        # 4. 详细存储统计
        for col in collections:
            info = client.get_collection(collection_name=col.name)
            console.print(f"\n[bold]📌 集合 '{col.name}' 的存储详情:[/bold]")
            
            # 使用 getattr 安全获取字段，解决版本兼容性问题
            # 尝试获取 indexed_vectors_count (新版) 或 indexed_points_count (旧版)
            indexed_count = getattr(info, 'indexed_vectors_count', 
                                   getattr(info, 'indexed_points_count', 0))
            
            detail_table = Table(show_header=False, box=None)
            detail_table.add_row("优化状态:", f"[bold yellow]{info.optimizer_status}[/bold yellow]")
            detail_table.add_row("已索引向量:", f"[green]{indexed_count:,}[/green]")
            detail_table.add_row("总点数:", f"{info.points_count:,}")
            detail_table.add_row("Payload 索引:", str(list(info.payload_schema.keys()) if info.payload_schema else "None"))
            
            console.print(detail_table)

    except Exception as e:
        console.print(f"[bold red]❌ 读取数据库时发生异常:[/bold red]\n{str(e)}")

if __name__ == "__main__":
    inspect_qdrant()