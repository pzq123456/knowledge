# 这个文件的主要功能是清理 Markdown 文件夹中的空文件，并为非空文件添加文件名作为一级标题（如果缺失）。
from pathlib import Path
from rich.console import Console
from rich.table import Table
from rich.prompt import Confirm
from rich.panel import Panel
from rich.progress import track

console = Console()

def process_markdown_files(target_dir: Path):
    """
    清理空文件并为非空文件添加文件名作为一级标题
    """
    if not target_dir.exists():
        console.print(f"[bold red]错误: 目录 {target_dir} 不存在[/bold red]")
        return

    # 1. 扫描所有 .md 文件
    all_md_files = list(target_dir.glob("*.md"))
    if not all_md_files:
        console.print(Panel("✨ 目录下没有发现任何 Markdown 文件。", style="yellow"))
        return

    empty_files = []
    task_files = [] # 需要处理标题的文件

    for md_path in all_md_files:
        # 检查是否为空
        if md_path.stat().st_size == 0:
            empty_files.append(md_path)
            continue
        
        content = md_path.read_text(encoding="utf-8").strip()
        if not content:
            empty_files.append(md_path)
        else:
            task_files.append(md_path)

    # 2. 处理空文件清理
    if empty_files:
        table = Table(title="🗑️ 发现空文件", show_header=True, header_style="bold magenta")
        table.add_column("文件名", style="cyan")
        for f in empty_files:
            table.add_row(f.name)
        console.print(table)

        if Confirm.ask(f"[bold red]确认删除这 {len(empty_files)} 个空文件吗？[/bold red]", default=False):
            for f in empty_files:
                f.unlink()
            console.print("[green]✅ 空文件清理完毕。[/green]\n")
        else:
            console.print("[blue]已跳过空文件清理。[/blue]\n")

    # 3. 为非空文件添加标题
    if task_files:
        console.print(f"[bold blue]📝 正在检查并修复 {len(task_files)} 个文档的标题...[/bold blue]")
        fix_count = 0
        
        for md_path in track(task_files, description="正在处理..."):
            try:
                # 读取内容
                original_content = md_path.read_text(encoding="utf-8")
                lines = original_content.splitlines()
                
                # 检查第一行是否已经是以 # 开头的标题
                first_line = ""
                for line in lines:
                    if line.strip(): # 找到第一个非空行
                        first_line = line.strip()
                        break
                
                # 如果第一行不是当前文件名的标题，则插入
                title_text = f"# {md_path.stem}"
                
                if not first_line.startswith("# "):
                    # 插入标题，并在标题后加两个换行
                    new_content = f"{title_text}\n\n{original_content.lstrip()}"
                    md_path.write_text(new_content, encoding="utf-8")
                    fix_count += 1
                elif first_line != title_text and first_line.startswith("# "):
                    # 如果已有标题但内容不符（可选逻辑：如果你希望强制修正标题）
                    # 这里保持沉默，只处理缺失标题的情况
                    pass
                    
            except Exception as e:
                console.print(f"[red]处理 {md_path.name} 时出错: {e}[/red]")

        # 4. 最终统计报告
        summary = Table.grid(padding=1)
        summary.add_column(style="bold green", justify="right")
        summary.add_column()
        summary.add_row("扫描文件总量:", f"{len(all_md_files)}")
        summary.add_row("清理空文件数:", f"{len(empty_files)}")
        summary.add_row("修复标题数量:", f"{fix_count}")
        summary.add_row("保持原样数量:", f"{len(task_files) - fix_count}")

        console.print(Panel(summary, title="📊 处理汇总", border_style="blue"))

def main():
    # 路径计算
    # 假设脚本位于 src/utils/process_md.py，调整 parent 数量以匹配你的 data 目录
    project_root = Path(__file__).resolve().parent.parent.parent
    markdown_dir = project_root / "data" / "markdowns"

    process_markdown_files(markdown_dir)

if __name__ == "__main__":
    main()