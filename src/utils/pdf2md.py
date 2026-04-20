import logging
import warnings
import gc
import sys
from pathlib import Path
from rich.console import Console
from rich.prompt import Confirm
import pikepdf  

# 屏蔽无关日志
warnings.filterwarnings("ignore")
for logger_name in ["docling", "RapidOCR", "pydantic", "pdfminer", "pypdfium2"]:
    logging.getLogger(logger_name).setLevel(logging.ERROR)

console = Console()

# 核心组件导入
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions
from docling.backend.pypdfium2_backend import PyPdfiumDocumentBackend # 导入稳健后端

def get_converter():
    """
    创建转换器实例。
    强制使用 PyPdfiumDocumentBackend 避开 Issue #3031 的 -1 页数 Bug。
    """
    pdf_opts = PdfPipelineOptions(
        accelerator_options=AcceleratorOptions(device=AcceleratorDevice.CUDA),
        ocr_options=RapidOcrOptions(backend="torch"),
        do_ocr=True, 
        do_table_structure=True
    )
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=pdf_opts,
                backend=PyPdfiumDocumentBackend  # 关键修复：切换后端
            )
        }
    )

def repair_pdf(input_path: Path) -> Path:
    """尝试通过重写 XREF 表修复损坏的 PDF"""
    repaired_path = input_path.with_suffix(".repaired.pdf")
    try:
        with pikepdf.open(input_path) as pdf:
            pdf.save(repaired_path)
        return repaired_path
    except Exception as e:
        console.log(f"[red]物理修复失败 {input_path.name}: {e}[/red]")
        return input_path

def process_pdfs():
    project_root = Path(__file__).resolve().parent.parent
    input_dir = project_root / "data" / "tmp" / "output"
    output_dir = project_root / "data" / "markdowns"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 扫描任务
    tasks = [
        p for p in input_dir.glob("*.pdf") 
        if not p.name.endswith(".repaired.pdf") and (
            not (output_dir / f"{p.stem}.md").exists() or 
            (output_dir / f"{p.stem}.md").stat().st_size == 0
        )
    ]

    if not tasks:
        console.print("[bold green]✨ 所有文件已是最新。[/bold green]")
        return

    console.print(f"[bold blue]🔍 待处理任务:[/bold blue] {len(tasks)} 个 PDF")
    if not Confirm.ask("确认开始批量处理?"): return

    # 初始化转换器
    converter = get_converter()
    success_count = 0
    fail_count = 0

    for idx, pdf_path in enumerate(tasks, 1):
        # 【防御性编程】定期重启转换器以彻底清空显存碎片，防止 bad_alloc
        if idx % 10 == 0:
            del converter
            gc.collect()
            converter = get_converter()

        status_text = f"[cyan]({idx}/{len(tasks)})[/cyan] 正在处理: [white]{pdf_path.name}[/white]"
        with console.status(status_text):
            current_file = pdf_path
            is_repaired = False
            
            try:
                # 尝试转换
                result = converter.convert(current_file, raises_on_error=False)
                
                # 如果依然报错，触发物理修复重试
                if result.errors:
                    console.log(f"[yellow]检测到结构异常，尝试修复修复中...[/yellow]")
                    current_file = repair_pdf(pdf_path)
                    is_repaired = True
                    result = converter.convert(current_file, raises_on_error=False)

                if result.errors:
                    console.log(f"[red]❌ 失败: {pdf_path.name} ({result.errors[0].error_message})[/red]")
                    fail_count += 1
                    continue

                # 导出结果
                md_text = result.document.export_to_markdown()
                if not md_text.strip():
                    console.log(f"[yellow]⚠ 警告: {pdf_path.name} 解析内容为空 (可能为纯图且 OCR 失败)[/yellow]")
                    fail_count += 1
                    continue

                # 最终写入
                (output_dir / f"{pdf_path.stem}.md").write_text(md_text, encoding="utf-8")
                success_count += 1
                console.log(f"[green]✔ 成功:[/green] {pdf_path.name}")

            except Exception as e:
                err_str = str(e)
                console.log(f"[bold red]💥 严重异常: {pdf_path.name} -> {err_str}[/bold red]")
                
                # 如果触发 C++ 层的 bad_alloc，强制重启环境
                if "bad_alloc" in err_str or "CUDA" in err_str:
                    console.log("[bold yellow]检测到系统资源耗尽，正在紧急重启转换引擎...[/bold yellow]")
                    del converter
                    gc.collect()
                    converter = get_converter()
                
                fail_count += 1
            finally:
                if is_repaired and current_file.exists():
                    try: current_file.unlink()
                    except: pass
                gc.collect()

    console.print(f"\n[bold green]🏁 任务结束！[/bold green]")
    console.print(f"✅ 成功: [bold green]{success_count}[/bold green] | ❌ 失败: [bold red]{fail_count}[/bold red]")

if __name__ == "__main__":
    try:
        process_pdfs()
    except KeyboardInterrupt:
        console.print("\n[bold yellow]👋 用户中断退出。[/bold yellow]")
        sys.exit(0)