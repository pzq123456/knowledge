import logging
import shutil
import comtypes.client
import gc
from pathlib import Path
from tqdm import tqdm
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Confirm

# 屏蔽 comtypes 繁琐日志
logging.getLogger("comtypes").setLevel(logging.WARNING)
console = Console()

class OfficeToPdfConverter:
    def __init__(self):
        self.word = None
        self.ppt = None

    def _init_word(self):
        if self.word is None:
            # 初始化 Word 并通过选项禁用可能的弹窗
            self.word = comtypes.client.CreateObject("Word.Application")
            self.word.Visible = False
            self.word.DisplayAlerts = 0 
        return self.word

    def _init_ppt(self):
        if self.ppt is None:
            self.ppt = comtypes.client.CreateObject("Powerpoint.Application")
            # PPT 不需要 Visible 属性控制，但 DisplayAlerts 有助于自动化
            self.ppt.DisplayAlerts = 1 
        return self.ppt

    def convert_file(self, input_path: Path, output_path: Path):
        ext = input_path.suffix.lower()
        abs_input = str(input_path.absolute())
        abs_output = str(output_path.absolute())

        if ext in ['.doc', '.docx']:
            word = self._init_word()
            # ConfirmConversions=False 避免弹出转换确认框
            doc = word.Documents.Open(abs_input, ReadOnly=True, ConfirmConversions=False)
            try:
                # 使用 ExportAsFixedFormat 替代 SaveAs，生成更规范的 PDF
                doc.ExportAsFixedFormat(
                    OutputFileName=abs_output,
                    ExportFormat=17,          # wdExportFormatPDF
                    OpenAfterExport=False,
                    OptimizeFor=0,            # wdExportOptimizeForPrint (确保元数据最全)
                    Range=0,                  # wdExportAllDocument
                    Item=7,                   # wdExportDocumentContent (排除修订标记干扰)
                    IncludeDocProps=True,
                    KeepIRM=True,
                    CreateBookmarks=1,        # wdExportCreateHeadingBookmarks
                    DocStructureTags=True,    # 关键：生成结构化标签，利于 Docling 识别表格
                    BitmapMissingFonts=True,
                    UseISO19005_1=True        # 关键：强制 PDF/A 兼容，解决页码元数据不一致
                )
            finally:
                doc.Close(0) # wdDoNotSaveChanges

        elif ext in ['.ppt', '.pptx']:
            ppt = self._init_ppt()
            # WithWindow=False 保持后台静默运行
            presentation = ppt.Presentations.Open(abs_input, WithWindow=False, ReadOnly=True)
            try:
                presentation.ExportAsFixedFormat(
                    Path=abs_output,
                    FixedFormatType=2,       # ppFixedFormatTypePDF
                    Intent=1,                # ppFixedFormatIntentPrint
                    FrameSlides=0,
                    HandoutOrder=1,
                    OutputType=1,            # ppPrintOutputSlides
                    PrintHiddenSlides=0,     # 关键：不打印隐藏页，防止逻辑页码冲突
                    IncludeDocProperties=True,
                    DocStructureTags=True    # 关键：辅助 Docling 识别幻灯片结构
                )
            finally:
                presentation.Close()

    def close(self):
        if self.word:
            try: self.word.Quit()
            except: pass
        if self.ppt:
            try: self.ppt.Quit()
            except: pass
        gc.collect()

def unify_to_pdf(input_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 扫描文件
    all_files = [f for f in input_dir.rglob("*") if f.is_file() and output_dir not in f.parents]
    
    tasks = {"convert": [], "copy": [], "skip": 0}

    for f in all_files:
        ext = f.suffix.lower()
        target_name = f"{f.stem}.pdf" if ext != ".pdf" else f.name
        target_path = output_dir / target_name

        # 幂等性检查：比较修改时间
        if target_path.exists() and f.stat().st_mtime <= target_path.stat().st_mtime + 1:
            tasks["skip"] += 1
            continue

        if ext in ['.doc', '.docx', '.ppt', '.pptx']:
            tasks["convert"].append(f)
        elif ext == '.pdf':
            tasks["copy"].append(f)

    # 2. 状态报告
    table = Table(title="🔍 分析报告", show_header=True, header_style="bold magenta")
    table.add_row("UP-TO-DATE", "跳过 (已是最新)", str(tasks["skip"]), style="dim")
    table.add_row("PENDING", "Office 稳健转换 (PDF/A)", str(len(tasks["convert"])), style="bold yellow")
    table.add_row("PENDING", "PDF 文件同步", str(len(tasks["copy"])), style="bold blue")
    console.print(table)

    if not tasks["convert"] and not tasks["copy"]:
        console.print(Panel("✅ 已经是最新状态。", style="bold green"))
        return

    if not Confirm.ask("是否开始同步？"): return

    converter = OfficeToPdfConverter()
    try:
        if tasks["convert"]:
            console.print(Panel.fit("🚀 正在通过 ExportAsFixedFormat 接口转换...", style="blue"))
            for f in tqdm(tasks["convert"], desc="核心转换", unit="file"):
                try:
                    converter.convert_file(f, output_dir / f"{f.stem}.pdf")
                except Exception as e:
                    console.print(f"[red]❌ 失败: {f.name}[/red] -> {e}")

        if tasks["copy"]:
            for f in tqdm(tasks["copy"], desc="同步 PDF", unit="file"):
                shutil.copy2(f, output_dir / f.name)

        console.print(Panel("✨ 增量同步完成！", style="bold green"))
    finally:
        converter.close()

if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    input_data_dir = project_root / "data" / "tmp"
    output_data_dir = input_data_dir / "output"
    unify_to_pdf(input_data_dir, output_data_dir)