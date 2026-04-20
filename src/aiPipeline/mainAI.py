import asyncio
import logging
import io
import hashlib
import warnings
from pathlib import Path
from typing import List, Set

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn, MofNCompleteColumn
from rich.panel import Panel
from rich.theme import Theme

from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc.document import PictureItem, PictureMeta, DescriptionMetaField, TextItem
from docling_core.transforms.serializer.markdown import MarkdownDocSerializer, MarkdownPictureSerializer, MarkdownParams
from typing_extensions import override

from aiPipeline.agents import refine_image_info

# =================================================================
# 1. 初始化
# =================================================================
def silence_the_world():
    logging.getLogger().setLevel(logging.ERROR)
    loggers_to_mute = ["docling", "docling_core", "httpx", "onnxruntime", "rapidocr", "pypdf"]
    for logger_name in loggers_to_mute:
        l = logging.getLogger(logger_name)
        l.setLevel(logging.ERROR)
        l.propagate = False
    warnings.filterwarnings("ignore")

silence_the_world()
console = Console(theme=Theme({"info": "cyan", "warning": "yellow", "error": "red", "success": "green"}))

# =================================================================
# 2. 增强型空间与逻辑过滤
# =================================================================
def is_meaningful_content(item, doc) -> bool:
    """
    通用内容过滤器：
    通过坐标系统（Bounding Box）判断元素是否属于“正文区”。
    PDF 坐标通常从左下角(0,0)到右上角(W,H)，或者左上角到右下角。
    Docling 的 bbox 属性通常包含 [l, t, r, b]。
    """
    if not hasattr(item, 'prov') or not item.prov:
        return True
    
    prov = item.prov[0]
    page = doc.pages[prov.page_no]
    p_height = page.size.height
    bbox = prov.bbox  # [left, top, right, bottom]
    
    # 核心策略：定义页面的边缘“缓冲区”（Margins）
    # 顶部 10% 和底部 8% 视为装饰区（页眉页脚、页码、Logo）
    top_margin_limit = p_height * 0.10
    bottom_margin_limit = p_height * 0.08
    
    # 获取元素的垂直中心点或边界
    # 在 Docling 坐标系中，t(top) 通常是较小值，b(bottom) 是较大值（若 0 在顶部）
    # 或者相反。我们根据比例来计算最为稳健：
    y_center = (bbox.t + bbox.b) / 2
    
    # 过滤逻辑：如果在页面的极端边缘，则排除
    if y_center < top_margin_limit or y_center > (p_height - bottom_margin_limit):
        return False
        
    # 如果是图片，额外检查物理尺寸
    if isinstance(item, PictureItem):
        image_obj = item.get_image(doc)
        if image_obj:
            w, h = image_obj.size
            # 过滤掉过小（图标）或过于扁平（分割线）的图片
            if (w * h) < 6000 or max(w/h, h/w) > 10:
                return False
                
    return True

# =================================================================
# 3. 自定义序列化器：拦截页眉页脚文字
# =================================================================
class MyAIPictureSerializer(MarkdownPictureSerializer):
    @override
    def serialize(self, *, item, doc_serializer, doc, separator=None, **kwargs):
        # 如果图片未通过空间过滤，它根本不会有描述，此处返回空
        if item.meta and item.meta.description:
            return create_ser_result(text=f"\n{item.meta.description.text}\n", span_source=item)
        return create_ser_result(text="", span_source=item)

from docling_core.transforms.serializer.common import create_ser_result

# =================================================================
# 4. 核心处理流程
# =================================================================
async def process_pdf_document(pdf_path: Path, output_dir: Path):
    # --- 步骤 1: 高精度解析 ---
    with console.status(f"[bold info]🔍 正在深度解析文档结构: {pdf_path.name}...[/bold info]"):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_picture_images = True
        # 即使无法直接设置根属性，启用表格结构识别能显著提高坐标计算的准确性
        pipeline_options.do_table_structure = True
        
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
        )
        result = converter.convert(pdf_path)
        doc = result.document

    # --- 步骤 2: 智能清洗数据栈 ---
    pending_items: List[PictureItem] = []
    image_data_list = []
    processed_hashes: Set[str] = set()

    # 我们通过 iterate_items 遍历并手动标记需要删除的“垃圾”内容
    for item, _ in doc.iterate_items():
        # 如果是文字项且位于页眉页脚区，我们可以通过将其 text 置空来静默过滤
        if isinstance(item, TextItem):
            if not is_meaningful_content(item, doc):
                # 这种方式可以在不破坏文档结构的前提下，让页眉页脚文字在 Markdown 中消失
                item.text = "" 

        # 如果是图片项，进行多维过滤和去重
        elif isinstance(item, PictureItem):
            if not is_meaningful_content(item, doc):
                continue
                
            image_obj = item.get_image(doc)
            if image_obj:
                img_byte_arr = io.BytesIO()
                # 统一转 RGB 并压缩，减小 LLM 处理负担
                image_obj.convert("RGB").save(img_byte_arr, format='JPEG', quality=85)
                img_bytes = img_byte_arr.getvalue()
                
                # MD5 指纹去重：解决不同页码引用同一 Logo 的问题
                img_hash = hashlib.md5(img_bytes).hexdigest()
                if img_hash in processed_hashes:
                    continue
                
                processed_hashes.add(img_hash)
                image_data_list.append(img_bytes)
                pending_items.append(item)

    if not pending_items:
        console.print(f"[warning]⚠ 未发现有效图片，已自动过滤装饰性元素。[/warning]")
    else:
        # --- 步骤 3: 异步并发 AI 分析 ---
        semaphore = asyncio.Semaphore(5)
        async def wrapped_task(img_bytes, progress, task_id):
            async with semaphore:
                try:
                    res = await refine_image_info(img_bytes)
                    progress.update(task_id, advance=1)
                    return res
                except Exception as e:
                    progress.update(task_id, advance=1)
                    return None

        with Progress(
            SpinnerColumn(),
            TextColumn("[bold cyan]{task.description}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True
        ) as progress:
            task_id = progress.add_task("🖼️ 正在调用 AI 分析有效图片", total=len(pending_items))
            coros = [wrapped_task(img, progress, task_id) for img in image_data_list]
            results = await asyncio.gather(*coros)

        # 结果回填
        for item, res in zip(pending_items, results):
            if res:
                if item.meta is None: item.meta = PictureMeta()
                item.meta.description = DescriptionMetaField(
                    text=f"**图片内容概览**：{res.caption}\n\n**专家级详细分析**：\n{res.detailed_analysis}"
                )

    # --- 步骤 4: 最终 Markdown 渲染 ---
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{pdf_path.stem}_Refined.md"
    
    with console.status("[bold info]💾 正在序列化最终文档...[/bold info]"):
        # 这里的 params 保持简洁，因为我们已经在内存中通过修改 doc 逻辑清洗了内容
        params = MarkdownParams(
            blocked_meta_names={"description"},
            image_placeholder=""
        )
        
        doc_serializer = MarkdownDocSerializer(
            doc=doc, 
            picture_serializer=MyAIPictureSerializer(), 
            params=params
        )
        # 序列化结果会反映我们对 item.text = "" 的修改
        output_file.write_text(doc_serializer.serialize().text, encoding="utf-8")

    console.print(Panel(
        f"[success]✅ 智能处理完成！[/success]\n"
        f"📄 [bold]输入文件:[/bold] {pdf_path.name}\n"
        f"🖼️ [bold]分析图片:[/bold] {len(pending_items)} 张\n"
        f"💾 [bold]输出路径:[/bold] {output_file.absolute()}",
        title="[bold magenta]处理报告[/bold magenta]",
        border_style="cyan"
    ))

if __name__ == "__main__":
    # 请确保路径正确
    target = Path(r"data/tmp/tmp/Proposal+of+Smart+Gate+Management+System_Revision+1.pdf")
    output = Path("data/markdowns")
    if target.exists():
        try:
            asyncio.run(process_pdf_document(target, output))
        except Exception as e:
            console.print(f"[error]❌ 运行时发生异常: {e}[/error]")