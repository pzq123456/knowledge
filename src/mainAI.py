import asyncio
import logging
import io
from pathlib import Path
from typing import Any, Optional

# Docling 核心导入
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc.document import (
    DoclingDocument, 
    PictureItem, 
    PictureMeta,
    DescriptionMetaField
)

# 序列化相关导入
from docling_core.transforms.serializer.base import BaseDocSerializer, SerializationResult
from docling_core.transforms.serializer.common import create_ser_result
from docling_core.transforms.serializer.markdown import (
    MarkdownDocSerializer, 
    MarkdownPictureSerializer,
    MarkdownParams,
)

from typing_extensions import override
from src.agents import refine_image_info

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- 1. 自定义渲染器 ---
class MyAIPictureSerializer(MarkdownPictureSerializer):
    @override
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: BaseDocSerializer,
        doc: DoclingDocument,
        separator: Optional[str] = None,
        **kwargs: Any,
    ) -> SerializationResult:
        # 手动提取我们注入的信息
        if item.meta and item.meta.description:
            ai_text = item.meta.description.text
            # 仅在这里输出一次 AI 分析内容
            markdown_text = (
                # f"\n\n![AI_ANALYZED_IMAGE]({item.self_ref})\n\n"
                f"{ai_text}\n"
            )
        else:
            markdown_text = ""

        return create_ser_result(text=markdown_text, span_source=item)

# --- 2. 主处理函数 ---
async def process_pdf_document(pdf_path: Path, output_dir: Path):
    pipeline_options = PdfPipelineOptions()
    pipeline_options.generate_picture_images = True
    
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )

    logger.info(f"🧐 正在解析文档: {pdf_path.name}")
    result = converter.convert(pdf_path)
    doc = result.document

    ai_processed = False
    for item, _level in doc.iterate_items():
        if ai_processed:
            break
        if isinstance(item, PictureItem):
            image_obj = item.get_image(doc)
            if not image_obj:
                continue
            width, height = image_obj.size
            if width > 200 and height > 200:
                logger.info(f"🤖 发现大图，调用 AI 分析...")
                try:
                    img_byte_arr = io.BytesIO()
                    image_obj.save(img_byte_arr, format='PNG')
                    ai_info = await refine_image_info(img_byte_arr.getvalue())
                    
                    if item.meta is None:
                        item.meta = PictureMeta()
                    
                    combined_text = (
                        f"**图注摘要**：{ai_info.caption}\n\n"
                        f"**详细分析**：\n{ai_info.detailed_analysis}"
                    )
                    item.meta.description = DescriptionMetaField(text=combined_text)
                    ai_processed = True
                except Exception as e:
                    logger.error(f"❌ AI 分析出错: {e}")
    
    params = MarkdownParams(
        blocked_meta_names={"description"},
        image_placeholder="", 
    )

    doc_serializer = MarkdownDocSerializer(
        doc=doc,
        picture_serializer=MyAIPictureSerializer(),
        params=params
    )
    
    final_md_result = doc_serializer.serialize()
    
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{pdf_path.stem}_Fixed_V3.md"
    output_file.write_text(final_md_result.text, encoding="utf-8")
    
    logger.info(f"✨ 处理完成！文件保存至: {output_file}")

if __name__ == "__main__":
    target = Path(r"data/tmp/tmp/HK_SSP13_Smart+Barrier+Gate+Platform_2025.4_20250428193226.pdf")
    output = Path("data/markdowns")
    asyncio.run(process_pdf_document(target, output))