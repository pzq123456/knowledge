import logging
from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter, PdfFormatOption

from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions


# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def convert_pdf_to_md(source_paths, output_dir):
    # 1. 明确配置加速器为 CUDA
    accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CUDA)

    pipeline_options = PdfPipelineOptions()
    pipeline_options.accelerator_options = accelerator_options # 绑定加速器
    
    # 2. 关键：OCR 引擎必须指定为 torch 后端才能用 GPU
    pipeline_options.ocr_options = RapidOcrOptions(
        backend="torch", 
    )
    
    pipeline_options.do_ocr = True
    pipeline_options.do_table_structure = True

    # 3. 初始化转换器
    converter = DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )
    # 4. 循环处理文件
    for file_path in source_paths:
        if not file_path.exists():
            logger.warning(f"跳过：文件不存在 -> {file_path}")
            continue

        try:
            logger.info(f"正在处理: {file_path.name}")
            
            # 执行转换
            result = converter.convert(file_path)
            
            # 导出 Markdown
            md_content = result.document.export_to_markdown()
            
            # 构造保存路径
            output_path = output_dir / f"{file_path.stem}.md"
            output_path.write_text(md_content, encoding="utf-8")
            
            logger.info(f"成功导出: {output_path}")

        except Exception as e:
            logger.error(f"处理文件 {file_path.name} 时出错: {e}")

def main():
    # 待转换的文件列表
    input_files = [
        Path(r"data/tmp/tmp/HK_SSP13_Smart+Barrier+Gate+Platform_2025.4_20250428193226.pdf"),
        Path(r"data/tmp/tmp/Proposal+of+Smart+Gate+Management+System_Revision+1.pdf")
    ]
    
    # 目标目录
    markdown_output = Path("data/markdowns")

    # 调用封装好的函数
    convert_pdf_to_md(input_files, markdown_output)

if __name__ == "__main__":
    main()