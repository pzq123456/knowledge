import os
from pathlib import Path
from typing import List, Dict, Any
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

class DoclingChunker:
    def __init__(self, model_name: str = "BAAI/bge-small-zh-v1.5"):
        # 初始化转换器和分块器
        self.converter = DocumentConverter()
        self.chunker = HybridChunker(
            tokenizer=model_name, # type: ignore
            merge_peers=True
        )

    def process_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """核心切片函数：只负责处理路径并返回结构化 Chunk 数据"""
        if not file_path.exists():
            raise FileNotFoundError(f"无法找到文件: {file_path}")

        # 1. 转换文档
        result = self.converter.convert(file_path)
        doc = result.document

        # 2. 执行分块
        chunks = list(self.chunker.chunk(doc))
        
        processed_chunks = []
        for chunk in chunks:
            # 提取标题路径
            raw_headings = getattr(chunk.meta, "headings", [])
            heading_list = [h if isinstance(h, str) else getattr(h, "text", "") for h in raw_headings]
            
            # 组装数据结构
            processed_chunks.append({
                "content": self.chunker.contextualize(chunk),
                "heading_path": " > ".join(heading_list) if heading_list else "Root",
                "metadata": {
                    "source": file_path.name,
                    "element_count": len(getattr(chunk.meta, "doc_items", []))
                }
            })
        
        return processed_chunks

def display_chunks(file_name: str, chunks: List[Dict[str, Any]], limit: int = 3):
    """结果展示函数：负责格式化打印预览"""
    print(f"\n" + "="*60)
    print(f"--- 文件: {file_name} ---")
    print(f"成功切分出 {len(chunks)} 个块。")
    print("="*60 + "\n")

    for i, chunk in enumerate(chunks[:limit]):
        print(f"### Chunk {i+1} ###")
        print(f"【语义路径】: {chunk['heading_path']}")
        print(f"【包含元素】: {chunk['metadata']['element_count']}")
        print(f"【内容预览】:\n{chunk['content'][:300]}...") # 预览前300字
        print("-" * 40)

def main():
    # 1. 统一路径管理
    base_dir = Path(__file__).resolve().parent.parent
    md_dir = base_dir / "data" / "markdowns"
    
    # 待处理的文件列表
    target_files = [
        "HK_SSP13_Smart+Barrier+Gate+Platform_2025.4_20250428193226_AI_Enhanced.md",
        "Proposal+of+Smart+Gate+Management+System_Revision+1_Refined.md"
    ]

    # 2. 初始化执行器
    my_chunker = DoclingChunker()

    # 3. 循环处理
    for file_name in target_files:
        file_path = md_dir / file_name
        try:
            chunks = my_chunker.process_file(file_path)
            display_chunks(file_name, chunks, limit=2)
        except Exception as e:
            print(f"处理文件 {file_name} 时出错: {e}")

if __name__ == "__main__":
    main()