import os
from typing import List
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.alibaba import AlibabaProvider
from qdrant_client import QdrantClient

load_dotenv()

class RAGAnswer(BaseModel):
    """结构化输出定义"""
    answer: str = Field(description="结合上下文给出的专业回答")
    sources: List[str] = Field(description="回答所依据的文档来源路径列表")
    confidence_score: float = Field(description="回答的置信度评分 0.0-1.0")

class RAGDeps:
    """依赖注入：管理向量数据库连接"""
    def __init__(self, collection_name: str = "smart_gate_kb"):
        # 准确定位数据库路径
        base_path = Path(__file__).resolve().parent.parent
        db_path = base_path / "local_qdrant_db"
        
        self.client = QdrantClient(path=str(db_path))
        # 显式设置模型，确保检索一致性
        self.client.set_model("BAAI/bge-small-zh-v1.5")
        self.collection_name = collection_name

    async def close(self):
        """显式关闭客户端，防止进程退出时的 ImportError"""
        if hasattr(self, 'client'):
            # 某些版本的 QdrantClient 不支持异步 close，需根据实际安装版本调整
            try:
                self.client.close()
            except Exception:
                pass

# 配置通义千问模型 (Qwen-Max)
qwen_model = OpenAIChatModel(
    model_name='qwen-max', 
    provider=AlibabaProvider(
        api_key=os.getenv('DASHSCOPE_API_KEY'), # type: ignore
        base_url=os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    ),
)

# 定义 Agent
rag_agent = Agent(
    model=qwen_model,
    output_type=RAGAnswer,
    retries=3,
    deps_type=RAGDeps,
    system_prompt=(
        "你是一个专业的智能道闸系统技术支持。你必须调用 `call_qdrant_search` 工具"
        "检索知识库来获取准确参数。如果知识库中没有信息，请如实告知，不要造假。"
    )
)

@rag_agent.tool
async def call_qdrant_search(ctx: RunContext[RAGDeps], query: str) -> str:
    """调用 Qdrant 向量数据库检索相关文档片段"""
    try:
        # Pydantic AI 会捕获此处的调用并生成 function_tool_call 事件
        results = ctx.deps.client.query(
            collection_name=ctx.deps.collection_name,
            query_text=query,
            limit=3
        )
        
        if not results:
            return "知识库未命中相关内容。"
        
        context_chunks = []
        for res in results:
            # 鲁棒地提取元数据
            metadata = getattr(res, 'metadata', {})
            source = metadata.get('source', '未知文档')
            path = metadata.get('path', '未知路径')
            content = getattr(res, 'document', str(res))
            
            context_chunks.append(
                f"【来源文件】: {source}\n"
                f"【章节路径】: {path}\n"
                f"【核心内容】: {content}"
            )
        
        return "\n\n---\n\n".join(context_chunks)
    except Exception as e:
        return f"检索过程中发生严重错误: {str(e)}"