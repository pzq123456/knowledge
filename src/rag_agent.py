import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.alibaba import AlibabaProvider

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.prompt import SYSTEM_PROMPT
from src.schema import RAGAnswer, SearchPlan
from src.config import RAGConfig

load_dotenv()

class RAGDeps:
    def __init__(self, debug: bool = False):
        base_path = Path(__file__).resolve().parent.parent
        db_path = base_path / RAGConfig.DB_PATH
        
        self.debug = debug
        self.client = QdrantClient(path=str(db_path))

        self.model = SentenceTransformer(RAGConfig.EMBEDDING_MODEL_ID)
        self.collection_name = RAGConfig.COLLECTION_NAME

qwen_model = OpenAIChatModel(
    model_name='qwen-plus', 
    provider=AlibabaProvider(
        api_key=os.getenv('DASHSCOPE_API_KEY'), # type: ignore
        base_url=os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    ),
)

technical_agent = Agent(
    model=qwen_model,
    output_type=RAGAnswer,
    deps_type=RAGDeps,
    system_prompt=SYSTEM_PROMPT
)

@technical_agent.tool
async def smart_knowledge_search(ctx: RunContext[RAGDeps], plan: SearchPlan) -> str:
    async def single_vector_search(query_text: str):
        query_vector = ctx.deps.model.encode(query_text, normalize_embeddings=True).tolist()
        
        return ctx.deps.client.query_points(
            collection_name=ctx.deps.collection_name,
            query=query_vector,
            using=RAGConfig.VECTOR_NAME,
            limit=5,
            with_payload=True
        )

    tasks = [single_vector_search(q) for q in plan.queries]
    all_results = await asyncio.gather(*tasks)

    unique_docs = {}
    
    for response in all_results:
        for point in response.points:
            doc_id = point.id
            if doc_id in unique_docs:
                continue

            payload = point.payload or {}

            content = payload.get("content", "").strip()
            source = payload.get("source", "未知来源")

            if len(content) < 15:
                continue

            unique_docs[doc_id] = f"[来源: {source}]\n{content}"

    if not unique_docs:
        if ctx.deps.debug:
            print(f"DEBUG: 检索完成，但未找到匹配片段。查询列表: {plan.queries}")
        return "未能在本地知识库中找到相关的技术文档。请尝试更换关键词搜索。"
        
    return "\n\n---\n\n".join(unique_docs.values())