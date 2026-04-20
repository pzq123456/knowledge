# src\rag_agent.py
import os
import asyncio
from pathlib import Path
from typing import List
from dotenv import load_dotenv

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.alibaba import AlibabaProvider

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from src.config import RAGConfig

load_dotenv()

class SearchPlan(BaseModel):
    reasoning: str = Field(description="搜索逻辑说明")
    queries: List[str] = Field(description="发散性的查询词列表")

class RAGAnswer(BaseModel):
    answer: str = Field(description="基于文档给出的专业解答")
    sources: List[str] = Field(description="参考的文档来源列表")
    confidence_score: float = Field(description="回答的置信度评分 0.0-1.0")

class RAGDeps:
    def __init__(self, debug: bool = False):
        base_path = Path(__file__).resolve().parent.parent
        db_path = base_path / "local_qdrant_db"
        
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
    system_prompt = (
        "You are a friendly and helpful customer support assistant for an enterprise smart barrier system.\n"
        "Our company is Engineering Survey and Geophysics Limited in Hong Kong"
    )
)

@technical_agent.tool
async def smart_knowledge_search(ctx: RunContext[RAGDeps], plan: SearchPlan) -> str:
    async def single_vector_search(query_text: str):
        query_vector = ctx.deps.model.encode(query_text, normalize_embeddings=True).tolist()
        return ctx.deps.client.query_points(
            collection_name=ctx.deps.collection_name,
            query=query_vector,
            using=RAGConfig.VECTOR_NAME,
            limit=3,
            with_payload=True
        )

    tasks = [single_vector_search(q) for q in plan.queries]
    all_results = await asyncio.gather(*tasks)

    unique_docs = {}
    for response in all_results:
        for point in response.points:
            payload = point.payload or {}
            source = payload.get("source", "未知文档")
            content = payload.get("content") or payload.get("text")
            if not content:
                str_fields = [v for k, v in payload.items() if isinstance(v, str) and k != "source"]
                content = max(str_fields, key=len) if str_fields else str(payload)

            doc_id = hash(str(content))
            if doc_id not in unique_docs:
                unique_docs[doc_id] = f"[来源: {source}]\n{content}"

    if not unique_docs:
        return "No relevant documents found."
        
    return "\n\n---\n\n".join(unique_docs.values())