import os
import asyncio
import httpx
from dotenv import load_dotenv

from pydantic_ai import Agent, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.alibaba import AlibabaProvider
from qdrant_client import AsyncQdrantClient

from src.prompt import SYSTEM_PROMPT
from src.schema import RAGAnswer, SearchPlan
from src.config import RAGConfig

load_dotenv()

class RAGDeps:
    def __init__(self, debug: bool = False):
        self.debug = debug
        self.client = AsyncQdrantClient(url=RAGConfig.QDRANT_HOST)
        self.collection_name = RAGConfig.COLLECTION_NAME

        self.http_client = httpx.AsyncClient(
            timeout=20.0,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5)
        )

    async def get_embedding(self, text: str) -> list[float]:
        response = await self.http_client.post(
            RAGConfig.EMBEDDING_API_URL, 
            json={"inputs": text}
        )
        response.raise_for_status()
        
        data = response.json()

        if isinstance(data, list) and len(data) > 0:
            first_element = data[0]
            if isinstance(first_element, list):
                return [float(x) for x in first_element]
            return [float(x) for x in data]
            
        raise ValueError(f"Invalid embedding format received: {type(data)}")

qwen_model = OpenAIChatModel(
    model_name='qwen-plus', 
    provider=AlibabaProvider(
        api_key=os.getenv('DASHSCOPE_API_KEY') or '',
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
        try:
            query_vector = await ctx.deps.get_embedding(query_text)
            return await ctx.deps.client.query_points(
                collection_name=ctx.deps.collection_name,
                query=query_vector,
                using=RAGConfig.VECTOR_NAME,
                limit=5,
                with_payload=True
            )
        except Exception as e:
            if ctx.deps.debug:
                print(f"Search Error: {e}")
            return None

    tasks = [single_vector_search(q) for q in plan.queries]
    all_results = await asyncio.gather(*tasks)

    unique_docs = {}
    for response in all_results:
        if not response: continue
        for point in response.points:
            if point.id in unique_docs: continue
            
            payload = point.payload or {}
            content = payload.get("content", "").strip()
            source = payload.get("source", "未知来源")
            
            if len(content) >= 15:
                unique_docs[point.id] = f"[来源: {source}]\n{content}"

    if not unique_docs:
        return "未能在远程知识库中找到相关的技术文档。"
        
    return "\n\n---\n\n".join(unique_docs.values())