import os
from pathlib import Path
import time
import asyncio
from typing import List
from datetime import datetime

from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext, UsageLimits 
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.alibaba import AlibabaProvider
from qdrant_client import QdrantClient
from dotenv import load_dotenv

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# 加载环境变量
load_dotenv()

console = Console()

base_path = Path(__file__).resolve().parent.parent
db_path = base_path / "local_qdrant_db"

# --- 1. 数据结构定义 ---

class SearchPlan(BaseModel):
    """搜索计划：包含多个维度的查询词以提高召回率"""
    reasoning: str = Field(description="为什么要生成这些查询词？基于什么搜索策略？")
    queries: List[str] = Field(description="发散性的查询词列表，包含专业术语、描述性长句、英文翻译等")

class RAGAnswer(BaseModel):
    """RAG 回答结果的结构化定义"""
    answer: str = Field(description="结合上下文给出的专业回答，必须使用中文")
    sources: List[str] = Field(description="回答所依据的文档来源路径列表")
    confidence_score: float = Field(description="回答的置信度评分 0.0-1.0")

# --- 2. 依赖注入定义 ---

class RAGDeps:
    """封装 Qdrant 客户端和配置"""
    def __init__(self, collection_name: str = "smart_gate_kb"):
        self.collection_name = collection_name
        start_init = time.time()
        self.client = QdrantClient(path=str(db_path))
        self.client.set_model("BAAI/bge-small-zh-v1.5")
        self.init_time = time.time() - start_init

# --- 3. 配置模型 ---

qwen_model = OpenAIChatModel(
    model_name='qwen-plus', 
    provider=AlibabaProvider(
        api_key=os.getenv('DASHSCOPE_API_KEY'), # type: ignore
        base_url=os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')
    ),
)

# --- 4. 定义 Agent (引入启发式 Prompt) ---

rag_agent = Agent(
    model=qwen_model,
    output_type=RAGAnswer,
    deps_type=RAGDeps,
    system_prompt=(
        "You are a technical expert for smart gate systems. "
        "### SEARCH STRATEGY ###\n"
        "1. Always use 'smart_knowledge_search' to find information.\n"
        "2. BE HEURISTIC: Do not just use simple keywords. Your search plan should include:\n"
        "   - Formal Chinese technical terms.\n"
        "   - Descriptive sentences (Hypothetical answers).\n"
        "   - Industry-standard English terms (e.g., 'barrier gate troubleshooting').\n"
        "3. ONE-SHOT SEARCH: Try to get all necessary info in ONE tool call by providing a diverse search plan.\n"
        "4. If results are empty, provide a professional response based on expertise but mark confidence lower.\n\n"
        "### OUTPUT ###\n"
        "- Format: Strict JSON.\n"
        "- Language: Answer in Chinese."
    )
)

# --- 5. 工具函数：支持并发并发 Multi-Query ---

async def single_search(client, collection, query: str):
    """单次向量检索的封装"""
    # 修复 DeprecationWarning，使用 query 暂且可行，若要更新可改为 query_points
    return client.query(
        collection_name=collection,
        query_text=query,
        limit=2 # 每个查询词取前2个最相关的
    )

@rag_agent.tool
async def smart_knowledge_search(ctx: RunContext[RAGDeps], plan: SearchPlan) -> str:
    """
    智能启发式检索工具。通过多维度的查询计划一次性获取高质量背景知识。
    """
    tool_start = time.time()
    console.print(f"[bold yellow]  >> [启发式搜索启动][/bold yellow]")
    console.print(f"     [dim]策略: {plan.reasoning}[/dim]")
    console.print(f"     [dim]词库: {', '.join(plan.queries)}[/dim]")
    
    # 并发执行所有查询词
    tasks = [single_search(ctx.deps.client, ctx.deps.collection_name, q) for q in plan.queries]
    
    search_start = time.time()
    try:
        search_results_list = await asyncio.gather(*tasks)
    except Exception as e:
        return f"检索失败: {str(e)}"
    
    search_elapsed = time.time() - search_start
    
    # 合并结果并去重 (根据文档内容去重)
    unique_contents = {}
    for results in search_results_list:
        for res in results:
            content_hash = hash(res.document)
            if content_hash not in unique_contents:
                source = res.metadata.get('source', 'Unknown')
                unique_contents[content_hash] = f"FROM {source}:\n{res.document}"
    
    final_context = "\n\n---\n\n".join(unique_contents.values())
    
    tool_total_elapsed = time.time() - tool_start
    status = f"命中 {len(unique_contents)} 条唯一信息" if unique_contents else "知识库未命中"
    console.print(f"  [green]>> [工具结果][/green] {status} (并发检索耗时: {search_elapsed:.2f}s, 总耗时: {tool_total_elapsed:.2f}s)")
    
    return final_context if final_context else "未找到相关技术文档。"

# --- 6. 日志与主流程 ---

def log_step(step_name: str, start_time: float = None): # type: ignore
    now = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    if start_time:
        elapsed = time.time() - start_time
        console.print(f"[bold cyan][{now}][/bold cyan] ⏱️ [green]{step_name:<25}[/green] 耗时: [bold yellow]{elapsed:.2f}s[/bold yellow]")
    else:
        console.print(f"[bold cyan][{now}][/bold cyan] 🚀 [magenta]{step_name}[/magenta]")

async def main():
    global_start = time.time()
    console.print(Panel.fit("🚀 PydanticAI: 启发式 Multi-Query RAG 模式", style="bold blue"))
    
    deps = RAGDeps(collection_name="smart_gate_kb")
    log_step(f"Qdrant 引擎准备就绪 (加载: {deps.init_time:.2f}s)")

    user_query = "智能道闸系统的常见故障及排除方法有哪些？"
    console.print(f"\n[bold]用户提问:[/bold] [white]{user_query}[/white]\n")

    try:
        run_start = time.time()
        # 增加 usage_limits 确保不会发生超过 2 次的工具循环
        result = await rag_agent.run(
            user_query, 
            deps=deps,
            usage_limits=UsageLimits(tool_calls_limit=3)
        )
        
        log_step("Agent 响应生成完毕", run_start)

        # 结果展示
        res_data = result.output
        res_table = Table(title="最终诊断结果", show_header=True, header_style="bold magenta", expand=True)
        res_table.add_column("字段", width=12)
        res_table.add_column("内容")
        res_table.add_row("回答内容", res_data.answer)
        res_table.add_row("参考来源", "\n".join(res_data.sources) if res_data.sources else "None")
        res_table.add_row("置信度", f"{res_data.confidence_score:.2f}")
        console.print(res_table)
        
        console.print(f"\n[dim]内部统计: 交互轮数={len(result.all_messages())}, 总耗时={time.time()-global_start:.2f}s[/dim]")

    except Exception as e:
        console.print(f"[bold red]❌ 运行出错:[/bold red] {e}")

if __name__ == "__main__":
    asyncio.run(main())