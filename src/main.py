# src\main.py
import os
import sys
import time
import asyncio
import warnings
import json
from typing import List

os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
warnings.filterwarnings("ignore", category=UserWarning, module="qdrant_client")

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.syntax import Syntax
from pydantic_ai.messages import (
    ModelResponse, 
    ModelRequest, 
    ToolCallPart, 
    ToolReturnPart, 
    ModelMessage
)
from pydantic_ai import UsageLimits

from src.rag_agent import technical_agent, RAGDeps

load_dotenv()
console = Console()

def render_interaction_trace(result_messages: List[ModelMessage]):
    IGNORE = ["final_result", "finish"]
    for msg in result_messages:
        if isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, ToolCallPart) and part.tool_name not in IGNORE:
                    raw_json = json.dumps(part.args, indent=2, ensure_ascii=False)
                    syntax = Syntax(raw_json, "json", word_wrap=True)
                    console.print(Panel(
                        syntax, 
                        title=f"[bold yellow] {part.tool_name}[/bold yellow]", 
                        border_style="yellow", 
                        expand=False,
                        padding=(0, 1)
                    ))
        
        if isinstance(msg, ModelRequest):
            for part in msg.parts:
                if isinstance(part, ToolReturnPart) and part.tool_name not in IGNORE:
                    content = str(part.content).strip()
                    if content:
                        preview = " ".join(content[:400].split()) + "..."
                        console.print(Panel(
                            preview, 
                            title=f"[bold green] {part.tool_name}[/bold green]", 
                            border_style="green", 
                            expand=False,
                            padding=(0, 1)
                        ))

async def main():
    is_debug = "--debug" in sys.argv
    deps = RAGDeps(debug=is_debug)
    history: List[ModelMessage] = []

    while True:
        try:
            user_input = console.input("\n[bold blue]❯[/bold blue] ").strip()
            if user_input.lower() in ['exit', 'quit', 'q']:
                break
            if not user_input:
                continue

            start_t = time.time()
            
            with console.status("Thinking", spinner="dots"):
                result = await technical_agent.run(
                    user_input, 
                    deps=deps,
                    message_history=history,
                    usage_limits=UsageLimits(tool_calls_limit=5)
                )

            if is_debug:
                render_interaction_trace(result.all_messages())
            
            history = result.all_messages()
            data = result.output
            elapsed = time.time() - start_t

            console.print(Panel(
                Markdown(data.answer),
                border_style="blue",
                padding=(1, 2),
                subtitle=f"[dim]{elapsed:.1f}s[/dim]",
                subtitle_align="right"
            ))

            if data.sources:
                console.print("[bold dim]参考依据:[/bold dim]")
                for idx, source in enumerate(data.sources, 1):
                    console.print(f"  [dim]({idx}) {source}[/dim]")
            else:
                console.print("  [dim]来源: 基于系统知识库通用理解[/dim]")
            
            score_color = "green" if data.confidence_score > 0.8 else "yellow"
            console.print(f"[dim]置信度: [/dim][{score_color} dim]{data.confidence_score:.2f}[/{score_color} dim]")

        except KeyboardInterrupt:
            break
        except Exception as e:
            console.print(f"\n[bold red]❌ 系统异常:[/bold red] {str(e)}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass