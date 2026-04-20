import os
from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.alibaba import AlibabaProvider
from dotenv import load_dotenv

# --- 0. 加载环境变量 ---
load_dotenv()

api_key = os.getenv('DASHSCOPE_API_KEY')
base_url = os.getenv('DASHSCOPE_BASE_URL', 'https://dashscope.aliyuncs.com/compatible-mode/v1')

# --- 1. 结构化 Schema ---
class ImageDescription(BaseModel):
    """图片分析结果的结构化定义"""
    caption: str = Field(description="精简摘要，用于图注")
    detailed_analysis: str = Field(description="详细的技术细节，包含图表逻辑、文字提取等")
    is_technical: bool = Field(description="这是否是一张技术图表（流程图、架构图等）")

# --- 2. 配置模型 ---
qwen_model = OpenAIChatModel(
    model_name='qwen-vl-max', 
    provider=AlibabaProvider(
        api_key= api_key, # type: ignore
        base_url= base_url
    ),
)

# --- 3. 定义 Agent ---
vision_agent = Agent(
    model=qwen_model,
    # 既然你的版本不认识 result_type，我们换回 output_type
    output_type=ImageDescription,
    # 核心修复：将重试次数设为 3。这是解决 "Exceeded maximum retries" 的关键
    retries=3, 
    system_prompt=(
        "你是一个专业文档辅助 AI。你会分析图片内容并将其转化为精确的结构化数据。"
        "必须严格按 JSON 返回，不要包含任何 Markdown 代码块标签（如 ```json）。"
        "如果图片是技术架构图，请重点描述模块间的连接关系。"
    )
)

async def refine_image_info(image_bytes: bytes) -> ImageDescription:
    """
    输入图片二进制流，调用千问模型返回结构化描述
    """
    # 稍微调整下 prompt，让模型更明确任务
    prompt = "请详细分析这张图片，识别其中的技术架构、流程或关键文本信息，并以结构化 JSON 形式输出。"
    
    message_content = [
        prompt,
        BinaryContent(data=image_bytes, media_type='image/png')
    ]
    
    # 运行 Agent
    result = await vision_agent.run(message_content)
    
    # 在你的版本中，结果存放在 .output 里
    return result.output