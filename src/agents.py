import base64
from pydantic import BaseModel, Field
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

# --- 1. 定义结构化 Schema ---
class ImageDescription(BaseModel):
    """图片分析结果的结构化定义"""
    caption: str = Field(description="50字以内的精简摘要，用于图注")
    detailed_analysis: str = Field(description="详细的技术细节，包含图表逻辑、文字提取等")
    is_technical: bool = Field(description="这是否是一张技术图表（流程图、架构图等）")

# --- 2. 配置模型 (对齐官方推荐方式) ---
ollama_model = OpenAIChatModel(
    model_name='gemma4:e2b',
    provider=OllamaProvider(base_url='http://localhost:11434/v1'),
)

# --- 3. 定义专门的图片描述 Agent ---
# 关键修正：result_type -> output_type
vision_agent = Agent(
    model=ollama_model,
    output_type=ImageDescription,  # 修正参数名
    system_prompt=(
        "你是一个专业文档辅助 AI。你会分析图片内容并将其转化为精确的结构化数据。"
        "必须严格按 JSON 返回，禁止任何解释性废话。"
    )
)

# --- 4. 封装导出函数 ---
async def refine_image_info(image_bytes: bytes) -> ImageDescription:
    """
    输入图片二进制流，返回结构化描述对象
    """
    # 处理多模态：将图片包装在消息内容中
    # 注意：根据不同模型支持情况，可以直接在 prompt 中描述
    # 如果你的 Ollama 模型支持多模态，Pydantic AI 推荐使用 BinaryContent
    
    prompt = "请详细分析这张图片，识别其中的技术架构或流程。"
    
    # 构造消息内容，包含文本和图片
    # 这里演示 Pydantic AI 处理多模态的通用逻辑
    message_content = [
        prompt,
        BinaryContent(data=image_bytes, media_type='image/png')
    ]

    # 执行 Agent
    result = await vision_agent.run(message_content)
    
    # 关键修正：.data -> .output (根据你提供的 result.output 例子)
    return result.output

# --- 调试代码 ---
if __name__ == "__main__":
    import asyncio
    async def test():
        # 放置一个测试图片
        with open("test_image.png", "rb") as f:
            res = await refine_image_info(f.read())
            print(f"Caption: {res.caption}")
    
    # asyncio.run(test())