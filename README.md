# 企业 RAG 系统

一个基于 RAG（检索增强生成）技术的企业级文档问答系统，支持多种文档格式的自动转换与向量化检索。

## 功能特性

- 📄 支持多种文档格式自动转换为 Markdown
- 🔍 基于向量数据库的语义检索
- 🚀 GPU 加速的文本向量化处理
- 💬 交互式命令行问答界面
- 🔌 可扩展的后端服务 API

## 环境要求

- Python 3.12+
- uv 包管理工具
- CUDA 13（如需 GPU 加速）

## 快速开始

### 1. 安装依赖

```bash
uv sync
```

> **注意**：本项目默认使用 CUDA 13 版本的 PyTorch。如需使用 GPU 加速，请根据您的 CUDA 版本修改 `project.toml` 中的 PyTorch 配置，然后重新安装依赖。

### 2. 数据准备

```bash
# 创建数据目录结构
mkdir -p data/tmp

# 下载数据文件
uv run -m src.utils.download

# 按文件后缀分类
uv run -m src.utils.classify

# 转换为 PDF 格式
uv run -m src.utils.office_converter

# 转换为 Markdown 格式
uv run -m src.utils.pdf2md
```

### 3. 数据入库

```bash
# 向量化并存入数据库（GPU 加速）
uv run -m src.ingest_gpu
```

### 4. 启动服务

#### 方式一：交互式命令行界面

```bash
uv run -m src.main
```

#### 方式二：后端服务 API

```bash
uv run -m app
```

## 项目结构

```
.
├── src/
│   ├── utils/
│   │   ├── download.py          # 数据下载
│   │   ├── classify.py          # 文件分类
│   │   ├── office_converter.py  # Office 转 PDF
│   │   └── pdf2md.py           # PDF 转 Markdown
│   ├── ingest_gpu.py            # 向量化入库（GPU）
│   └── main.py                  # 命令行交互界面
├── app.py                        # 后端服务 API
├── data/                        # 数据目录
│   ├── tmp/                     # 临时文件
│   └── markdowns/               # Markdown 文件
└── pyproject.toml               # 项目配置
```

## 工作流程

1. **数据准备阶段**：从服务器下载原始文档 → 按格式分类 → 转换为 PDF → 转换为 Markdown
2. **入库阶段**：Markdown 文档向量化 → 存储到向量数据库
3. **服务阶段**：启动交互界面或 API 服务 → 进行问答

## 常见问题

### Q: 如何更换 PyTorch 版本以适配不同的 CUDA？

修改 `pyproject.toml` 中的 PyTorch 依赖配置，然后重新运行 `uv sync`。

### Q: 转换 Office 文档需要额外安装软件吗？

需要安装相应的 Office 转换工具，请确保系统已安装 LibreOffice 或 Microsoft Office。


## 生产环境适配（微服务）

为了应对高负载环境需要对原型代码做一下工程化适配，主要操作就是将耦合在一起的代码分解为若干个可以独立运行的单点微服务。

### 1. 向量化服务 (embadding service)
这里我选择使用 Hugging Face 的 Text-Embed-Inference 容器来提供向量化服务，它提供 gpu 加速，并且支持批量输入，适合生产环境使用。

原先的 pytorch 版代码会带来同步阻塞等等问题，将其解耦为独立的服务后，ingest 模块就不需要关心向量化的细节了，只需要调用远程 API 获取向量即可。

``` bash
docker run --gpus all -p 8080:80 `
  -v "${volume}:/data" `
  --name tei-bge-m3 `
  -e NVIDIA_VISIBLE_DEVICES=all `
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility `
  ghcr.io/huggingface/text-embeddings-inference:120-1.9 `
  --model-id $model `
  --max-batch-tokens 4096 `
  --max-client-batch-size 32
```

### 2. 向量数据库服务 (vector database service)

将原先的 本地 Qdrant 实例替换为独立的 Docker 容器。

``` bash
docker run -d --name qdrant_server -p 6333:6333 -p 6334:6334 -v qdrant_storage_new:/qdrant/storage qdrant/qdrant
```

### 3. 总结以及后续工作

现在的架构大致如下

```mermaid
graph LR
    subgraph 用户端
        User[用户查询请求]
    end

    subgraph 应用层
        Agent[RAG Agent<br/>技术问答 Agent]
    end

    subgraph Docker 容器服务
        TEI[向量化服务<br/>TEI 容器<br/>:8080<br/>GPU加速]
        Qdrant[向量数据库<br/>Qdrant 容器<br/>:6333]
    end

    subgraph 外部服务
        LLM[通义千问 API<br/>qwen-plus]
    end

    User -->|HTTP 请求| Agent
    Agent -->|1. 调用 /embeddings| TEI
    TEI -->|2. 返回向量| Agent
    Agent -->|3. 向量检索| Qdrant
    Qdrant -->|4. 返回相关文档| Agent
    Agent -->|5. 携带文档提问| LLM
    LLM -->|6. 返回生成答案| Agent
    Agent -->|7. 返回最终答案| User

    style TEI fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style Qdrant fill:#e8f5e9,stroke:#2e7d32,stroke-width:2px
    style Agent fill:#fff3e0,stroke:#ef6c00,stroke-width:2px
    style LLM fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px
```


后续工作

后续可以将文档转化也部署为一个微服务，这个服务会接受用户上传的文档，将其直接转化为 Markdown 格式，用户可以选择下载或者直接入库。

后续可以将 Agent 服务也部署为一个微服务，这个服务会基于用户的请求灵活地调度所有地基础服务（向量化服务，向量数据库服务，文档转化服务等等）来完成用户的请求。


curl.exe -X POST "http://localhost:6333/collections/smart_gate_kb/snapshots/upload?priority=snapshot" `
     -H "Content-Type:multipart/form-data" `
     -F "snapshot=@vdbSnapshop/smart_gate_kb-6470791056247185-2026-04-22-01-30-44.snapshot"