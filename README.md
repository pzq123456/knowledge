# 企业 RAG 系统

基于 RAG（检索增强生成）的企业级文档问答系统，支持多格式文档自动转换与语义检索。

## 功能特性

- 📄 **多格式支持**：自动转换 Office、PDF 等文档为 Markdown
- 🔍 **语义检索**：基于向量数据库的相似度搜索
- 🚀 **GPU 加速**：高性能文本向量化处理
- 💬 **双模式交互**：命令行界面 + RESTful API
- 🎯 **生产就绪**：微服务架构，支持水平扩展

## 快速开始

### 环境要求

- Python 3.12+
- uv 包管理工具
- CUDA 12+（可选，GPU 加速需要）

### 安装依赖

```bash
uv sync
```

> **GPU 支持**：默认使用 CUDA 12 版本 PyTorch，如需适配其他 CUDA 版本，请修改 `pyproject.toml` 中的 PyTorch 配置后重新安装。

### 数据处理

```bash
# 1. 准备数据目录
mkdir -p data/tmp

# 2. 下载原始文档
uv run -m src.utils.download

# 3. 按格式分类
uv run -m src.utils.classify

# 4. 转换为 PDF
uv run -m src.utils.office_converter

# 5. 转换为 Markdown
uv run -m src.utils.pdf2md

# 6. 向量化入库（GPU 加速）
uv run -m src.ingest_gpu
```

### 启动服务

| 模式 | 命令 | 说明 |
|------|------|------|
| 命令行交互 | `uv run -m src.main` | 终端问答界面 |
| API 服务 | `uv run -m app` | HTTP 服务，默认端口 8000 |

## 生产环境部署

### 微服务架构

将原型代码拆分为独立微服务，提升并发能力与可扩展性。

#### 核心服务

| 服务 | 技术栈 | 说明 |
|------|--------|------|
| **RAG Agent** | FastAPI + 通义千问 | 业务编排，无状态设计 |
| **向量化服务** | TEI + BGE-M3 | GPU 加速，批量处理 |
| **向量数据库** | Qdrant | 向量存储与检索 |

#### 架构图

```mermaid
graph LR
    User[用户] -->|:8000| Agent[RAG Agent]
    
    subgraph Docker 网络
        Agent -->|1. 文本→向量| TEI[向量化服务<br/>GPU加速]
        TEI -->|2. 返回向量| Agent
        Agent -->|3. 向量检索| Qdrant[向量数据库]
        Qdrant -->|4. 相关文档| Agent
    end
    
    Agent -->|5. 文档+问题| LLM[通义千问 API]
    LLM -->|6. 生成答案| Agent
    Agent -->|7. 最终回复| User
```

#### 部署命令

```bash
# 启动所有服务
docker compose up -d --build

# 停止服务
docker compose down

# 恢复数据库快照
curl -X POST "http://localhost:6333/collections/smart_gate_kb/snapshots/upload?priority=snapshot" \
     -H "Content-Type:multipart/form-data" \
     -F "snapshot=@vdbSnapshop/smart_gate_kb-xxx.snapshot"
```

#### 服务状态

| 容器 | 端口 | 状态 |
|------|------|------|
| rag_agent_prod | 8000（对外） | ✅ 运行中 |
| tei_bge_m3_prod | 内部通信 | ✅ GPU 加速 |
| qdrant_server_prod | 6333（内部） | ✅ 运行中 |

## 项目结构

```
.
├── src/
│   ├── utils/              # 数据转换工具
│   │   ├── download.py     # 数据下载
│   │   ├── classify.py     # 文件分类
│   │   ├── office_converter.py
│   │   └── pdf2md.py
│   ├── ingest_gpu.py       # 向量化入库
│   └── main.py             # 命令行界面
├── app.py                  # API 服务入口
├── data/                   # 数据目录
├── docker-compose.yml      # 生产环境编排
└── pyproject.toml          # 项目配置
```

## 后续规划

- 🔄 **文档转化微服务**：独立部署文档转换能力，支持异步入库
- ⚡ **缓存层**：引入 Redis 缓存高频查询
- 📊 **可观测性**：集成日志、指标与链路追踪

---

**API 访问地址**：`http://<服务器IP>:8000`