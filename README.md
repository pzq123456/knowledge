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