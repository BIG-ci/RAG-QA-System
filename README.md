# RAG 文档智能问答系统

基于 LangChain + Ollama + Qwen3 + ChromaDB 的本地 RAG 系统，支持 PDF / Word / TXT 文档问答。

## 环境要求
- Python 3.10+
- Ollama (已安装并运行)

## 快速开始

### 1. 安装 Ollama 并下载模型
```bash
# 安装 Ollama (macOS/Linux)
curl -fsSL https://ollama.com/install.sh | sh

# 下载模型
ollama pull qwen3:8b
ollama pull nomic-embed-text