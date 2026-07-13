import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_core.documents import Document


class DocumentLoader:
    SUPPORTED_EXTENSIONS = {
        '.pdf': PyPDFLoader,
        '.docx': Docx2txtLoader,
        # 注意：不再把 '.txt' 交给 LangChain 的 TextLoader
    }

    def __init__(self, data_dir: str):
        self.data_dir = data_dir

    def load_all(self) -> List[Document]:
        all_docs = []

        # 1. 先检查目录是否存在
        if not os.path.exists(self.data_dir):
            print(f"❌ 目录不存在: {self.data_dir}")
            return []

        # 2. 列出所有文件
        files = os.listdir(self.data_dir)
        print(f"📂 扫描目录: {self.data_dir}")
        print(f"📄 发现文件: {files}")

        for file in files:
            file_path = os.path.join(self.data_dir, file)

            # 忽略子文件夹
            if os.path.isdir(file_path):
                continue

            ext = os.path.splitext(file)[1].lower()
            docs = []

            try:
                # 3. 针对 .txt 文件：直接用 Python 原生 open 读取
                if ext == '.txt':
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()

                    # 检查是否为空文件
                    if not content or not content.strip():
                        print(f"⚠️ 文件为空或只有空白: {file}")
                        continue

                    # 手动构造 Document 对象
                    docs = [Document(page_content=content, metadata={"source": file})]
                    print(f"✅ 已加载 TXT: {file} (字符数: {len(content)})")

                # 4. 针对 PDF / DOCX
                elif ext in self.SUPPORTED_EXTENSIONS:
                    loader_class = self.SUPPORTED_EXTENSIONS[ext]
                    loader = loader_class(file_path)
                    docs = loader.load()
                    print(f"✅ 已加载 {ext.upper()}: {file} ({len(docs)} 个片段)")

                else:
                    print(f"⏭️ 跳过不支持的文件: {file} (扩展名: {ext})")
                    continue

                # 统一添加来源元数据
                for doc in docs:
                    doc.metadata['source'] = file
                all_docs.extend(docs)

            except Exception as e:
                # 5. 打印详细的异常信息（包括类型和堆栈）
                import traceback
                print(f"❌ 加载失败: {file}")
                print(f"   异常类型: {type(e).__name__}")
                print(f"   异常信息: {e}")
                traceback.print_exc()  # 打印完整调用栈

        return all_docs