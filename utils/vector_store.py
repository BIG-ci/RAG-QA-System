from typing import List
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain.schema import Document


class VectorStore:
    def __init__(self,
                 embedding_model: str = "nomic-embed-text",
                 base_url: str = "http://localhost:11434",
                 persist_dir: str = "./chroma_db",
                 collection_name: str = "rag_knowledge"):
        self.embeddings = OllamaEmbeddings(
            model=embedding_model,
            base_url=base_url,
        )
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self._store = None

    def build(self, documents: List[Document]):
        self._store = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
        )
        # ❌ 删除下面这一行 —— 新版 langchain-chroma 会自动持久化，不再需要手动 persist()
        # self._store.persist()

        print(f"✅ 向量库构建完成，共 {len(documents)} 个片段")
        return self._store

    def load(self):
        self._store = Chroma(
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir,
            collection_name=self.collection_name,
        )
        print(f"✅ 向量库加载完成")
        return self._store

    def get_retriever(self, top_k: int = 5):
        if self._store is None:
            self.load()
        return self._store.as_retriever(search_kwargs={"k": top_k})