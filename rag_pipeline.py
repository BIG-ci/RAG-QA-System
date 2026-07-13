import yaml
from langchain_ollama import ChatOllama
from langchain.prompts import ChatPromptTemplate

from utils.document_loader import DocumentLoader
from utils.text_splitter import SmartTextSplitter
from utils.vector_store import VectorStore
from utils.reranker import SimpleReranker


class RAGPipeline:

    def __init__(self, config: dict):
        self.config = config

        self.llm = ChatOllama(
            model=config['ollama']['llm_model'],
            base_url=config['ollama']['base_url'],
            temperature=0.3,
        )

        self.vector_store = VectorStore(
            embedding_model=config['ollama']['embedding_model'],
            base_url=config['ollama']['base_url'],
            persist_dir=config['paths']['persist_dir'],
            collection_name=config['retrieval']['collection_name'],
        )

        self.reranker = SimpleReranker(
            top_n=config['rerank']['top_n']
        ) if config['rerank']['enabled'] else None

        self.top_k = config['retrieval']['top_k']

        self.prompt = ChatPromptTemplate.from_messages([
            ("system", """你是一个专业的文档问答助手。请基于以下参考资料回答用户的问题。

参考资料：
{context}

回答要求：
1. 只基于参考资料回答，不要编造信息
2. 如果参考资料中没有相关信息，请明确告知用户
3. 回答要简洁、准确、有条理
"""),
            ("human", "{question}")
        ])

    def ingest(self, data_dir: str):
        """索引阶段：加载文档→切分→向量化→入库"""
        print("开始文档入库...")

        loader = DocumentLoader(data_dir)
        docs = loader.load_all()
        print(f"共加载 {len(docs)} 个原始文档片段")

        splitter = SmartTextSplitter(
            chunk_size=self.config['chunking']['chunk_size'],
            chunk_overlap=self.config['chunking']['chunk_overlap'],
            separators=self.config['chunking']['separators'],
        )
        chunks = splitter.split(docs)
        print(f"切分为 {len(chunks)} 个chunk")

        self.vector_store.build(chunks)
        print("入库完成")

    def query(self, question: str) -> str:
        """查询阶段：检索→重排序→生成"""
        retriever = self.vector_store.get_retriever(top_k=self.top_k)
        docs = retriever.invoke(question)
        print(f"检索到 {len(docs)} 个相关文档")

        if self.reranker:
            docs = self.reranker.rerank(question, docs)
            print(f"重排序后保留 {len(docs)} 个文档")

        context = "\n\n---\n\n".join([doc.page_content for doc in docs])

        messages = self.prompt.format_messages(
            context=context,
            question=question
        )
        response = self.llm.invoke(messages)
        return response.content